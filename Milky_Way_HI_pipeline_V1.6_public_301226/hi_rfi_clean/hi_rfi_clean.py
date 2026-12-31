#!/usr/bin/env python3
"""
hi_rfi_clean.py - neural-network RFI removal for 21 cm hydrogen-line drift-scan data
====================================================================================

Finds and removes radio-frequency interference (RFI) in ezCol files (Easy Radio
Astronomy, ezRA, https://github.com/tedcline/ezRA) or in any
time x frequency array of spectra.

How it works
------------
1. Each stream (antenna rows and, if present, reference rows ending in " R") is
   turned into power (ezCol stores RMS voltages, so power = value^2). Sudden receiver
   gain steps are measured and divided out first, so they are not mistaken for RFI.
2. A running median along time (default 21 spectra) models the slowly drifting
   sky and gain; dividing by it leaves noise + interference. The residual is
   normalised per channel by its robust scatter (MAD) -> a "z waterfall".
3. A small convolutional neural network (U-Net), trained on real LRO-H1 data with
   thousands of injected interference events (carriers, intermittent and drifting
   carriers, broadband and part-band bursts, spikes, weak persistent signals),
   looks at the z waterfall and gives every pixel an RFI probability.
4. Pixels above the threshold (plus a one-channel guard band) are flagged, together
   with isolated spikes above 7 sigma. In the antenna stream, steady narrow features
   are only flagged if they persist through most of the file (cold hydrogen is narrow
   too, but it changes as the sky drifts past). Spectra with more than 8% of their
   channels flagged are marked bad as a whole.
5. Flagged pixels are replaced by interpolating in time between the nearest clean
   values of the same channel (steady carriers: across frequency instead), so a
   cleaned file has the same layout as the input and works in ezCon/ezPlot etc.
   Unflagged values are copied unchanged.

Only numpy and scipy are needed (matplotlib optional, for the diagnostic plots).
The network weights are in rfi_unet_weights.npz next to this file.

Usage
-----
    python hi_rfi_clean.py  data_folder_or_file(s)  [-o out_folder]  [options]

    -o / --out DIR        where to write results (default: ./rfi_cleaned)
    --threshold P         RFI probability threshold (default 0.5; lower = more aggressive)
    --window N            running-median length in spectra (default 21)
    --drop-bad            leave out spectra that are mostly RFI instead of repairing them
    --bad-fraction F      fraction of flagged channels that makes a spectrum "bad" (default 0.08)
    --no-plots            skip the PNG diagnostics
    --classical           also report the classical threshold flagger for comparison
    --protect MODE        hydrogen-line protection (default auto): inside the band where Galactic HI can be,
                          only strong flags (> --strong sigma, default 7) are kept. auto uses the ezCol header
                          (site, pointing, frequencies) to work out that band for every spectrum; or give
                          off, channels:a:b, freq:f1:f2 (MHz) or velocity:v1:v2 (km/s)
    --az-offset DEG       pointing correction added to the header azimuth
    --fill-gaps N         estimate missing spectra in gaps of up to N spectra (default 0 = off)
    --extend N            also extrapolate N spectra before the first and after the last
    --fill-noise          give estimated spectra noise like their neighbours (default: smooth estimate)

Outputs per input file
    <name>_cleaned.txt    same format as the input, RFI replaced
    <name>_rfimask.npz    boolean masks (ant, ref), probabilities, times
    <name>_rfi.png        before/after waterfalls and flag statistics
    <name>_estimated_spectra.json   (with --fill-gaps / --extend) times of every estimated spectrum
and rfi_summary.csv with one line per file.

As a library
    from hi_rfi_clean import clean_waterfall
    cleaned, mask, prob, bad = clean_waterfall(power_array)   # (time, channel) linear power
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
from scipy.ndimage import median_filter, binary_dilation

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "rfi_unet_weights.npz")
DEFAULT_THRESHOLD = 0.5     # replaced below by the calibrated value stored with the weights
__version__ = "V1.1_121226"


# ----------------------------------------------------------------------------- ezCol I/O
def channels(lo, hi, n, centres=False, tuned=None, band=None):
    """Frequency (MHz) of each channel, from freqMin and freqMax of an ezCol file. ezCol makes a Fourier transform of the whole band, so
    channel n//2 (counted from 0) lies on the tuned frequency and the channels are band/n apart. The header holds the two edges of the
    band, shortened to six figures: 1419.205 becomes 1419.2. So the settings that give this header are looked for, ezCol's own 1420.405
    first. centres: the header holds the first and the last channel instead (files saved by our programs since 29 December 2026)."""
    if lo > 1e5: lo, hi = lo/1e6, hi/1e6                                   # some files give Hz
    if centres or n < 2: return np.linspace(lo, hi, n)
    if hi < lo: return channels(hi, lo, n, False, tuned, band)[::-1]                # a falling scale
    text = lambda c, w: ('%g' % (c - w/2), '%g' % (c - w/2 + w)); head = ('%g' % lo, '%g' % hi); mid, wide = (lo + hi)/2, hi - lo; found = None
    if tuned and band and abs(tuned - mid) < .011 and abs(band - wide) < .021: found = tuned, band
    elif float(head[0]) == lo and float(head[1]) == hi:                    # six figures at most: probably shortened
        W = [q/10 for q in range(1, 201)] + [2.048, 1.024, 1.536, 1.92, 2.56, 2.88, .25] + [q/20 for q in range(1, 401, 2)]; W = [w for w in W if abs(w - wide) < .0101]
        T = [1420.405] + sorted((round(mid + k/1000, 3) for k in range(-10, 11)), key=lambda c: abs(c - mid)); found = next(((c, w) for w in W for c in T if abs(c - mid) < .0101 and text(c, w) == head), None)
    if not found:                                                          # more than six figures: not from ezCol. 1420MHz Drift Scan Studio gives the first and the last
        t = 1.2e-5 if max(len(('%.7f' % q).rstrip('0').split('.')[1]) for q in (lo, hi)) == 5 else 1.2e-6      # channel: then the band with one channel more is a usual one
        usual = lambda w: 2 if min(abs(w - q) for q in [round(w*20)/20, 2.048, 1.024, 1.536, 2.88, .256, .9216]) < t else int(abs(w - round(w, 3)) < t)
        if usual(wide*n/(n - 1)) > usual(wide): return np.linspace(lo, hi, n)
    c, w = found or (mid, wide); return c + (np.arange(n) - n//2)*w/n


def centres_in(line):
    """Does this line of a header say that freqMin and freqMax are the first and the last channel?"""
    return line.startswith('# freqMin and freqMax are the centres') or line.rstrip().endswith('name converted')


def freq_lines(f):
    """The header lines for a file that we save. ezCon puts the first channel at freqMin and the last one at freqMax, so with these two its
    frequencies are right. The speeds in ezCon and ezGal stay about 1.15 km/s too low (2.4 MHz, 256 channels): they take the middle
    between freqMin and freqMax as the hydrogen line at rest."""
    return ['freqMin %.10g freqMax %.10g freqBinQty %d' % (f[0], f[-1], len(f)), CENTRES]


CENTRES = '# freqMin and freqMax are the centres of the first and the last channel'


def read_ezcol(path):
    """Return dict(header=[lines], rows=[(kind, time, tokens, raw_line)], ant=array, ref=array,
    ant_idx, ref_idx, t_ant, t_ref). Values are the stored RMS voltages."""
    header, rows = [], []
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            s = line.rstrip("\n")
            parts = s.split()
            if parts and parts[0][:2].isdigit() and "T" in parts[0] and len(parts) > 8:
                isref = parts[-1] == "R"
                vals = parts[1:-1] if isref else parts[1:]
                rows.append(("R" if isref else "A", parts[0], vals, s))
            else:
                rows.append(("H", None, None, s))
                header.append(s)
    nchan = {}
    for k, _, v, _ in rows:
        if k != "H":
            nchan[len(v)] = nchan.get(len(v), 0) + 1
    if not nchan:
        raise ValueError(f"{path}: no spectra found")
    nb = max(nchan, key=nchan.get)                      # ignore malformed rows
    out = dict(header=header, rows=rows, nchan=nb)
    for kind, key in (("A", "ant"), ("R", "ref")):
        idx = [i for i, (k, _, v, _) in enumerate(rows) if k == kind and len(v) == nb]
        out[key + "_idx"] = np.array(idx, int)
        out[key] = np.array([[float(x) for x in rows[i][2]] for i in idx]) if idx else np.zeros((0, nb))
        out["t_" + key] = [rows[i][1] for i in idx]
    return out


def write_ezcol(path, data, clean_volt, drop=None):
    """Write an ezCol file: header lines unchanged, spectra replaced where cleaned. The one
    header line that changes: freqMin and freqMax become the first and the last channel, as ezCon understands them.
    clean_volt: dict key->(array of new values or None, bool mask of changed pixels)."""
    newrow = {}
    for key in ("ant", "ref"):
        vals, changed = clean_volt.get(key, (None, None))
        if vals is None:
            continue
        for j, i in enumerate(data[key + "_idx"]):
            if changed[j].any():
                newrow[i] = (j, key)
    drop = drop or set()
    q = parse_ezcol_header(data["header"])
    band = freq_lines(np.linspace(q["fmin"], q["fmax"], q["nbin"])) if q.get("nbin", 0) > 1 else None
    with open(path, "w", newline="\n") as fh:
        for i, (kind, t, toks, raw) in enumerate(data["rows"]):
            if i in drop:
                continue
            if kind == "H" and band and raw.startswith(CENTRES):
                continue
            if kind == "H" and band and raw.split()[:1] == ["freqMin"]:
                raw = "\n".join(band)
            if i in newrow:
                j, key = newrow[i]
                vals, changed = clean_volt[key]
                tk = list(toks)
                for c in np.where(changed[j])[0]:
                    tk[c] = f"{vals[j, c]:.9g}"
                fh.write(t + " " + " ".join(tk) + (" R" if kind == "R" else "") + "\n")
            else:
                fh.write(raw + "\n")


# ----------------------------------------------------------------------------- residual waterfall
def sky_model(P, window=21):
    """Slowly varying sky+gain: running median along time."""
    w = int(min(window, max(3, (len(P) // 2) * 2 - 1)))
    return median_filter(P, size=(w, 1), mode="nearest")


def zscore(P, window=21):
    """Normalised residual waterfall (time, channel) for linear power P."""
    sm = sky_model(P, window)
    r = P / np.maximum(sm, 1e-30) - 1
    r = r - median_filter(r, size=(1, 15), mode="nearest")
    mad = np.median(np.abs(r), axis=0) * 1.4826 + 1e-9
    return (r / mad).astype(np.float32), sm


def freq_residual(P):
    """Narrowband structure along frequency (keeps steady carriers that the time median hides),
    scaled by the per-channel noise estimated from sample-to-sample differences."""
    q = P / np.maximum(median_filter(P, size=(1, 15), mode="nearest"), 1e-30) - 1
    dq = np.diff(q, axis=0) if len(q) > 1 else q
    sig = np.median(np.abs(dq - np.median(dq, 0)), axis=0) * 1.4826 / np.sqrt(2) + 1e-9
    return (q / sig).astype(np.float32)


def net_input(z, q):
    """Three input planes for the network."""
    zc = np.clip(z, -60, 60); qc = np.clip(q, -60, 60)
    return np.stack([zc / 10.0, np.log1p(np.abs(zc)) / 3.0 * np.sign(zc), qc / 10.0], 0).astype(np.float32)


# ----------------------------------------------------------------------------- numpy U-Net
def _conv(x, w, b):
    """3x3 'same' convolution, x (C,H,W), w (O,C,3,3)."""
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="reflect")
    win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))      # C,H,W,3,3
    return np.einsum("chwij,ocij->ohw", win, w, optimize=True) + b[:, None, None]


def _bn_relu(x, p, name):
    g, bt, m, v = p[name + ".weight"], p[name + ".bias"], p[name + ".running_mean"], p[name + ".running_var"]
    x = (x - m[:, None, None]) / np.sqrt(v[:, None, None] + 1e-5) * g[:, None, None] + bt[:, None, None]
    return np.maximum(x, 0)


def _block(x, p, name):
    x = _bn_relu(_conv(x, p[name + ".c1.weight"], p[name + ".c1.bias"]), p, name + ".b1")
    return _bn_relu(_conv(x, p[name + ".c2.weight"], p[name + ".c2.bias"]), p, name + ".b2")


def _pool(x):
    C, H, W = x.shape
    x = x[:, :H // 2 * 2, :W // 2 * 2]
    return x.reshape(C, H // 2, 2, W // 2, 2).max(axis=(2, 4))


def _up(x, shape):
    y = x.repeat(2, axis=1).repeat(2, axis=2)
    out = np.zeros((x.shape[0],) + shape, x.dtype)
    out[:, :min(shape[0], y.shape[1]), :min(shape[1], y.shape[2])] = y[:, :shape[0], :shape[1]]
    if y.shape[1] < shape[0]: out[:, y.shape[1]:] = out[:, y.shape[1] - 1:y.shape[1]]
    if y.shape[2] < shape[1]: out[:, :, y.shape[2]:] = out[:, :, y.shape[2] - 1:y.shape[2]]
    return out


_P = None


def set_model(weights, threshold=None):
    """Use these network weights (dict name -> array) from now on, e.g. from a .hirfi model file."""
    global _P, DEFAULT_THRESHOLD
    _P = {k: np.asarray(v, np.float32) for k, v in weights.items() if k != "threshold"}
    if threshold is not None:
        DEFAULT_THRESHOLD = float(threshold)


def use_model_file(path):
    """Load a .hirfi model file (see hirfi_model.py) or a weights .npz and use it for cleaning."""
    if path.lower().endswith(".npz"):
        global _P
        _P = None
        return load_weights(path)
    sys.path.insert(0, HERE)
    from hirfi_model import ModelPackage
    m = ModelPackage.load(path)
    set_model(m.weights, m.threshold)   # this module, also when run as a script (m.activate() would set a second copy)
    return m


def load_weights(path=WEIGHTS):
    global _P
    if _P is None:
        if not os.path.exists(path):
            raise FileNotFoundError(f"network weights not found: {path}")
        raw = dict(np.load(path))
        global DEFAULT_THRESHOLD
        if "threshold" in raw:
            DEFAULT_THRESHOLD = float(raw.pop("threshold"))
        _P = {k: v.astype(np.float32) for k, v in raw.items()}
    return _P


def unet_prob(z, q, tile=256):
    """RFI probability map from the z waterfall and frequency residual (time, channel), in overlapping time tiles."""
    p = load_weights()
    T, F = z.shape
    prob = np.zeros((T, F), np.float32); wsum = np.zeros((T, 1), np.float32)
    starts = list(range(0, max(T - tile, 0) + 1, tile // 2))
    if starts[-1] + tile < T:
        starts.append(T - tile)
    for s in starts:
        x = net_input(z[s:s + tile], q[s:s + tile])
        e1 = _block(x, p, "e1")
        e2 = _block(_pool(e1), p, "e2")
        e3 = _block(_pool(e2), p, "e3")
        d2 = _block(np.concatenate([_up(e3, e2.shape[1:]), e2], 0), p, "d2")
        d1 = _block(np.concatenate([_up(d2, e1.shape[1:]), e1], 0), p, "d1")
        logit = np.einsum("chw,oc->ohw", d1, p["out.weight"][:, :, 0, 0]) + p["out.bias"][:, None, None]
        pr = 1 / (1 + np.exp(-logit[0]))
        n = pr.shape[0]
        wt = np.hanning(n + 2)[1:-1, None].astype(np.float32) + 1e-3
        prob[s:s + n] += pr * wt; wsum[s:s + n] += wt
    return prob / np.maximum(wsum, 1e-9)


# ----------------------------------------------------------------------------- classical comparison
def classical_flags(z):
    from scipy.ndimage import uniform_filter1d
    m = np.abs(z) > 6
    m |= np.abs(uniform_filter1d(z, 3, axis=1)) * np.sqrt(3) > 6
    m |= np.abs(uniform_filter1d(z, 5, axis=0)) * np.sqrt(5) > 6
    m = m | np.roll(m, 1, axis=1) | np.roll(m, -1, axis=1)
    m[np.median(np.abs(z), axis=1) > 2.0] = True
    return m


# ----------------------------------------------------------------------------- cleaning
def detect(P, window=21, return_z=False):
    """RFI probability map for linear power P (time, channel)."""
    # the network was trained on the middle of long segments: mirror-pad the start and end of the
    # file in time so the running median and the network both have context on both sides
    k = int(min(max(window, 16), len(P) - 1))
    Pp = np.pad(P, ((k, k), (0, 0)), mode="reflect")
    zp, _ = zscore(Pp, window)
    pr = unet_prob(zp, freq_residual(Pp))[k:k + len(P)]
    z = zp[k:k + len(P)]
    return (pr, z) if return_z else pr


SPIKE_SIGMA = 7.0          # isolated spikes the network is not designed for (one pixel, no shape)
STEADY_PERSIST = 0.8       # sky stream: steady flags kept only if the channel is affected this much of the file


def make_mask(P, threshold=None, window=21, sky_stream=True):
    """Flag mask = network detections (+ guard channel) + isolated spikes.
    For a sky stream (the antenna stream, which contains hydrogen), steady narrow features are kept
    only if they persist through most of the file: cold HI is narrow too, but it changes as the sky
    drifts past, whereas carriers and receiver spurs do not."""
    load_weights()
    threshold = DEFAULT_THRESHOLD if threshold is None else threshold
    prob, z = detect(P, window, return_z=True)
    mask = prob > threshold
    if sky_stream and len(P) > window:
        from scipy.ndimage import uniform_filter1d
        w = int(min(window, max(3, (len(P) // 2) * 2 - 1)))
        steady = (uniform_filter1d(mask.astype(float), w, axis=0, mode="nearest") > 0.5) & (np.abs(z) < 4)
        persist = steady.mean(0)
        mask &= ~(steady & (persist < STEADY_PERSIST)[None, :])
    mask |= np.abs(z) > SPIKE_SIGMA
    mask = binary_dilation(mask, structure=np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]], bool))   # +-1 channel guard
    return mask, prob


def clean_waterfall(P, threshold=None, window=21, bad_fraction=0.08, edge=0, sky_stream=True):
    """Clean one stream. P: (time, channel) linear power.
    Returns cleaned power, flag mask, probability map, bad-spectrum boolean."""
    load_weights()
    threshold = DEFAULT_THRESHOLD if threshold is None else threshold
    P = np.asarray(P, float)
    if len(P) < 8:
        return P.copy(), np.zeros(P.shape, bool), np.zeros(P.shape, np.float32), np.zeros(len(P), bool)
    g = gain_track(P)
    Pn = P / g[:, None]
    mask, prob = make_mask(Pn, threshold, window, sky_stream)
    if edge:
        mask[:, :edge] = mask[:, -edge:] = False
    bad = mask.mean(1) > bad_fraction
    mask[bad] = True
    cleaned = repair(Pn, mask, window) * g[:, None]
    return cleaned, mask, prob, bad


def gain_track(P, n=5):
    """Overall receiver level of each spectrum relative to the file's median spectrum, followed with an
    n-spectrum running median: sudden gain steps are kept (and divided out before detection), while
    short broadband interference bursts (shorter than n/2+1 spectra) are not."""
    ref = np.median(P, axis=0)
    g = np.median(P / np.maximum(ref, 1e-30), axis=1)
    return median_filter(g, size=min(n, len(g) // 2 * 2 - 1 if len(g) > 2 else 1), mode="nearest")


def repair(P, mask, window=21):
    """Replace flagged pixels.
    * Short gaps: linear interpolation in time between the nearest clean values of the same channel.
      This follows the slowly drifting sky and also sudden gain steps and band-shape changes.
    * Channels flagged through most of the window (steady carriers): the neighbouring times are
      contaminated too, so interpolate across frequency from clean channels of the same spectrum."""
    from scipy.ndimage import uniform_filter1d
    T, Fn = P.shape
    t = np.arange(T)
    cleaned = P.copy()
    for c in np.where(mask.any(0))[0]:
        m = mask[:, c]; g = ~m
        if g.sum() >= 2:
            cleaned[m, c] = np.interp(t[m], t[g], P[g, c])
        elif g.any():
            cleaned[m, c] = P[g, c].mean()
    w = int(min(window, max(3, (T // 2) * 2 - 1)))
    steady = (uniform_filter1d(mask.astype(float), w, axis=0, mode="nearest") > 0.5) & mask
    ch = np.arange(Fn)
    for r in np.where(steady.any(1))[0]:
        ok = ~mask[r]
        if ok.sum() > 2:
            cleaned[r, steady[r]] = np.interp(ch[steady[r]], ch[ok], cleaned[r, ok])
    return cleaned


# ----------------------------------------------------------------------------- hydrogen-line protection
# Bright Galactic HI changes as the sky drifts through the beam, and the network can mistake parts of it for
# intermittent interference. Inside the band where HI can be, only strong flags (|z| > STRONG_SIGMA, with their
# guard channels) and whole bad spectra are kept; weaker interference there is left for the stacking / clipping
# stage of the analysis. The band is found from the file itself where possible (ezCol header: site, pointing and
# frequencies -> Galactic position and LSR velocity of every channel), or given by the user.
F_HI = 1420.405751768          # MHz
C_KMS = 299792.458
STRONG_SIGMA = 7.0
LSR_APEX = (270.95939, 30.00467)   # standard solar motion, 20 km/s toward RA 18h Dec +30 (B1900), in J2000 degrees


def parse_ezcol_header(header):
    """Site, frequencies and pointing from ezCol header lines -> dict (keys only for what is present).
    fmin and fmax are the frequencies of the first and the last channel, not the edges of the band as in the header."""
    h, rx, centres = {}, {}, False
    for s in header:
        p = s.split()
        centres = centres or centres_in(s)
        try:
            if p[:1] == ["lat"] and len(p) >= 4:
                h["lat"], h["lon"] = float(p[1]), float(p[3])
                if len(p) >= 6 and p[4] == "amsl":
                    h["amsl"] = float(p[5])
            elif p[:1] == ["freqMin"] and len(p) >= 6:
                h["fmin"], h["fmax"], h["nbin"] = float(p[1]), float(p[3]), int(float(p[5]))
            elif p[:1] in (["az"], ["azDeg"]) and len(p) >= 4:
                h["az"], h["el"] = float(p[1]), float(p[3])
            elif p[:1] == ["from"]:              # newer ezCol: the command-line settings are in the first line
                opts = {"-ezRAObsLat": "lat", "-ezRAObsLon": "lon", "-ezRAObsAmsl": "amsl",
                        "-ezColAzimuth": "az", "-ezColElevation": "el"}
                for k in range(len(p) - 1):
                    if p[k] in opts:
                        h.setdefault(opts[p[k]], float(p[k + 1]))
                    elif p[k] in ("-ezColCenterFreqAnt", "-ezColBandWidth"):
                        rx[p[k]] = float(p[k + 1])
        except (ValueError, IndexError):
            pass
    if h.get("nbin", 0) > 1:                     # from the edges of the band to the first and the last channel
        f = channels(h["fmin"], h["fmax"], h["nbin"], centres, rx.get("-ezColCenterFreqAnt"), rx.get("-ezColBandWidth", 2.4))
        h["fmin"], h["fmax"] = float(f[0]), float(f[-1])
    return h


def iso_to_jd(times):
    """ISO-8601 UTC strings -> Julian dates (numpy, no astropy needed)."""
    t = np.array([str(x).replace("Z", "") for x in times], dtype="datetime64[ms]")
    return (t - np.datetime64("2000-01-01T12:00:00")).astype("timedelta64[ms]").astype(float) / 86400e3 + 2451545.0


def _precess_to_j2000(ra, dec, jd):
    """Precess equatorial coordinates of date (degrees) to J2000 (IAU 1976 angles; nutation ignored)."""
    T = (jd - 2451545.0) / 36525.0
    zeta = np.radians((2306.2181 * T + 0.30188 * T ** 2) / 3600)
    z = np.radians((2306.2181 * T + 1.09468 * T ** 2) / 3600)
    th = np.radians((2004.3109 * T - 0.42665 * T ** 2) / 3600)
    r, d = np.radians(ra), np.radians(dec)
    x, y, w = np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)
    # date -> J2000 is the transpose of the J2000 -> date matrix
    cz, sz, cZ, sZ, ct, st = np.cos(zeta), np.sin(zeta), np.cos(z), np.sin(z), np.cos(th), np.sin(th)
    m = [[cZ * ct * cz - sZ * sz, -cZ * ct * sz - sZ * cz, -cZ * st],
         [sZ * ct * cz + cZ * sz, -sZ * ct * sz + cZ * cz, -sZ * st],
         [st * cz, -st * sz, ct]]
    X = m[0][0] * x + m[1][0] * y + m[2][0] * w
    Y = m[0][1] * x + m[1][1] * y + m[2][1] * w
    W = m[0][2] * x + m[1][2] * y + m[2][2] * w
    return np.degrees(np.arctan2(Y, X)) % 360, np.degrees(np.arcsin(np.clip(W, -1, 1)))


def radec_to_galactic(ra, dec):
    """J2000 RA/Dec (degrees) -> Galactic l, b (degrees)."""
    r, d = np.radians(ra), np.radians(dec)
    v = np.array([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])
    M = np.array([[-0.0548755604, -0.8734370902, -0.4838350155],
                  [0.4941094279, -0.4448296300, 0.7469822445],
                  [-0.8676661490, -0.1980763734, 0.4559837762]])
    g = np.tensordot(M, v, 1)
    return np.degrees(np.arctan2(g[1], g[0])) % 360, np.degrees(np.arcsin(np.clip(g[2], -1, 1)))


def sky_position(jd, lat, lon, az, el):
    """Fixed-pointing (drift-scan) telescope: J2000 RA/Dec and Galactic l/b of the beam at each Julian date.
    Accuracy about 0.05 deg (refraction, nutation and aberration ignored) - far finer than a small dish's beam."""
    jd = np.asarray(jd, float)
    gmst = (280.46061837 + 360.98564736629 * (jd - 2451545.0)) % 360
    lst = np.radians(gmst + lon)
    A, E, phi = np.radians(az), np.radians(el), np.radians(lat)
    dec = np.arcsin(np.sin(E) * np.sin(phi) + np.cos(E) * np.cos(phi) * np.cos(A))
    H = np.arctan2(-np.sin(A) * np.cos(E), np.sin(E) * np.cos(phi) - np.cos(E) * np.sin(phi) * np.cos(A))
    ra_d, dec_d = _precess_to_j2000(np.degrees(lst - H) % 360, np.degrees(dec) * np.ones_like(jd), jd)
    l, b = radec_to_galactic(ra_d, dec_d)
    return ra_d, dec_d, l, b, np.degrees(H)


def _sun_vector(jd):
    """Geocentric Sun position (AU), J2000 equatorial, low-precision (Astronomical Almanac)."""
    n = jd - 2451545.0
    L = np.radians((280.460 + 0.9856474 * n) % 360)
    g = np.radians((357.528 + 0.9856003 * n) % 360)
    lam = L + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g)
    R = 1.00014 - 0.01671 * np.cos(g) - 0.00014 * np.cos(2 * g)
    eps = np.radians(23.439 - 4e-7 * n)
    return np.array([R * np.cos(lam), R * np.cos(eps) * np.sin(lam), R * np.sin(eps) * np.sin(lam)])


def vlsr_correction(jd, ra, dec, lat, H_deg):
    """Velocity (km/s) to add to a topocentric radial velocity to get the LSR (kinematic, 20 km/s standard solar
    motion) velocity: Earth's orbit + Earth's rotation + the Sun's motion. Accuracy about 0.1 km/s."""
    r, d = np.radians(ra), np.radians(dec)
    n = np.array([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])
    v_earth = -(_sun_vector(jd + 0.5) - _sun_vector(jd - 0.5)) * 1731.456837      # AU/day -> km/s
    v_orb = (v_earth * n).sum(0)
    v_rot = -0.46510 * np.cos(np.radians(lat)) * np.cos(d) * np.sin(np.radians(H_deg))
    ar, ad = np.radians(LSR_APEX[0]), np.radians(LSR_APEX[1])
    v_sun = 20.0 * (np.sin(d) * np.sin(ad) + np.cos(d) * np.cos(ad) * np.cos(r - ar))
    return v_orb + v_rot + v_sun


def hi_velocity_window(l, b, margin=45.0, R0=8.2, V0=220.0):
    """Generous LSR velocity range (km/s) that may contain Galactic HI toward (l, b): a flat rotation curve out to
    30 kpc (4 kpc above the plane), widened by `margin` for random motions and non-circular streaming."""
    lr, br = np.radians(l), np.radians(b)
    zmax = 4.0 if abs(b) < 10 else 2.5
    dmax = min(30.0, zmax / max(np.sin(abs(br)), 1e-3))
    dd = np.linspace(0, dmax, 400) * np.cos(br)
    R = np.sqrt(R0 ** 2 + dd ** 2 - 2 * R0 * dd * np.cos(lr))
    v = (V0 * R0 / np.maximum(R, 0.5) - V0) * np.sin(lr) * np.cos(br)
    return min(v.min(), 0) - margin, max(v.max(), 0) + margin


def _parse_range(text):
    """'a:b' or 'a,b' -> (a, b) floats, or None."""
    if text is None or str(text).strip() == "":
        return None
    s = str(text).replace(",", ":").split(":")
    a, b = float(s[0]), float(s[1])
    return (min(a, b), max(a, b))


def hi_band(nt, nchan, protect="auto", freqs=None, hdr=None, times=None, az_offset=0.0, margin=45.0):
    """Boolean (time, channel) array: True where Galactic HI may be.
    protect:
      'auto'          ezCol header with site + pointing + frequencies -> per-spectrum LSR window from the sky
                      position ('sky'); frequencies only -> 'velocity:-180:180'; nothing known -> no protection
      'off' / None    no protection
      'sky'           as auto, but an error if the header lacks what is needed
      'channels:a:b'  channel numbers a..b (0-based, inclusive)
      'freq:f1:f2'    frequencies in MHz
      'velocity:v1:v2' velocities in km/s (LSR if the sky position is known, otherwise topocentric)
    Returns (band, description)."""
    band = np.zeros((nt, nchan), bool)
    if protect in (None, "", "off", "none", False):
        return band, "off"
    mode, _, arg = str(protect).partition(":")
    mode = mode.lower()
    hdr = hdr or {}
    if freqs is None and {"fmin", "fmax"} <= set(hdr):
        freqs = np.linspace(hdr["fmin"], hdr["fmax"], nchan)
    if freqs is not None and len(freqs) != nchan:
        freqs = None
    if mode == "channels":
        a, b = _parse_range(arg)
        band[:, max(int(a), 0):int(b) + 1] = True
        return band, f"channels {int(a)}-{int(b)}"
    if mode in ("freq", "frequency"):
        if freqs is None:
            raise ValueError("protect freq: the frequency of each channel is not known (give --freq-range)")
        a, b = _parse_range(arg)
        band[:, (freqs >= a) & (freqs <= b)] = True
        return band, f"{a:g}-{b:g} MHz"
    have_sky = times is not None and {"lat", "lon", "az", "el"} <= set(hdr) and freqs is not None
    vtopo = None if freqs is None else (F_HI - np.asarray(freqs)) / F_HI * C_KMS
    if mode == "velocity" and arg:
        if vtopo is None:
            raise ValueError("protect velocity: the frequency of each channel is not known (give --freq-range)")
        a, b = _parse_range(arg)
        if have_sky:
            jd = iso_to_jd(times)
            ra, dec, l, bb, H = sky_position(jd, hdr["lat"], hdr["lon"], hdr["az"] + az_offset, hdr["el"])
            vl = vtopo[None, :] + vlsr_correction(jd, ra, dec, hdr["lat"], H)[:, None]
            band[:] = (vl >= a) & (vl <= b)
            return band, f"LSR {a:g} to {b:g} km/s"
        band[:, (vtopo >= a) & (vtopo <= b)] = True
        return band, f"topocentric {a:g} to {b:g} km/s"
    if mode in ("auto", "sky"):
        if have_sky:
            jd = iso_to_jd(times)
            ra, dec, l, bb, H = sky_position(jd, hdr["lat"], hdr["lon"], hdr["az"] + az_offset, hdr["el"])
            vl = vtopo[None, :] + vlsr_correction(jd, ra, dec, hdr["lat"], H)[:, None]
            for i in range(nt):
                lo, hi = hi_velocity_window(l[i], bb[i], margin)
                band[i] = (vl[i] >= lo) & (vl[i] <= hi)
            return band, (f"sky: Galactic HI window along the scan (l {l.min():.0f}-{l.max():.0f} deg, "
                          f"b {bb.min():.0f} to {bb.max():.0f} deg)")
        if mode == "sky":
            raise ValueError("protect sky: needs site (lat/long), pointing (az/el), frequencies and times")
        if vtopo is not None:
            band[:, np.abs(vtopo) <= 180] = True
            return band, "frequencies only: -180 to +180 km/s around 1420.406 MHz"
        return band, "off (no frequency information - give --protect channels:a:b)"
    raise ValueError(f"unknown protect setting: {protect}")


def protect_hi(mask, z, band, bad=None, strong=STRONG_SIGMA):
    """Inside `band` keep only strong flags (|z| > strong, plus their one-channel guard) and whole bad spectra."""
    if not band.any():
        return mask
    hit = mask & (np.abs(z) > strong)
    strong_m = binary_dilation(hit, structure=np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]], bool)) & mask
    keep = ~band | strong_m
    if bad is not None:
        keep |= np.asarray(bad)[:, None]
    return mask & keep


# ----------------------------------------------------------------------------- filling gaps (missing spectra)
# Spectra that were never recorded (a dropped sample, a short pause) can be estimated where that is reasonable:
# short gaps between real spectra are interpolated channel by channel; optionally a few spectra are extrapolated
# beyond the first / last one from the local linear trend. Longer gaps are not filled - nothing reliable can be
# said about them - and are only reported. Every estimated spectrum is listed, so it can be told apart later.
def find_gaps(t_sec, min_ratio=1.75):
    """Missing spectra from the time stamps (seconds): list of (index after which the gap is, number missing),
    and the normal spacing (median)."""
    t = np.asarray(t_sec, float)
    if len(t) < 3:
        return [], 0.0
    dt = np.diff(t)
    cad = float(np.median(dt[dt > 0])) if (dt > 0).any() else 0.0
    if cad <= 0:
        return [], 0.0
    out = []
    for i in np.where(dt >= min_ratio * cad)[0]:
        out.append((int(i), int(round(dt[i] / cad)) - 1))
    return out, cad


def fill_gaps(t_sec, P, max_gap=10, extend=0, noise=False, mask=None, seed=0, trend_len=21):
    """Estimate missing spectra. t_sec: times (s), P: (time, channel) linear power.
    max_gap  fill gaps of up to this many missing spectra (longer gaps stay empty)
    extend   extrapolate this many spectra before the first and after the last (0 = none; at most max_gap)
    noise    add noise matching the neighbouring spectra (keeps the statistics; default off = smooth estimate)
    mask     optional flags of the input (flagged pixels are not used as interpolation anchors)
    Returns t_new, P_new, filled (bool per new spectrum), report dict."""
    t = np.asarray(t_sec, float)
    P = np.asarray(P, float)
    gaps, cad = find_gaps(t)
    rng = np.random.default_rng(seed)
    T, F = P.shape
    good = np.ones_like(P, bool) if mask is None else ~np.asarray(mask, bool)

    def local_sigma(i0, i1):
        seg = P[max(i0, 0):min(i1, T)]
        if len(seg) < 3:
            return np.zeros(F)
        return np.median(np.abs(np.diff(seg, axis=0)), axis=0) * 1.4826 / np.sqrt(2)

    new_t, new_P, rep = [], [], dict(spacing_s=round(cad, 3), gaps_found=len(gaps), filled=0, not_filled=[],
                                     extended_before=0, extended_after=0)
    for i, n in gaps:
        if n < 1:
            continue
        if n > max_gap:
            rep["not_filled"].append(dict(after=i, missing=n, seconds=round(t[i + 1] - t[i], 1)))
            continue
        ts = t[i] + (t[i + 1] - t[i]) * np.arange(1, n + 1) / (n + 1)
        a, b = P[i], P[i + 1]
        w = ((ts - t[i]) / (t[i + 1] - t[i]))[:, None]
        est = a[None] * (1 - w) + b[None] * w
        # a flagged anchor pixel: use the nearest clean value of that channel instead
        bad_a, bad_b = ~good[i], ~good[i + 1]
        if bad_a.any() or bad_b.any():
            for c in np.where(bad_a | bad_b)[0]:
                gi = np.where(good[:, c])[0]
                if len(gi) >= 2:
                    est[:, c] = np.interp(ts, t[gi], P[gi, c])
        if noise:
            est = est + rng.normal(size=est.shape) * local_sigma(i - 10, i + 11)[None]
        new_t += list(ts); new_P += list(est)
        rep["filled"] += n
    ext = int(min(max(extend, 0), max_gap))
    if ext and T >= 5 and cad > 0:
        k = int(min(trend_len, T))
        for side in ("before", "after"):
            idx = np.arange(k) if side == "before" else np.arange(T - k, T)
            x = t[idx] - t[idx].mean()
            A = np.vstack([np.ones_like(x), x]).T
            sm = median_filter(P[idx], size=(min(5, k), 1), mode="nearest")
            coef, *_ = np.linalg.lstsq(A, sm, rcond=None)
            ts = (t[0] - cad * np.arange(ext, 0, -1)) if side == "before" else (t[-1] + cad * np.arange(1, ext + 1))
            est = coef[0][None] + (ts - t[idx].mean())[:, None] * coef[1][None]
            est = np.maximum(est, 0)
            if noise:
                est = est + rng.normal(size=est.shape) * local_sigma(idx[0], idx[-1] + 1)[None]
            new_t += list(ts); new_P += list(est)
            rep["extended_" + side] = ext
    filled_flag = np.r_[np.zeros(T, bool), np.ones(len(new_t), bool)]
    if new_t:
        t_all = np.r_[t, np.array(new_t)]
        P_all = np.vstack([P, np.array(new_P)])
    else:
        t_all, P_all = t.copy(), P.copy()
    o = np.argsort(t_all, kind="stable")
    return t_all[o], P_all[o], filled_flag[o], rep


def jd_to_iso(jd):
    """Julian dates -> 'YYYY-MM-DDTHH:MM:SS' strings (UTC)."""
    ms = np.round((np.atleast_1d(np.asarray(jd, float)) - 2451545.0) * 86400e3).astype("int64")
    return [str(x)[:19] for x in (np.datetime64("2000-01-01T12:00:00", "ms") + ms.astype("timedelta64[ms]"))]


def write_ezcol_with_inserts(path, data, clean_volt, inserts, drop=None):
    """As write_ezcol, plus estimated spectra: inserts = list of (iso_time, kind 'A'/'R', values array).
    Each estimated row goes after the last original spectrum that is not later than it (before the first spectrum
    if it is earlier than all of them)."""
    tmp = path + ".tmp"
    write_ezcol(tmp, data, clean_volt, drop)
    with open(tmp) as fh:
        lines = fh.read().split("\n")
    os.remove(tmp)
    if lines and lines[-1] == "":
        lines = lines[:-1]
    after = {}                                   # line index -> rows to write after it (-1 = before first spectrum)
    data_lines = []
    for i, s in enumerate(lines):
        p = s.split()
        if p and p[0][:2].isdigit() and "T" in p[0] and len(p) > 8:
            data_lines.append((p[0], i))
    first = data_lines[0][1] if data_lines else len(lines)
    for t, kind, vals in sorted(inserts, key=lambda x: x[0]):
        row = t + " " + " ".join(f"{v:.9g}" for v in vals) + (" R" if kind == "R" else "")
        pos = -1
        for tt, i in data_lines:                 # files are short enough for a linear scan
            if tt <= t:
                pos = i
            else:
                break
        after.setdefault(pos, []).append(row)
    with open(path, "w", newline="\n") as fh:
        for i, s in enumerate(lines):
            if i == first:
                for row in after.get(-1, []):
                    fh.write(row + "\n")
            fh.write(s + "\n")
            for row in after.get(i, []):
                fh.write(row + "\n")


def process_file(path, outdir, threshold=None, window=21, drop_bad=False, bad_fraction=0.08, plots=True,
                 classical=False, protect="auto", az_offset=0.0, strong=STRONG_SIGMA, fill_max=0, extend=0,
                 fill_noise=False):
    """Clean one ezCol file. protect: HI protection (see hi_band); fill_max / extend: estimate missing spectra
    (see fill_gaps; 0 = off)."""
    load_weights()
    threshold = DEFAULT_THRESHOLD if threshold is None else threshold
    d = read_ezcol(path)
    hdr = parse_ezcol_header(d["header"])
    name = os.path.splitext(os.path.basename(path))[0]
    res, clean_volt, drop, info = {}, {}, set(), dict(file=os.path.basename(path))
    inserts, fill_info = [], {}
    for key in ("ant", "ref"):
        V = d[key]
        if len(V) == 0:
            continue
        P = V ** 2
        cleaned, mask, prob, bad = clean_waterfall(P, threshold, window, bad_fraction, sky_stream=(key == "ant"))
        if key == "ant" and protect not in (None, "off", "none", "") and len(P) >= 8:
            band, desc = hi_band(len(P), P.shape[1], protect, hdr=hdr, times=d["t_ant"], az_offset=az_offset)
            info["hi_protect"] = desc
            if band.any():
                n0 = int(mask.sum())
                g = gain_track(P)
                z, _ = zscore(P / g[:, None], window)
                mask = protect_hi(mask, z, band, bad, strong)
                info["hi_flags_released"] = n0 - int(mask.sum())
                cleaned = repair(P / g[:, None], mask, window) * g[:, None]
        res[key] = dict(mask=mask, prob=prob, bad=bad, P=P, cleaned=cleaned)
        clean_volt[key] = (np.sqrt(np.maximum(cleaned, 0)), mask)
        if drop_bad:
            drop |= set(d[key + "_idx"][bad].tolist())
        info[f"{key}_spectra"] = len(V)
        info[f"{key}_flagged_pixel_pct"] = round(100 * mask[~bad].mean(), 4) if (~bad).any() else 100.0
        info[f"{key}_bad_spectra"] = int(bad.sum())
        if classical:
            z, _ = zscore(P, window)
            info[f"{key}_classical_flag_pct"] = round(100 * classical_flags(z).mean(), 4)
        if fill_max > 0 or extend > 0:
            jd = iso_to_jd(d["t_" + key])
            keep = ~bad if drop_bad else np.ones(len(P), bool)
            t_new, P_new, filled, rep = fill_gaps((jd[keep] - jd[0]) * 86400, cleaned[keep], max(fill_max, extend),
                                                  extend, fill_noise, mask[keep])
            iso = jd_to_iso(jd[0] + t_new[filled] / 86400)
            vals = np.sqrt(np.maximum(P_new[filled], 0))
            inserts += [(iso[j], "A" if key == "ant" else "R", vals[j]) for j in range(len(iso))]
            fill_info[key] = dict(rep, times=iso)
            info[f"{key}_spectra_estimated"] = int(filled.sum())
            if rep["not_filled"]:
                info[f"{key}_gaps_too_long"] = len(rep["not_filled"])
    os.makedirs(outdir, exist_ok=True)
    if inserts:
        write_ezcol_with_inserts(os.path.join(outdir, name + "_cleaned.txt"), d, clean_volt, inserts, drop)
        import json
        with open(os.path.join(outdir, name + "_estimated_spectra.json"), "w") as fh:
            json.dump(fill_info, fh, indent=1)
    else:
        write_ezcol(os.path.join(outdir, name + "_cleaned.txt"), d, clean_volt, drop)
    np.savez_compressed(os.path.join(outdir, name + "_rfimask.npz"),
                        **{f"{k}_mask": v["mask"] for k, v in res.items()},
                        **{f"{k}_prob": v["prob"].astype(np.float16) for k, v in res.items()},
                        **{f"{k}_bad": v["bad"] for k, v in res.items()},
                        **{f"t_{k}": np.array(d["t_" + k]) for k in res})
    if plots:
        try:
            _plot(res, os.path.join(outdir, name + "_rfi.png"), name, window)
        except Exception as ex:                                     # plotting is optional
            print("   (plot skipped:", ex, ")")
    return info


def _plot(res, fn, title, window):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = list(res)
    fig, axs = plt.subplots(len(keys), 3, figsize=(17, 4.6 * len(keys)), squeeze=False)
    for r, key in enumerate(keys):
        v = res[key]
        zb, _ = zscore(v["P"], window); za, _ = zscore(v["cleaned"], window)
        for c, (img, ttl) in enumerate(((zb, "before: residual z"), (v["prob"], "network RFI probability"),
                                        (za, "after cleaning: residual z"))):
            ax = axs[r, c]
            if c == 1:
                im = ax.imshow(img.T, aspect="auto", origin="lower", cmap="magma", vmin=0, vmax=1, interpolation="nearest")
            else:
                im = ax.imshow(np.clip(img, -8, 8).T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-8, vmax=8,
                               interpolation="nearest")
            plt.colorbar(im, ax=ax, fraction=.04)
            ax.set_title(f"{key.upper()} stream - {ttl}", fontsize=10)
            ax.set_xlabel("spectrum #"); ax.set_ylabel("channel")
        axs[r, 1].text(0.01, 0.98, f"{100 * v['mask'].mean():.3f}% pixels flagged, {int(v['bad'].sum())} bad spectra",
                       transform=axs[r, 1].transAxes, va="top", color="w", fontsize=9)
    fig.suptitle(f"hi_rfi_clean {__version__}: {title}", fontsize=12)
    fig.tight_layout(); fig.savefig(fn, dpi=80); plt.close(fig)


def main(argv=None):
    sys.stderr.write("EXPERIMENTAL machine-learning software: the network learned from limited data, and its flags\n"
                     "and repairs are approximations that can be wrong. Check results against the raw data. See DISCLAIMER.txt.\n")
    ap = argparse.ArgumentParser(description="Neural-network RFI removal for hydrogen-line (ezCol) data.")
    ap.add_argument("inputs", nargs="+", help="ezCol .txt files or folders containing them")
    ap.add_argument("-o", "--out", default="rfi_cleaned")
    ap.add_argument("--model", default=None, help="a .hirfi model file (default: the weights next to this script)")
    ap.add_argument("--threshold", type=float, default=None, help="default: calibrated value stored with the weights")
    ap.add_argument("--window", type=int, default=21)
    ap.add_argument("--drop-bad", action="store_true")
    ap.add_argument("--bad-fraction", type=float, default=0.08)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--classical", action="store_true")
    ap.add_argument("--protect", default="auto",
                    help="hydrogen-line protection: auto (default: from the ezCol header), off, channels:a:b, "
                         "freq:f1:f2 (MHz), velocity:v1:v2 (km/s)")
    ap.add_argument("--strong", type=float, default=STRONG_SIGMA,
                    help="inside the protected band only flags stronger than this many sigma are kept (default 7)")
    ap.add_argument("--az-offset", type=float, default=0.0, help="pointing correction added to the header azimuth (deg)")
    ap.add_argument("--fill-gaps", type=int, default=0, metavar="N",
                    help="estimate missing spectra in gaps of up to N spectra (default 0 = off)")
    ap.add_argument("--extend", type=int, default=0, metavar="N",
                    help="also extrapolate N spectra before the first and after the last (default 0)")
    ap.add_argument("--fill-noise", action="store_true", help="add matching noise to estimated spectra")
    a = ap.parse_args(argv)
    files = []
    for x in a.inputs:
        files += sorted(glob.glob(os.path.join(x, "*.txt"))) if os.path.isdir(x) else sorted(glob.glob(x))
    if not files:
        sys.exit("no input files found")
    if a.model:
        use_model_file(a.model)
    load_weights()
    if a.threshold is None:
        a.threshold = DEFAULT_THRESHOLD
    print(f"hi_rfi_clean {__version__}: threshold {a.threshold:.3f}")
    rows = []
    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {os.path.basename(f)}", flush=True)
        try:
            info = process_file(f, a.out, a.threshold, a.window, a.drop_bad, a.bad_fraction, not a.no_plots, a.classical,
                                protect=a.protect, az_offset=a.az_offset, strong=a.strong, fill_max=a.fill_gaps,
                                extend=a.extend, fill_noise=a.fill_noise)
            print("   ", ", ".join(f"{k}={v}" for k, v in info.items() if k != "file"))
            rows.append(info)
        except Exception as ex:
            print("   FAILED:", ex)
    if rows:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "file", k))
        with open(os.path.join(a.out, "rfi_summary.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
        print("results in", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
