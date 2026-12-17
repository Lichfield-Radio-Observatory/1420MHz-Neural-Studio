# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - stacked spectra V1.0_171226 (pipeline V1.3_171226) - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Stacked spectra ("waterfall", NMR style) views of the hydrogen-line data and the neural Galaxy model.

Shared design: notes/stacked_spectra_spec_V1.0_171226.md (same names, defaults and colours in every program).
Many HI spectra are drawn one above another, each offset upwards (and sideways with the 2D tilt for the
pseudo-3D look), back to front with the area under each trace filled with the background colour, so the
nearer traces hide the ones behind (hidden-line look).  Position in the Galaxy is the stacking quantity,
the power of the spectrum (brightness temperature T_B [K]) the height.

Stack by (default l):  l  = Galactic longitude | b = Galactic latitude
                       drift = drift-scan order (declination track, then RA)
                       Rt = tangent-point radius R_t = R0 |sin l| (inner Galaxy; outer longitudes at the end)
x axis (default velocity): velocity (LSR, km/s) | frequency (MHz) | distance (kinematic, kpc, from the
                       model's rotation curve; near and far solutions both drawn unless near_only) |
                       R (Galactocentric radius along the line of sight, kpc)
Drawn: observed (solid), neural model (dashed), residual observed - model (thin, off by default).
Markers: v = 0 (local gas), the terminal velocity for each longitude (model rotation curve), and where the
arms cross each line of sight, in the arm colours.  The arms are the ones the pipeline assigns (step11
emission ridges located with the model, cache/arms.json): the neural model's own non-axisymmetric term is
too smooth to give separate arm peaks along a sight line.
Extras: peak ridge-lines joined from trace to trace and labelled with the arm, RFI-flag shading (fraction
of the spectra in each trace that the RFI network flagged at that velocity), animation (GIF), the 3D view
(plotly HTML: lines / filled ribbons / surface, colour by position or power, click a trace to open that
spectrum), CSV export, and comparison of two data sets (map 1 vs map 2).

Usage (from the pipeline folder):
    python stacked_spectra.py                       # the standard set into figures/stacked/
    python stacked_spectra.py --stack-by b --x distance --tilt 0.3 --show-resid
    python stacked_spectra.py --compare "..\\other\\pipeline\\folder"   # this data set vs another
Library: load_dataset(root) -> build_stack(ds, **options) -> plot_2d / plot_3d_png / plot_3d_html /
         export_csv / animate_gif / plot_compare; make_standard_set(root) is used by step9_plots.py.

EXPERIMENTAL machine-learning analysis: the neural model is an approximation that can be wrong.
Permanent BETA, amateur-produced, no guarantees, no liability, use at your own risk.
Problems and ideas: contact@astronomy.me.uk
"""
import os, sys, json, glob, csv, argparse, importlib.util, datetime, html as _html
import numpy as np
import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

MODULE_VERSION = "V1.0_171226"
F0_MHZ, C_KMS = 1420.405751768, 299792.458
R0_DEFAULT = 8.2

# ---- names and defaults (shared with the other programs; see the design note)
STACK_BY = {"l": "Galactic longitude l", "b": "Galactic latitude b",
            "drift": "drift-scan order (Dec track, then RA)", "Rt": "tangent-point radius R_t = R0 |sin l|"}
X_AXES = {"velocity": "LSR velocity [km/s]", "frequency": "frequency (LSR) [MHz]",
          "distance": "kinematic distance along the line of sight [kpc]",
          "R": "Galactocentric radius R along the line of sight [kpc]"}
DEFAULT_BIN = {"l": 4.0, "b": 2.0, "drift": 15.0, "Rt": 0.25}        # deg, deg, deg of RA, kpc
DEFAULTS = dict(stack_by="l", xaxis="velocity", show_obs=True, show_model=True, show_resid=False,
                offset=None, scale=1.0, bin_width=None, every=1, smooth=0.0, normalise=False,
                label_every=None, tilt=0.0, mark_v0=True, mark_terminal=True, mark_arms=True,
                ridges=True, rfi=True, near_only=False, b_max=10.0, b_sigma=4.0,
                l_centre=120.0, l_half=20.0, track=None, curve="model")
# arm colours: the pipeline's arm colours (step12_arms3d.ARMS), darkened for a light background
ARMS = {"outer_arm": ("Outer arm", "#ffb347", "#d97a00"),
        "perseus": ("Perseus arm", "#ff5e7a", "#d81b45"),
        "sagittarius": ("Sagittarius arm (tangent)", "#7dffb0", "#139a4d"),
        "local": ("Local (Orion) arm", "#ffe680", "#a8860a")}
THEMES = {"light": dict(bg="white", fg="#111111", obs="#111111", model="#c0392b", resid="#2c6fbb",
                        muted="#777777", v0="#888888", term="#0099aa", rfi="#ffb3b3", grid="#dddddd"),
          "dark": dict(bg="#070b16", fg="#e8ecf4", obs="#e8ecf4", model="#ff8a65", resid="#64b5f6",
                       muted="#9aa6bd", v0="#9aa6bd", term="#4dd0e1", rfi="#7a2a3a", grid="#1d2740")}
DISCLAIMER_SHORT = ("EXPERIMENTAL machine-learning analysis: the neural model is an approximation that can be wrong. "
                    "Permanent BETA, amateur-produced, no guarantees, no liability, use at your own risk. "
                    "Problems: contact@astronomy.me.uk")


def arm_colour(key, theme="light"):
    return ARMS[key][1] if theme == "dark" else ARMS[key][2]


# ====================================================================== data
def _load_version(root):
    p = os.path.join(root, "version.py")
    out = dict(VERSION_RELEASE="", MAP="map1")
    if os.path.exists(p):
        spec = importlib.util.spec_from_file_location(f"_ver_{abs(hash(root))}", p)
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        out["VERSION_RELEASE"] = getattr(m, "VERSION_RELEASE", ""); out["MAP"] = getattr(m, "MAP", "map1")
        out["PIPELINE"] = getattr(m, "PIPELINE", "")
    return out


def _jd_to_date(jd):
    return (datetime.datetime(2000, 1, 1, 12) + datetime.timedelta(days=float(jd) - 2451545.0)).date()


def _rfi_fraction(root, pix):
    """Fraction of the spectra in each step3 pixel that are blanked (RFI-flagged) at each velocity channel.
    Rebuilt from cache/cal.npz with step3's own selection; cached in cache/stack_rfi_frac.npz.
    Returns None if the pixel layout cannot be reproduced."""
    C = os.path.join(root, "cache"); out = os.path.join(C, "stack_rfi_frac.npz"); cal = os.path.join(C, "cal.npz")
    if not os.path.exists(cal):
        return None
    if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(os.path.join(C, "pix.npz")):
        return np.load(out)["frac"]
    d = np.load(cal)
    T, rms, ra, dec, el, az = d["T"], d["rms"], d["ra"], d["dec"], d["el"], d["az"]
    med = np.nanmedian(rms)
    good = np.isfinite(rms) & (rms < 1.5 * med) & (np.isfinite(T[:, 10:-10]).mean(1) > 0.9)
    rows = []
    for (a, e) in sorted(set(zip(az[good], el[good]))):
        s = good & (az == a) & (el == e)
        edges = np.arange(0, 361, 1.0)
        k = np.digitize(ra[s], edges) - 1
        nan = ~np.isfinite(T[s])
        # only blanks inside the band count (finite data on both sides): band edges are not flags
        fin = ~nan
        inside = (np.maximum.accumulate(fin, 1) & np.maximum.accumulate(fin[:, ::-1], 1)[:, ::-1])
        flag = nan & inside
        for j in range(len(edges) - 1):
            m = k == j
            if m.sum() < 3:
                continue
            rows.append((m.sum(), edges[j] + 0.5, flag[m].mean(0)))
    if len(rows) != len(pix["n"]) or not np.all(np.array([r[0] for r in rows]) == pix["n"]) \
            or not np.allclose([r[1] for r in rows], pix["ra"]):
        print("  stacked_spectra: RFI-flag layout does not match pix.npz; RFI shading off")
        return None
    frac = np.array([r[2] for r in rows], np.float32)
    np.savez_compressed(out, frac=frac)
    return frac


def load_dataset(root, label=None):
    """Everything a stack needs, from the pipeline caches of one data set (no refitting)."""
    root = os.path.abspath(root); C = os.path.join(root, "cache")
    p = np.load(os.path.join(C, "pix.npz"))
    laws = json.load(open(os.path.join(C, "laws.json")))
    Tsys = float(laws["Tsys_from_model_K"][0])
    pc = os.path.join(C, "pred_all_seed0.npy")
    Tmod = np.load(pc) * Tsys if os.path.exists(pc) else None
    if Tmod is not None and len(Tmod) != len(p["l"]):
        Tmod = None
    runs = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(C, "galaxy_nn_seed*.npz")))]
    R0 = float(runs[0].get("R0", R0_DEFAULT)) if runs else R0_DEFAULT
    sys.path.insert(0, root)
    try:
        from galaxy_model import gauge_fix, V0_ADOPTED
    except ImportError:          # galaxy_model needs PyTorch; the stack itself does not (same formula as galaxy_model)
        V0_ADOPTED = 30.32 * R0_DEFAULT - 12.24

        def gauge_fix(V, R, V0=V0_ADOPTED):
            V = np.atleast_2d(np.asarray(V, float))
            VR0 = np.array([np.interp(R0_DEFAULT, R, v) for v in V])
            return V + (np.asarray(R)[None, :] / R0_DEFAULT) * (V0 - VR0)[:, None]
    finally:
        sys.path.pop(0)
    Rg = runs[0]["R"].astype(float)
    Vg = gauge_fix(np.array([r["V"] for r in runs]), Rg).mean(0)
    ver = _load_version(root)
    arms = json.load(open(os.path.join(C, "arms.json"))) if os.path.exists(os.path.join(C, "arms.json")) else {}
    dates = ""
    try:
        jd = np.load(os.path.join(C, "cal.npz"))["jd"]
        dates = f"{_jd_to_date(jd.min()):%d/%m/%y}–{_jd_to_date(jd.max()):%d/%m/%y}"
    except Exception:
        pass
    if label is None:
        label = f"LRO-H1 {'map 2' if ver['MAP'] == 'map2' else 'map 1'}"
    return dict(root=root, label=label, dates=dates, version=ver["VERSION_RELEASE"],
                version_label="map 2 analysis" if ver["MAP"] == "map2" else "pipeline", v=p["v"].astype(float),
                Tobs=np.nan_to_num(p["T"]).astype(float) * Tsys, Tmod=Tmod, Tsys=Tsys,
                l=p["l"], b=p["b"], ra=p["ra"], dec=p["dec"], az=p["az"], el=p["el"],
                rfi=_rfi_fraction(root, p), R0=R0, V0=float(V0_ADOPTED), Rcurve=Rg, Vcurve=Vg, arms=arms,
                flat_curve=False)


# ====================================================================== kinematics
def v_of_R(ds, R, l, b=0.0, curve="model"):
    R = np.maximum(np.asarray(R, float), 0.3)
    V = np.full_like(R, ds["V0"]) if curve == "flat" else np.interp(R, ds["Rcurve"], ds["Vcurve"])
    return (V * ds["R0"] / R - ds["V0"]) * np.sin(np.radians(l)) * np.cos(np.radians(b))


def v_of_d(ds, d, l, b=0.0, curve="model"):
    dp = np.asarray(d, float) * np.cos(np.radians(b))
    R = np.sqrt(ds["R0"] ** 2 + dp ** 2 - 2 * ds["R0"] * dp * np.cos(np.radians(l)))
    return v_of_R(ds, R, l, b, curve)


def terminal_velocity(ds, l, curve="model"):
    """Terminal velocity for inner-Galaxy longitudes (|sin l| R0 tangent point), NaN elsewhere."""
    lw = ((l + 180) % 360) - 180
    if np.cos(np.radians(lw)) <= 0 or abs(lw) < 10:
        return np.nan
    Rt = ds["R0"] * abs(np.sin(np.radians(lw)))
    V = ds["V0"] if curve == "flat" else np.interp(Rt, ds["Rcurve"], ds["Vcurve"])
    return np.sign(lw) * V - ds["V0"] * np.sin(np.radians(lw))


def arm_crossings(ds, l, b, curve="model"):
    """[(key, name, v)] where the pipeline's arms cross the sight line at (l, b); only near the plane."""
    out = []
    if abs(b) > 12:
        return out
    A = ds["arms"]
    for key in ("outer_arm", "perseus"):
        a = A.get(key) or {}
        if a.get("l"):
            la, va = np.array(a["l"]), np.array(a["v"])
            if la.min() - 3 <= l <= la.max() + 3:
                out.append((key, ARMS[key][0], float(np.interp(l, la, va))))
    sg = A.get("sagittarius_tangent_l")
    if sg and sg[0] - 2 <= l <= sg[1] + 2:
        vt = terminal_velocity(ds, l, curve)
        if np.isfinite(vt):
            out.append(("sagittarius", ARMS["sagittarius"][0], float(vt - 8.0)))
    out.append(("local", ARMS["local"][0], 0.0))
    return out


# ====================================================================== the stack
def _weighted_mean(rows, w):
    w = w[:, None]
    return (rows * w).sum(0) / w.sum()


def build_stack(ds, **kw):
    """Bin, average and transform the spectra into a stack.  Options as DEFAULTS."""
    o = dict(DEFAULTS); o.update({k: v for k, v in kw.items() if v is not None or k in ("offset", "track", "label_every")})
    sb, bw = o["stack_by"], o["bin_width"] or DEFAULT_BIN[o["stack_by"]]
    l, b, v = ds["l"], ds["b"], ds["v"]
    lw = ((l + 180) % 360) - 180
    traces = []          # dict(pos, label, group, idx, w, l, b)

    def add(sel, w, pos, label, group=0):
        if sel.sum() == 0:
            return
        idx = np.where(sel)[0]
        ww = w[sel] if w is not None else np.ones(len(idx))
        traces.append(dict(pos=pos, label=label, group=group, idx=idx, w=ww,
                           l=float(np.degrees(np.angle(np.sum(ww * np.exp(1j * np.radians(l[idx])))))) % 360,
                           b=float(np.sum(ww * b[idx]) / ww.sum())))

    if sb in ("l", "Rt"):
        near = np.abs(b) <= o["b_max"]; w = np.exp(-0.5 * (b / o["b_sigma"]) ** 2)
    if sb == "l":
        for c in np.arange(0, 360, bw) + bw / 2:
            sel = near & (np.abs(((l - c + 180) % 360) - 180) < bw / 2)
            add(sel, w, c, f"l = {c:.0f}°")
    elif sb == "b":
        inl = np.abs(((l - o["l_centre"] + 180) % 360) - 180) <= o["l_half"]
        for c in np.arange(-90, 90, bw) + bw / 2:
            add(inl & (np.abs(b - c) < bw / 2), None, c, f"b = {c:+.0f}°")
    elif sb == "drift":
        decs = np.round(ds["dec"], 1); tracks = sorted(set(zip(decs, ds["az"], ds["el"])))
        if o["track"] is not None:
            tracks = [t for t in tracks if abs(t[0] - float(o["track"])) < 1.0]
        k = 0
        for g, (dd, a_, e_) in enumerate(tracks):
            tsel = (decs == dd) & (ds["az"] == a_) & (ds["el"] == e_)
            for c in np.arange(0, 360, bw) + bw / 2:
                sel = tsel & (np.abs(((ds["ra"] - c + 180) % 360) - 180) < bw / 2)
                if sel.sum():
                    add(sel, None, k, f"Dec {dd:+.0f}° RA {c:.0f}°", group=g); k += 1
    elif sb == "Rt":
        inner = near & (np.cos(np.radians(lw)) > 0) & (np.abs(lw) >= 10)
        Rt = ds["R0"] * np.abs(np.sin(np.radians(lw)))
        for c in np.arange(0, ds["R0"] + bw, bw) + bw / 2:
            add(inner & (np.abs(Rt - c) < bw / 2), w, c, f"R_t = {c:.2f} kpc")
        top = max([t["pos"] for t in traces], default=ds["R0"]) + bw
        outer = near & ~inner
        for j, c in enumerate(np.arange(90, 270, 10.0) + 5):
            sel = outer & (np.abs(((l - c + 180) % 360) - 180) < 5)
            add(sel, w, top + j * bw * 1.5, f"outer, l = {c:.0f}°", group=1)
    else:
        raise ValueError(f"stack_by must be one of {list(STACK_BY)}")
    traces = [t for t in traces if len(t["idx"])][:: max(1, int(o["every"]))]
    if not traces:
        raise ValueError("no spectra in the selection")
    # spectra (K) in velocity
    sm = o["smooth"] / (v[1] - v[0]) if o["smooth"] else 0
    for t in traces:
        t["obs_v"] = _weighted_mean(ds["Tobs"][t["idx"]], t["w"])
        t["mod_v"] = _weighted_mean(ds["Tmod"][t["idx"]], t["w"]) if ds["Tmod"] is not None else None
        t["rfi_v"] = _weighted_mean(ds["rfi"][t["idx"]], t["w"]) if ds.get("rfi") is not None else None
        if sm:
            t["obs_v"] = gaussian_filter1d(t["obs_v"], sm)
            if t["mod_v"] is not None:
                t["mod_v"] = gaussian_filter1d(t["mod_v"], sm)
        t["norm"] = 1.0
        if o["normalise"]:
            t["norm"] = 1.0 / max(np.nanmax(t["obs_v"]), 1e-6)
        t["v_term"] = terminal_velocity(ds, t["l"], o["curve"]) if abs(t["b"]) <= 12 else np.nan
        t["arms"] = arm_crossings(ds, t["l"], t["b"], o["curve"])
    # x axis
    xa = o["xaxis"]
    if xa == "velocity":
        x = v.copy()
    elif xa == "frequency":
        x = F0_MHZ * (1 - v / C_KMS)
    elif xa in ("distance", "R"):
        x = np.arange(0, 22.0001, 0.05)
    else:
        raise ValueError(f"xaxis must be one of {list(X_AXES)}")
    if xa in ("distance", "R"):
        traces = [t for t in traces if abs(np.sin(np.radians(t["l"]))) >= np.sin(np.radians(15))]
        if not traces:
            raise ValueError("no sight lines with a usable kinematic distance (all within 15 deg of l = 0 or 180)")
    for t in traces:
        if xa in ("velocity", "frequency"):
            t["vx"] = v.copy()
        elif xa == "distance":
            t["vx"] = v_of_d(ds, x, t["l"], t["b"], o["curve"])
            if o["near_only"]:
                lw_ = ((t["l"] + 180) % 360) - 180
                if np.cos(np.radians(lw_)) > 0:
                    t["vx"] = np.where(x <= ds["R0"] * np.cos(np.radians(lw_)), t["vx"], np.nan)
        else:
            lw_ = ((t["l"] + 180) % 360) - 180
            Rmin = ds["R0"] * abs(np.sin(np.radians(lw_))) if np.cos(np.radians(lw_)) > 0 else ds["R0"]
            t["vx"] = np.where(x >= Rmin, v_of_R(ds, x, t["l"], t["b"], o["curve"]), np.nan)
        res = lambda arr: (np.interp(t["vx"], v, arr, left=np.nan, right=np.nan) if xa in ("distance", "R") else arr.copy())
        t["obs"] = res(t["obs_v"]) * t["norm"]
        t["mod"] = res(t["mod_v"]) * t["norm"] if t["mod_v"] is not None else None
        t["res"] = (t["obs"] - t["mod"]) if t["mod"] is not None else None
        t["rfi_x"] = res(t["rfi_v"]) if t["rfi_v"] is not None else None
    st = dict(ds=ds, opts=o, x=x, traces=traces, xlabel=X_AXES[xa],
              ylabel="normalised power" if o["normalise"] else "T_B [K]")
    st["ridges"] = find_ridges(st) if (o["ridges"] and xa in ("velocity", "frequency")) else []
    return st


def x_of_v(st, t, vm):
    """x positions on trace t where the velocity equals vm (two for the near/far distance case)."""
    xa = st["opts"]["xaxis"]
    if xa == "velocity":
        return [vm]
    if xa == "frequency":
        return [F0_MHZ * (1 - vm / C_KMS)]
    vx, x = t["vx"], st["x"]; out = []
    dlt = vx - vm
    ok = np.isfinite(dlt)
    for i in np.where(ok[:-1] & ok[1:] & (np.sign(dlt[:-1]) != np.sign(dlt[1:])))[0]:
        out.append(x[i] + (x[i + 1] - x[i]) * dlt[i] / (dlt[i] - dlt[i + 1]))
    return out


# ====================================================================== ridges (peak tracks)
def find_ridges(st, tol=12.0, min_len=4, gap=2):
    v = st["ds"]["v"]; T = st["traces"]
    allmax = np.nanpercentile([np.nanmax(t["obs_v"] * t["norm"]) for t in T], 90)
    peaks = []
    for t in T:
        s = gaussian_filter1d(t["obs_v"] * t["norm"], 1.5)
        i, _ = find_peaks(s, prominence=0.05 * allmax, height=0.04 * allmax)
        peaks.append([(v[j], s[j]) for j in i if -190 < v[j] < 190])
    ridges = []
    for k, pk in enumerate(peaks):
        used = set()
        live = [r for r in ridges if k - r["pts"][-1][0] <= gap and r["group"] == T[k]["group"]]
        live.sort(key=lambda r: -len(r["pts"]))
        for r in live:
            vl = r["pts"][-1][1]
            cand = [(abs(vv - vl), j) for j, (vv, _) in enumerate(pk) if j not in used and abs(vv - vl) <= tol]
            if cand:
                j = min(cand)[1]; used.add(j); r["pts"].append((k, pk[j][0]))
        for j, (vv, _) in enumerate(pk):
            if j not in used:
                ridges.append(dict(pts=[(k, vv)], group=T[k]["group"]))
    ridges = [r for r in ridges if len(r["pts"]) >= min_len]
    for r in ridges:        # the arm the pipeline assigns: nearest arm crossing (within 15 km/s) on most points
        votes = {}
        for k, vv in r["pts"]:
            best = min(((abs(vv - va), key) for key, _, va in T[k]["arms"]), default=(99, None))
            if best[0] <= 15:
                votes[best[1]] = votes.get(best[1], 0) + 1
        key = max(votes, key=votes.get) if votes else None
        r["arm"] = key if key and votes[key] >= 0.5 * len(r["pts"]) else None
    return ridges


# ====================================================================== 2D
def _layout(st, offset, tilt):
    T = st["traces"]; n = len(T)
    peak = np.nanpercentile([np.nanmax(t["obs"]) if np.isfinite(t["obs"]).any() else 0 for t in T], 75)
    off = offset if offset else max(peak, 1e-6) * (0.32 if n > 25 else 0.5)
    x = st["x"]; span = np.nanmax(x) - np.nanmin(x)
    dx = (tilt * 0.45 * span / max(n - 1, 1)) if tilt else 0.0
    return off, dx, peak


def plot_2d(st, ax=None, theme="light", title=None, offset=None, scale=None, tilt=None, label_every=None,
            show_obs=None, show_model=None, show_resid=None, highlight=None, legend=True):
    """Hidden-line stacked spectra in a matplotlib axes. Returns (fig, ax, artists for animation)."""
    o = st["opts"]; th = THEMES[theme]
    scale = o["scale"] if scale is None else scale
    tilt = o["tilt"] if tilt is None else tilt
    show_obs = o["show_obs"] if show_obs is None else show_obs
    show_model = o["show_model"] if show_model is None else show_model
    show_resid = o["show_resid"] if show_resid is None else show_resid
    T = st["traces"]; n = len(T); x = st["x"]
    off, dx, peak = _layout(st, offset or o["offset"], tilt)
    if ax is None:
        fig = plt.figure(figsize=(15, min(4.5 + 0.17 * n, 17)), facecolor=th["bg"])
        ax = fig.add_subplot(111, facecolor=th["bg"])
    fig = ax.figure
    ax.set_facecolor(th["bg"])
    le = label_every or o["label_every"] or max(1, int(np.ceil(n / 16)))
    flip = o["xaxis"] == "frequency"
    for k in range(n - 1, -1, -1):                       # back (top) to front (bottom)
        t = T[k]; y0 = k * off; xs = x + k * dx; z = 10 + 4 * (n - k)
        obs = t["obs"] * scale
        ok = np.isfinite(obs)
        ax.fill_between(xs, y0, np.where(ok, y0 + obs, y0), where=ok, facecolor=th["bg"], edgecolor="none", zorder=z, interpolate=True)
        if o["rfi"] and t.get("rfi_x") is not None:
            fl = np.nan_to_num(t["rfi_x"]) > 0.15
            if fl.any():
                ax.fill_between(xs, y0, np.where(ok, y0 + obs, y0), where=fl & ok, facecolor=th["rfi"], edgecolor="none", zorder=z + 0.1, step="mid")
        if show_model and t["mod"] is not None:
            ax.plot(xs, y0 + t["mod"] * scale, ls=(0, (4, 2)), color=th["model"], lw=0.9, zorder=z + 0.5)
        if show_resid and t["res"] is not None:
            ax.plot(xs, y0 + t["res"] * scale, color=th["resid"], lw=0.6, zorder=z + 0.4)
        if show_obs:
            ax.plot(xs, y0 + obs, color=th["obs"], lw=0.9 if n < 60 else 0.6, zorder=z + 0.6)
        else:
            ax.plot(xs, np.full_like(xs, y0), color=th["muted"], lw=0.4, zorder=z + 0.6)
        if (k % le == 0 and o["stack_by"] != "drift") or (o["stack_by"] == "drift" and (k == 0 or T[k - 1]["group"] != t["group"])):
            x_lab = (np.nanmax(xs[ok]) if flip else np.nanmin(xs[ok])) if ok.any() else xs[0]
            ax.text(x_lab - (-1 if flip else 1) * 0.01 * (x.max() - x.min()), y0, t["label"], ha="right",
                    va="bottom", fontsize=7.5, color=th["fg"], zorder=z + 0.7, clip_on=False)
        # small markers on the trace (hidden by nearer traces): arm crossings as dots on the curve
        if o["mark_arms"]:
            for key, name, va in t["arms"]:
                if key == "local":
                    continue
                for xm in x_of_v(st, t, va):
                    ym = np.interp(xm, x, np.nan_to_num(obs))
                    ax.plot(xm + k * dx, y0 + ym, "o", ms=3.2, color=arm_colour(key, theme), zorder=z + 0.65, mec="none")
    # guide lines through the stack (v = 0, terminal velocity) drawn over everything, thin
    def guide(vfun, **kw):
        xs_, ys_ = [], []
        for k, t in enumerate(T):
            vv = vfun(t)
            pts = x_of_v(st, t, vv) if np.isfinite(vv) else []
            if pts:
                xs_.append(pts[0] + k * dx); ys_.append(k * off)
            else:
                xs_.append(np.nan); ys_.append(np.nan)
        ax.plot(xs_, ys_, zorder=10 + 4 * n + 5, **kw)
    if o["mark_v0"] and o["xaxis"] in ("velocity", "frequency"):
        guide(lambda t: 0.0, color=th["v0"], lw=0.8, ls=":", label="v = 0 (local gas)")
    if o["mark_terminal"]:
        guide(lambda t: t["v_term"], color=th["term"], lw=1.1, ls="--", label="terminal velocity (model curve)")
    # ridge lines (peak tracks), labelled with the arm
    labelled = set()
    for r in st["ridges"]:
        ks = [k for k, _ in r["pts"]]
        xr = [x_of_v(st, T[k], vv)[0] + k * dx for k, vv in r["pts"]]
        yr = [k * off + np.interp(x_of_v(st, T[k], vv)[0], x, np.nan_to_num(T[k]["obs"] * scale)) for k, vv in r["pts"]]
        col = arm_colour(r["arm"], theme) if r["arm"] else th["muted"]
        ax.plot(xr, yr, color=col, lw=2.0 if r["arm"] else 0.8, alpha=0.85 if r["arm"] else 0.6, zorder=10 + 4 * n + 6,
                solid_capstyle="round")
        if r["arm"] and r["arm"] not in labelled:
            labelled.add(r["arm"])
            j = int(np.argmax(ks))
            ax.annotate(ARMS[r["arm"]][0], (xr[j], yr[j]), xytext=(6, 6), textcoords="offset points", fontsize=9,
                        color=col, weight="bold", zorder=10 + 4 * n + 7,
                        bbox=dict(boxstyle="round,pad=0.2", fc=th["bg"], ec=col, lw=0.6, alpha=0.9))
    # highlight (animation)
    art = None
    if highlight is not None:
        k = highlight; t = T[k]
        art = ax.plot(x + k * dx, k * off + t["obs"] * scale, color="#ff9800", lw=2.4, zorder=10 + 4 * n + 8)[0]
    # axes, scale bar, legend
    xlo, xhi = np.nanmin(x), np.nanmax(x) + (n - 1) * dx
    if o["xaxis"] == "velocity":
        xlo, xhi = max(xlo, -190), min(xhi, 190 + (n - 1) * dx)
    ax.set_xlim(xlo, xhi)
    if flip:
        ax.invert_xaxis()
    ax.set_ylim(-0.5 * off, (n - 1) * off + 1.25 * peak * scale + 0.5 * off)
    ax.set_yticks([])
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(th["muted"]); ax.tick_params(colors=th["fg"])
    ax.grid(False)
    ax.set_xlabel(st["xlabel"] + ("   (axis applies to the front trace; tilt shifts each trace sideways)" if dx else ""), color=th["fg"])
    bar = 10 ** np.floor(np.log10(max(peak * scale, 1e-6)))
    if peak * scale / bar < 2:
        bar /= 2
    sgn = -1 if flip else 1
    xb = (xlo if flip else xhi) + sgn * 0.012 * (xhi - xlo)
    ax.plot([xb, xb], [0, bar], color=th["fg"], lw=2, zorder=999, clip_on=False)
    ax.text(xb + sgn * 0.006 * (xhi - xlo), bar / 2,
            f"{bar:g} {'(norm.)' if o['normalise'] else 'K'}", ha="left", va="center",
            fontsize=8, color=th["fg"], zorder=999, clip_on=False)
    ax.set_ylabel(f"{STACK_BY[o['stack_by']]}  →  (front trace at the bottom; spacing {off:.3g} "
                  f"{'(norm.)' if o['normalise'] else 'K'})", color=th["muted"], fontsize=9)
    wl = max(len(t["label"]) for t in T)
    ax.yaxis.set_label_coords(-(0.6 + 0.075 * wl) / (ax.get_position().width * fig.get_figwidth()), 0.5)
    if legend:
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        h = []
        if show_obs:
            h.append(Line2D([], [], color=th["obs"], lw=1, label="observed (cleaned)"))
        if show_model and st["ds"]["Tmod"] is not None:
            h.append(Line2D([], [], color=th["model"], lw=1, ls=(0, (4, 2)), label="neural model"))
        if show_resid:
            h.append(Line2D([], [], color=th["resid"], lw=0.8, label="residual (obs − model)"))
        if o["mark_v0"] and o["xaxis"] in ("velocity", "frequency"):
            h.append(Line2D([], [], color=th["v0"], lw=0.8, ls=":", label="v = 0"))
        if o["mark_terminal"]:
            h.append(Line2D([], [], color=th["term"], lw=1.1, ls="--", label="terminal velocity"))
        if o["rfi"] and st["ds"].get("rfi") is not None:
            h.append(Patch(facecolor=th["rfi"], label="RFI-flagged channels (>15% of spectra)"))
        for key in ("outer_arm", "perseus", "sagittarius"):
            if any(key == a[0] for t in T for a in t["arms"]):
                h.append(Line2D([], [], color=arm_colour(key, theme), marker="o", ms=4, lw=2, label=ARMS[key][0]))
        if st["ridges"]:
            h.append(Line2D([], [], color=th["muted"], lw=0.8, label="peak ridge (no arm assigned)"))
        lg = ax.legend(handles=h, loc="upper left", bbox_to_anchor=(1.04, 1.0), fontsize=8, framealpha=0.92, facecolor=th["bg"], edgecolor=th["muted"])
        for tx in lg.get_texts():
            tx.set_color(th["fg"])
        lg.set_zorder(2000)
    ds = st["ds"]
    ax.set_title(title or default_title(st), color=th["fg"], fontsize=11.5, loc="left")
    return fig, ax, art


def default_title(st):
    ds, o = st["ds"], st["opts"]
    return (f"Stacked HI spectra – {ds['label']} ({ds['dates']}), stacked by {STACK_BY[o['stack_by']]}\n"
            f"{ds['version_label']} {ds['version']}, stacked_spectra {MODULE_VERSION}, made {datetime.date.today():%d/%m/%y}")


def save_2d(st, path, svg=True, **kw):
    fig, ax, _ = plot_2d(st, **kw)
    fig.text(0.01, 0.003, DISCLAIMER_SHORT, fontsize=6.5, color=THEMES[kw.get("theme", "light")]["muted"])
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
    if svg:
        fig.savefig(os.path.splitext(path)[0] + ".svg", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


# ====================================================================== 3D (static, matplotlib) for reports
def plot_3d_png(st, path, theme="light", elev=28, azim=-62, max_traces=60):
    from mpl_toolkits.mplot3d.art3d import PolyCollection
    th = THEMES[theme]; T = st["traces"]; x = st["x"]
    step = max(1, int(np.ceil(len(T) / max_traces)))
    sub = list(range(0, len(T), step))
    pos = np.arange(len(T)) if st["opts"]["stack_by"] in ("drift", "Rt") else np.array([t["pos"] for t in T])
    fig = plt.figure(figsize=(13, 9), facecolor=th["bg"]); ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(th["bg"])
    verts, cols = [], []
    cm = plt.get_cmap("viridis")
    for j, k in enumerate(sub[::-1]):
        y = np.nan_to_num(T[k]["obs"]); ok = np.isfinite(T[k]["obs"])
        xs, ys = x[ok], y[ok]
        if len(xs) < 2:
            continue
        verts.append([(xs[0], 0)] + list(zip(xs, ys)) + [(xs[-1], 0)])
        cols.append(cm(k / max(len(T) - 1, 1)))
    pcol = PolyCollection(verts, facecolors=[(*c[:3], 0.55) for c in cols], edgecolors=[c for c in cols], linewidths=0.7)
    ax.add_collection3d(pcol, zs=[pos[k] for k in sub[::-1]][:len(verts)], zdir="y")
    if st["opts"]["show_model"] and T[0]["mod"] is not None:
        for k in sub:
            ax.plot(x, np.full_like(x, pos[k]), np.nan_to_num(T[k]["mod"]), color=th["model"], lw=0.6, ls="--", alpha=0.8)
    for r in st["ridges"]:
        if r["arm"]:
            xr = [x_of_v(st, T[k], vv)[0] for k, vv in r["pts"]]
            ax.plot(xr, [pos[k] for k, _ in r["pts"]],
                    [np.interp(xx, x, np.nan_to_num(T[k]["obs"])) for xx, (k, _) in zip(xr, r["pts"])],
                    color=arm_colour(r["arm"], theme), lw=2.5)
    xm = (max(np.nanmin(x), -190), min(np.nanmax(x), 190)) if st["opts"]["xaxis"] == "velocity" else (np.nanmin(x), np.nanmax(x))
    ax.set_xlim(*xm); ax.set_ylim(pos.min(), pos.max())
    ax.set_zlim(0, np.nanpercentile([np.nanmax(t["obs"]) for t in T], 99) * 1.1)
    ax.set_xlabel(st["xlabel"], color=th["fg"]); ax.set_zlabel(st["ylabel"], color=th["fg"])
    ax.set_ylabel(STACK_BY[st["opts"]["stack_by"]] + (" (trace number)" if st["opts"]["stack_by"] in ("drift", "Rt") else ""), color=th["fg"])
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(default_title(st).replace("Stacked HI spectra", "Stacked HI spectra in 3D"), color=th["fg"], fontsize=11, loc="left")
    fig.text(0.01, 0.01, DISCLAIMER_SHORT, fontsize=6.5, color=th["muted"])
    fig.savefig(path, dpi=100, bbox_inches="tight", facecolor=fig.get_facecolor()); plt.close(fig)
    return path


# ====================================================================== 3D interactive (plotly HTML)
def plot_3d_html(st, path, title=None, extra_links=None):
    """Rotatable 3D stack: lines or filled ribbons, colour by position or power, or a surface; click a
    trace to open that single spectrum below the 3D view."""
    import plotly.graph_objects as go
    T = st["traces"]; x = st["x"]; o = st["opts"]; ds = st["ds"]
    ordinal = o["stack_by"] in ("drift", "Rt")
    pos = np.arange(len(T), dtype=float) if ordinal else np.array([t["pos"] for t in T], float)
    xm = (x >= -190) & (x <= 190) if o["xaxis"] == "velocity" else np.ones(len(x), bool)
    xx = x[xm]
    zmax = float(np.nanpercentile([np.nanmax(t["obs"]) for t in T], 99) * 1.1)
    groups = {}

    def nanjoin(arrs, sep=None):
        out = []
        for a in arrs:
            out += [float(q) if isinstance(q, (float, np.floating, int, np.integer)) else q for q in a] + [sep]
        return out
    lx = nanjoin([xx for _ in T]); ly = nanjoin([np.full(len(xx), p) for p in pos])
    lz = nanjoin([np.where(np.isfinite(t["obs"][xm]), t["obs"][xm], None) for t in T])
    cpos = nanjoin([np.full(len(xx), p) for p in pos], 0.0); cpow = nanjoin([np.nan_to_num(t["obs"][xm]) for t in T], 0.0)
    cd = nanjoin([np.full(len(xx), k) for k in range(len(T))])
    txt = nanjoin([[t["label"]] * len(xx) for t in T])
    hov = "%{text}<br>x = %{x:.2f}<br>T = %{z:.1f}<extra></extra>"
    groups["lines_pos"] = [go.Scatter3d(x=lx, y=ly, z=lz, mode="lines", customdata=cd, text=txt, hovertemplate=hov,
                                        line=dict(color=cpos, colorscale="Viridis", width=3), name="observed (colour = position)")]
    groups["lines_pow"] = [go.Scatter3d(x=lx, y=ly, z=lz, mode="lines", customdata=cd, text=txt, hovertemplate=hov,
                                        line=dict(color=cpow, colorscale="Inferno", width=3, cmin=0, cmax=zmax),
                                        name="observed (colour = power)")]
    rib_pos, rib_pow = [], []
    dy = (np.median(np.diff(np.sort(pos))) if len(pos) > 1 else 1.0) * 0.0
    for k, t in enumerate(T):
        z = np.where(np.isfinite(t["obs"][xm]), t["obs"][xm], np.nan)
        Z = np.vstack([np.zeros_like(z) * np.where(np.isfinite(z), 1, np.nan), z])
        X = np.vstack([xx, xx]).astype(np.float32); Y = np.full_like(X, pos[k] + dy); Z = Z.astype(np.float32)
        common = dict(x=X, y=Y, z=Z, showscale=False, customdata=np.full(X.shape, k, dtype=np.int16),
                      hovertemplate=_html.escape(t["label"]) + "<br>x = %{x:.2f}<br>T = %{z:.1f}<extra></extra>",
                      opacity=0.92, showlegend=(k == 0))
        rib_pos.append(go.Surface(surfacecolor=np.full(X.shape, pos[k]), colorscale="Viridis", cmin=pos.min(), cmax=pos.max(),
                                  name="filled ribbons (colour = position)", legendgroup="rp", **common))
        rib_pow.append(go.Surface(surfacecolor=np.nan_to_num(Z), colorscale="Inferno", cmin=0, cmax=zmax,
                                  name="filled ribbons (colour = power)", legendgroup="rw", **common))
    groups["ribbons_pos"] = rib_pos; groups["ribbons_pow"] = rib_pow
    Zs = np.array([t["obs"][xm] for t in T])
    groups["surface"] = [go.Surface(x=xx, y=pos, z=Zs, colorscale="Inferno", cmin=0, cmax=zmax, name="surface",
                                    colorbar=dict(title=st["ylabel"], len=0.6), customdata=np.repeat(np.arange(len(T))[:, None], len(xx), 1),
                                    hovertemplate="x = %{x:.2f}<br>T = %{z:.1f}<extra></extra>", showlegend=True)]
    common_tr = []
    if T[0]["mod"] is not None:
        common_tr.append(go.Scatter3d(x=lx, y=ly, z=nanjoin([np.where(np.isfinite(t["mod"][xm]), t["mod"][xm], None) for t in T]),
                                      mode="lines", line=dict(color="#c0392b", width=2, dash="dash"), name="neural model (dashed)",
                                      hoverinfo="skip", visible="legendonly" if len(T) > 80 else True))
        common_tr.append(go.Scatter3d(x=lx, y=ly, z=nanjoin([np.where(np.isfinite(t["res"][xm]), t["res"][xm], None) for t in T]),
                                      mode="lines", line=dict(color="#2c6fbb", width=1.5), name="residual (obs − model)",
                                      hoverinfo="skip", visible="legendonly"))
    if o["rfi"] and T[0].get("rfi_x") is not None:
        rx, ry, rz = [], [], []
        for k, t in enumerate(T):
            f = (np.nan_to_num(t["rfi_x"][xm]) > 0.15) & np.isfinite(t["obs"][xm])
            rx += list(xx[f]); ry += [pos[k]] * int(f.sum()); rz += list(t["obs"][xm][f])
        if rx:
            common_tr.append(go.Scatter3d(x=rx, y=ry, z=rz, mode="markers", marker=dict(size=2.5, color="#ff4d4d"),
                                          name="RFI-flagged channels", hoverinfo="skip"))
    for key in ("outer_arm", "perseus", "sagittarius"):
        px, py, pz = [], [], []
        for k, t in enumerate(T):
            for kk, _, va in t["arms"]:
                if kk == key:
                    for xv in x_of_v(st, t, va):
                        px.append(xv); py.append(pos[k]); pz.append(float(np.interp(xv, x, np.nan_to_num(t["obs"]))))
        if px:
            common_tr.append(go.Scatter3d(x=px, y=py, z=pz, mode="markers", marker=dict(size=4, color=ARMS[key][2]),
                                          name=f"{ARMS[key][0]} crossing", hovertemplate=ARMS[key][0] + "<extra></extra>"))
    for r in st["ridges"]:
        if not r["arm"]:
            continue
        xr = [x_of_v(st, T[k], vv)[0] for k, vv in r["pts"]]
        common_tr.append(go.Scatter3d(x=xr, y=[pos[k] for k, _ in r["pts"]],
                                      z=[float(np.interp(a, x, np.nan_to_num(T[k]["obs"]))) for a, (k, _) in zip(xr, r["pts"])],
                                      mode="lines", line=dict(color=ARMS[r["arm"]][2], width=8), name=f"ridge: {ARMS[r['arm']][0]}"))
    if o["mark_terminal"]:
        tx_, ty_ = [], []
        for k, t in enumerate(T):
            pts = x_of_v(st, t, t["v_term"]) if np.isfinite(t["v_term"]) else []
            tx_.append(pts[0] if pts else None); ty_.append(pos[k])
        common_tr.append(go.Scatter3d(x=tx_, y=ty_, z=[0] * len(T), mode="lines", line=dict(color="#0099aa", width=4, dash="dash"),
                                      name="terminal velocity"))
    order = ["lines_pos", "lines_pow", "ribbons_pos", "ribbons_pow", "surface"]
    names = {"lines_pos": "Lines · colour by position", "lines_pow": "Lines · colour by power",
             "ribbons_pos": "Ribbons · colour by position", "ribbons_pow": "Ribbons · colour by power",
             "surface": "Surface joining the traces"}
    data, owner = [], []
    for g in order:
        for tr in groups[g]:
            tr.visible = (g == "lines_pos"); data.append(tr); owner.append(g)
    for tr in common_tr:
        data.append(tr); owner.append(None)
    buttons = []
    for g in order:
        vis = [(True if ow == g else False) if ow is not None else (tr.visible if tr.visible is not None else True)
               for ow, tr in zip(owner, data)]
        buttons.append(dict(label=names[g], method="restyle", args=[{"visible": vis}]))
    fig = go.Figure(data=data)
    ytitle = STACK_BY[o["stack_by"]] + (" (trace)" if ordinal else (" [deg]" if o["stack_by"] in ("l", "b") else ""))
    yaxis = dict(title=ytitle)
    if ordinal:
        tk = list(range(0, len(T), max(1, len(T) // 12)))
        yaxis.update(tickvals=[pos[k] for k in tk], ticktext=[T[k]["label"] for k in tk])
    xr_ = [max(float(np.nanmin(x)), -190), min(float(np.nanmax(x)), 190)] if o["xaxis"] == "velocity" else None
    fig.update_layout(
        title=dict(text=(title or default_title(st)).replace("\n", "<br><sup>") + "</sup>", x=0.01),
        scene=dict(xaxis=dict(title=st["xlabel"], range=xr_, autorange="reversed" if o["xaxis"] == "frequency" else True),
                   yaxis=yaxis, zaxis=dict(title=st["ylabel"]), aspectmode="manual",
                   aspectratio=dict(x=1.6, y=1.4, z=0.6), camera=dict(eye=dict(x=-1.4, y=-1.6, z=0.9))),
        updatemenus=[dict(type="dropdown", buttons=buttons, x=0.0, y=1.0, xanchor="left", yanchor="top", showactive=True)],
        legend=dict(x=1.0, y=1.0, xanchor="right", bgcolor="rgba(255,255,255,0.85)"), margin=dict(l=0, r=0, t=80, b=0),
        height=760)
    if xr_ is None:
        fig.layout.scene.xaxis.range = None
    div = fig.to_html(include_plotlyjs=True, full_html=False, div_id="stack3d")
    spec = [dict(label=t["label"], obs=[None if not np.isfinite(a) else round(float(a), 3) for a in t["obs"][xm]],
                 mod=None if t["mod"] is None else [None if not np.isfinite(a) else round(float(a), 3) for a in t["mod"][xm]])
            for t in T]
    links = "".join(f' · <a href="{_html.escape(h)}">{_html.escape(n)}</a>' for n, h in (extra_links or []))
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{_html.escape(default_title(st).splitlines()[0])}</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:10px 18px;color:#111}} .note{{font-size:12px;color:#555;border-left:3px solid #c0392b;padding-left:8px}}
#one{{height:330px}}</style></head><body>
<p class="note"><b>Stacked spectra in 3D.</b> Drag to rotate, scroll to zoom. The drop-down (top left) switches between lines and filled
ribbons, colour by position or by power, and a surface joining the traces. Legend entries switch the model, residual, RFI flags,
arm crossings and ridges on and off. <b>Click a trace</b> to open that one spectrum below.{links}<br>
<b>Experimental machine-learning analysis:</b> the neural model is an approximation that can be wrong. Permanent BETA, amateur-produced,
no guarantees, no liability, use at your own risk. Problems: contact@astronomy.me.uk</p>
{div}
<div id="one"></div>
<script>
var X={json.dumps([round(float(a), 4) for a in xx])}; var S={json.dumps(spec)};
function showOne(k){{var s=S[k]; var tr=[{{x:X,y:s.obs,mode:'lines',name:'observed',line:{{color:'#111'}}}}];
 if(s.mod){{tr.push({{x:X,y:s.mod,mode:'lines',name:'neural model',line:{{color:'#c0392b',dash:'dash'}}}});
  tr.push({{x:X,y:s.obs.map(function(a,i){{return (a===null||s.mod[i]===null)?null:a-s.mod[i];}}),mode:'lines',name:'residual',line:{{color:'#2c6fbb',width:1}},visible:'legendonly'}});}}
 Plotly.newPlot('one',tr,{{title:{{text:'Single spectrum: '+s.label,x:0.01}},xaxis:{{title:{json.dumps(st['xlabel'])}{", autorange:'reversed'" if o['xaxis'] == 'frequency' else ''}}},
  yaxis:{{title:{json.dumps(st['ylabel'])}}},margin:{{t:40,l:60,r:10,b:45}}}});}}
function bindClick(){{var g=document.getElementById('stack3d'); if(!g||!g.on){{setTimeout(bindClick,200);return;}}
 g.on('plotly_click',function(ev){{var p=ev.points[0]; var k=p.customdata;
 if(Array.isArray(k))k=k[0]; if(k===undefined||k===null)return; showOne(Math.round(k));}});}}
bindClick();
showOne(0);
</script></body></html>"""
    open(path, "w", encoding="utf-8").write(page)
    return path


# ====================================================================== CSV, animation, comparison
def export_csv(st, path):
    o = st["opts"]; ds = st["ds"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([f"# stacked spectra, {ds['label']} ({ds['dates']}), pipeline {ds['version']}, stacked_spectra {MODULE_VERSION}, "
                    f"stack by {o['stack_by']}, x = {o['xaxis']}, made {datetime.date.today():%d/%m/%y}. EXPERIMENTAL; contact@astronomy.me.uk"])
        w.writerow(["trace", "position", "position_label", "l_deg", "b_deg", st["xlabel"], "observed", "model", "residual", "rfi_fraction"])
        for k, t in enumerate(st["traces"]):
            for i, xv in enumerate(st["x"]):
                ob = t["obs"][i]
                if not np.isfinite(ob):
                    continue
                md = t["mod"][i] if t["mod"] is not None else np.nan
                rf = t["rfi_x"][i] if t.get("rfi_x") is not None else np.nan
                w.writerow([k, f"{t['pos']:.4g}", t["label"], f"{t['l']:.2f}", f"{t['b']:.2f}", f"{xv:.4f}", f"{ob:.4f}",
                            "" if not np.isfinite(md) else f"{md:.4f}", "" if not np.isfinite(md) else f"{ob - md:.4f}",
                            "" if not np.isfinite(rf) else f"{rf:.3f}"])
    return path


def animate_gif(st, path, fps=6, dpi=70, theme="light"):
    """A highlight moves slowly through the stack (front to back) so the arms can be watched moving."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    fig, ax, art = plot_2d(st, theme=theme, highlight=0)
    T = st["traces"]; off, dx, _ = _layout(st, st["opts"]["offset"], st["opts"]["tilt"])
    lab = ax.text(0.01, 0.97, "", transform=ax.transAxes, fontsize=11, color="#e65100", weight="bold", va="top", zorder=3000)

    def upd(k):
        art.set_data(st["x"] + k * dx, k * off + T[k]["obs"] * st["opts"]["scale"]); lab.set_text(T[k]["label"])
        return art, lab
    an = FuncAnimation(fig, upd, frames=len(T), blit=False)
    an.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return path


def plot_compare(stA, stB, path, mode="overlay", theme="light"):
    """Two data sets with the same axes: 'overlay' (one stack, two colours) or 'side' (two stacks)."""
    th = THEMES[theme]
    if mode == "side":
        n = max(len(stA["traces"]), len(stB["traces"]))
        fig, axs = plt.subplots(1, 2, figsize=(18, min(4.5 + 0.17 * n, 17)), sharex=True, facecolor=th["bg"])
        offA = _layout(stA, None, 0)[0]
        for ax, st in zip(axs, (stA, stB)):
            plot_2d(st, ax=ax, theme=theme, offset=offA, title=f"{st['ds']['label']} ({st['ds']['dates']})", legend=(ax is axs[1]))
        fig.suptitle(f"Stacked HI spectra: {stA['ds']['label']} vs {stB['ds']['label']}, stacked by {STACK_BY[stA['opts']['stack_by']]} "
                     f"(same bins, same offsets) – stacked_spectra {MODULE_VERSION}, {datetime.date.today():%d/%m/%y}", color=th["fg"], x=0.01, ha="left")
    else:
        TA = {round(t["pos"], 3): t for t in stA["traces"]}; TB = {round(t["pos"], 3): t for t in stB["traces"]}
        keys = sorted(set(TA) | set(TB)); n = len(keys); x = stA["x"]
        off = _layout(stA, None, 0)[0]
        fig = plt.figure(figsize=(13, min(4.5 + 0.17 * n, 17)), facecolor=th["bg"]); ax = fig.add_subplot(111, facecolor=th["bg"])
        cA, cB = th["obs"], "#e67e22"
        le = max(1, int(np.ceil(n / 16)))
        for k in range(n - 1, -1, -1):
            y0 = k * off; z = 10 + 4 * (n - k)
            a, b_ = TA.get(keys[k]), TB.get(keys[k])
            top = np.fmax(a["obs"] if a else np.full(len(x), np.nan), b_["obs"] if b_ else np.full(len(x), np.nan))
            ok = np.isfinite(top)
            ax.fill_between(x, y0, np.where(ok, y0 + top, y0), where=ok, facecolor=th["bg"], zorder=z)
            if a:
                ax.plot(x, y0 + a["obs"], color=cA, lw=0.9, zorder=z + 0.5)
            if b_:
                ax.plot(x, y0 + b_["obs"], color=cB, lw=0.9, zorder=z + 0.6)
            if k % le == 0:
                ax.text(np.nanmin(x[ok]) - 0.01 * np.ptp(x) if ok.any() else x[0], y0, (a or b_)["label"], ha="right", va="bottom", fontsize=7.5,
                        color=th["fg"], zorder=z + 0.7, clip_on=False)
        if stA["opts"]["xaxis"] == "velocity":
            ax.set_xlim(-190, 190)
        ax.set_yticks([]); [ax.spines[s].set_visible(False) for s in ("left", "right", "top")]; ax.grid(False)
        ax.set_xlabel(stA["xlabel"])
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([], [], color=cA, label=f"{stA['ds']['label']} ({stA['ds']['dates']})"),
                           Line2D([], [], color=cB, label=f"{stB['ds']['label']} ({stB['ds']['dates']})")], loc="upper right", fontsize=9)
        ax.set_title(f"Stacked HI spectra: {stA['ds']['label']} (black) and {stB['ds']['label']} (orange), stacked by "
                     f"{STACK_BY[stA['opts']['stack_by']]}\nsame bins; each map in its own Tsys calibration – stacked_spectra {MODULE_VERSION}, "
                     f"{datetime.date.today():%d/%m/%y}", loc="left", fontsize=11)
        ax.set_ylim(-0.5 * off, (n - 1) * off + 1.3 * np.nanpercentile([np.nanmax(t["obs"]) for t in stA["traces"]], 75))
    fig.text(0.01, 0.003, DISCLAIMER_SHORT, fontsize=6.5, color=th["muted"])
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor()); plt.close(fig)
    return path


# ====================================================================== the standard set (gallery, reports)
STANDARD = [  # name, options, title, caption
    ("stacked_l", dict(stack_by="l"), "Stacked spectra by Galactic longitude",
     "The spectra near the plane (|b| ≤ 10°, weighted toward b = 0) averaged in 4° bins of longitude and stacked from l ≈ 30° (front) "
     "to beyond the anticentre (back), NMR-style: each trace hides the ones behind it. Solid: observed; dashed: the neural model. "
     "Dotted: v = 0 (local gas); cyan dashed: the terminal velocity from the model's rotation curve. Coloured ridge-lines join the "
     "peaks from trace to trace and are labelled with the arm the pipeline assigns (step11 emission ridges): the Outer arm drifts to "
     "more negative velocity with longitude in the first quadrant, the Perseus arm sits near −52 km/s at l ≈ 120°. Light red: "
     "channels the RFI network flagged in more than 15% of the spectra."),
    ("stacked_l_tilt", dict(stack_by="l", tilt=0.35), "Stacked spectra by longitude, tilted (pseudo-3D)",
     "The same stack with each trace shifted sideways as well as up (tilt 0.35), the pseudo-3D look of the NMR picture. "
     "The velocity axis applies to the front trace."),
    ("stacked_b", dict(stack_by="b"), "Stacked spectra by Galactic latitude (l = 100–140°)",
     "Spectra in 2° bins of latitude for longitudes 100–140°, from the south (front) to the north (back). The arm emission "
     "at negative velocity is confined to low |b|; the local gas near 0 km/s extends to high latitude."),
    ("stacked_drift", dict(stack_by="drift", bin_width=30.0, ridges=False), "Stacked spectra in drift-scan order",
     "Every declination track in turn (south to north), each in 30° steps of right ascension: the order in which the telescope "
     "saw the sky. The bright groups are the Galactic-plane crossings of each track."),
    ("stacked_Rt", dict(stack_by="Rt"), "Stacked spectra by tangent-point radius",
     "Inner-Galaxy spectra (first quadrant, |b| ≤ 10°) stacked by the tangent-point radius R_t = R0 |sin l| in 0.25 kpc bins; "
     "outer longitudes follow at the back in 10° steps, labelled 'outer'. The highest velocity of each inner trace is the "
     "terminal velocity, which traces the rotation curve inside the solar circle."),
    ("stacked_l_distance", dict(stack_by="l", xaxis="distance", ridges=False), "Stacked spectra against kinematic distance",
     "The longitude stack with velocity converted to distance along the line of sight with the model's rotation curve. "
     "Inside the solar circle each velocity has a near and a far distance, so those traces are mirrored about the tangent point "
     "(tick 'near only' in the options to show the near side alone). Kinematic distances assume circular rotation; streaming "
     "motions in the arms move them."),
]


def make_standard_set(root, out=None, compare_root=None, gif=True):
    """Write the standard stacked-spectra outputs for one pipeline folder into figures/stacked/.
    Returns a list of dict(png, name, title, caption) for the gallery, plus the HTML/CSV/GIF paths."""
    out = out or os.path.join(root, "figures", "stacked"); os.makedirs(out, exist_ok=True)
    ds = load_dataset(root)
    items, extra = [], dict(html=[], csv=[], gif=None, png3d=None, compare=[])
    for name, opts, title, cap in STANDARD:
        st = build_stack(ds, **opts)
        png = save_2d(st, os.path.join(out, name + ".png"))
        export_csv(st, os.path.join(out, name + ".csv")); extra["csv"].append(os.path.join(out, name + ".csv"))
        items.append(dict(png=png, name=name, title=title, caption=cap))
        print("  stacked:", name, len(st["traces"]), "traces,", sum(1 for r in st["ridges"] if r["arm"]), "arm ridges")
    links = [(f"stack by {s}", f"stacked_{s}_3d.html") for s in ("l", "b", "drift", "Rt")]
    for s, opts in (("l", {}), ("b", {}), ("drift", dict(bin_width=30.0)), ("Rt", {})):
        st = build_stack(ds, stack_by=s, **opts)
        extra["html"].append(plot_3d_html(st, os.path.join(out, f"stacked_{s}_3d.html"),
                                          extra_links=[lk for lk in links if lk[1] != f"stacked_{s}_3d.html"]))
    st = build_stack(ds, stack_by="l")
    extra["png3d"] = plot_3d_png(st, os.path.join(out, "stacked_l_3d.png"))
    items.append(dict(png=extra["png3d"], name="stacked_l_3d", title="Stacked spectra in 3D",
                      caption="The longitude stack as filled ribbons in 3D (a still of the interactive view; see stacked_l_3d.html, which can be rotated, "
                              "switched between lines, ribbons and a surface, coloured by position or power, and clicked to open one spectrum). "
                              "Dashed: the neural model; thick coloured lines: the arm ridges."))
    if gif:
        extra["gif"] = animate_gif(st, os.path.join(out, "stacked_l_animation.gif"))
    if compare_root and os.path.exists(os.path.join(compare_root, "cache", "pix.npz")):
        dB = load_dataset(compare_root)
        A, B = (dB, ds) if dB["label"].endswith("map 1") else (ds, dB)
        sA, sB = build_stack(A, stack_by="l", ridges=False), build_stack(B, stack_by="l", ridges=False)
        p1 = plot_compare(sA, sB, os.path.join(out, "stacked_compare_map1_map2.png"), "overlay")
        p2 = plot_compare(build_stack(A, stack_by="l"), build_stack(B, stack_by="l"), os.path.join(out, "stacked_compare_map1_map2_side.png"), "side")
        extra["compare"] = [p1, p2]
        items.append(dict(png=p1, name="stacked_compare_map1_map2", title="Stacked spectra: map 1 and map 2 compared",
                          caption=f"The longitude stacks of {A['label']} ({A['dates']}, black) and {B['label']} ({B['dates']}, orange) in the same "
                                  "4° bins, each in its own Tsys calibration. Where both maps cover a longitude the spectra should agree in shape; "
                                  "differences in height reflect the per-track calibration of each map."))
        items.append(dict(png=p2, name="stacked_compare_map1_map2_side", title="Stacked spectra: map 1 and map 2 side by side",
                          caption="The two maps' longitude stacks side by side with the same offsets, model overlay and arm ridges."))
    json.dump(dict(items=items, **{k: v for k, v in extra.items()}), open(os.path.join(out, "index.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return items, extra


def add_stack_link(html_path, href, text="Stacked spectra (2D and 3D)"):
    """Add a small link bar to an existing plotly HTML page (steps 12/13). Idempotent."""
    if not os.path.exists(html_path):
        return False
    s = open(html_path, encoding="utf-8").read()
    if 'id="stacked-link"' in s:
        return True
    bar = (f'<div id="stacked-link" style="position:fixed;right:10px;bottom:8px;z-index:9999;font:13px Segoe UI,Arial;'
           f'background:rgba(255,255,255,0.9);padding:4px 9px;border-radius:5px"><a href="{href}">{text}</a></div>')
    s = s.replace("</body>", bar + "</body>", 1) if "</body>" in s else s + bar
    open(html_path, "w", encoding="utf-8").write(s)
    return True


# ====================================================================== command line
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--root", default=here, help="pipeline folder whose cache/ to use (default: this folder)")
    ap.add_argument("--out", help="output folder (default: <root>/figures/stacked)")
    ap.add_argument("--standard", action="store_true", help="write the standard set (default when no view options are given)")
    ap.add_argument("--compare", help="another pipeline folder to compare with (map 1 vs map 2)")
    ap.add_argument("--stack-by", choices=list(STACK_BY)); ap.add_argument("--x", dest="xaxis", choices=list(X_AXES))
    ap.add_argument("--tilt", type=float); ap.add_argument("--offset", type=float); ap.add_argument("--scale", type=float)
    ap.add_argument("--bin", dest="bin_width", type=float); ap.add_argument("--every", type=int)
    ap.add_argument("--smooth", type=float, help="smoothing in velocity, km/s (Gaussian sigma)")
    ap.add_argument("--normalise", action="store_true"); ap.add_argument("--label-every", type=int)
    ap.add_argument("--show-resid", action="store_true"); ap.add_argument("--no-model", action="store_true")
    ap.add_argument("--no-ridges", action="store_true"); ap.add_argument("--no-rfi", action="store_true")
    ap.add_argument("--near-only", action="store_true"); ap.add_argument("--flat-curve", action="store_true")
    ap.add_argument("--track", type=float, help="drift order: only the track at this declination")
    ap.add_argument("--l-centre", type=float); ap.add_argument("--l-half", type=float)
    ap.add_argument("--theme", choices=list(THEMES), default="light"); ap.add_argument("--gif", action="store_true")
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.root, "figures", "stacked"); os.makedirs(out, exist_ok=True)
    if a.standard or not (a.stack_by or a.xaxis):
        items, extra = make_standard_set(a.root, out, compare_root=a.compare)
        print(f"{len(items)} figures, {len(extra['html'])} 3D pages written to {out}")
        return
    ds = load_dataset(a.root)
    kw = dict(stack_by=a.stack_by or "l", xaxis=a.xaxis or "velocity", tilt=a.tilt, offset=a.offset, scale=a.scale,
              bin_width=a.bin_width, every=a.every, smooth=a.smooth, normalise=a.normalise, label_every=a.label_every,
              show_resid=a.show_resid, show_model=not a.no_model, ridges=not a.no_ridges, rfi=not a.no_rfi,
              near_only=a.near_only, curve="flat" if a.flat_curve else "model", track=a.track,
              l_centre=a.l_centre, l_half=a.l_half)
    st = build_stack(ds, **kw)
    stem = os.path.join(out, f"stacked_{kw['stack_by']}_{kw['xaxis']}")
    print("wrote", save_2d(st, stem + ".png", theme=a.theme), export_csv(st, stem + ".csv"), plot_3d_html(st, stem + "_3d.html"))
    if a.gif:
        print("wrote", animate_gif(st, stem + ".gif", theme=a.theme))
    if a.compare:
        sB = build_stack(load_dataset(a.compare), **kw)
        print("wrote", plot_compare(st, sB, stem + "_compare.png"), plot_compare(st, sB, stem + "_compare_side.png", "side"))


if __name__ == "__main__":
    main()
