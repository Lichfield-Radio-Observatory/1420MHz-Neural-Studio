# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.2_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 3: stack repeated drift scans of each declination track in RA bins.

Output: cache/pix.npz with one row per (track, RA bin): l, b, ra, dec, spectrum
(T/Tsys on LSR grid), noise estimate, number of samples.  Plus l-v diagnostics.
"""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord
import astropy.units as u

HERE = os.path.dirname(os.path.abspath(__file__))
RABIN = 1.0  # deg


def main():
    d = np.load(os.path.join(HERE, "cache", "cal.npz"))
    v, T, rms = d["v"], d["T"], d["rms"]
    ra, dec, el, az = d["ra"], d["dec"], d["el"], d["az"]
    # whole-spectrum rejection: excess baseline noise (RFI pixels already blanked in step 2 by
    # the time-frequency flagger in rfi_analysis.py); allow a few blanked channels per spectrum
    med = np.nanmedian(rms)
    good = np.isfinite(rms) & (rms < 1.5 * med) & (np.isfinite(T[:, 10:-10]).mean(1) > 0.9)
    print("kept", good.sum(), "of", len(good))
    import json
    json.dump(dict(kept=int(good.sum()), total=int(len(good))), open(os.path.join(HERE, "cache", "grid_stats.json"), "w"))
    tracks = sorted(set(zip(az[good], el[good])))
    rows = []
    for (a, e) in tracks:
        s = good & (az == a) & (el == e)
        dmean = dec[s].mean()
        edges = np.arange(0, 360 + RABIN, RABIN)
        k = np.digitize(ra[s], edges) - 1
        Ts = T[s]
        for j in range(len(edges) - 1):
            m = k == j
            if m.sum() < 3:
                continue
            blk = Ts[m]
            # sigma-clipped mean over days (robust against RFI / Sun)
            med = np.nanmedian(blk, 0)
            mad = np.nanmedian(np.abs(blk - med), 0) * 1.4826 + 1e-6
            w = np.abs(blk - med) < 4 * mad
            spec = np.nansum(np.where(w, blk, 0), 0) / np.maximum(w.sum(0), 1)
            spec[w.sum(0) == 0] = np.nan          # channel blanked in every spectrum: no data, not zero
            rac = edges[j] + RABIN / 2
            rows.append((a, e, rac, dmean, m.sum(), spec))
        print(f"track az={a} el={e} dec={dmean:.2f}: {s.sum()} spectra")
    a_, e_, ra_, de_, n_, S = map(np.array, zip(*rows))
    # channels with no data at all (blanked in every spectrum of the pixel) are bridged by linear
    # interpolation across velocity so plots and sums stay finite; 'valid' records them and the
    # Galaxy fit (step 5) ignores them
    valid = np.isfinite(S)
    for i in np.where(~valid.all(1))[0]:
        ok = valid[i]
        S[i, ~ok] = np.interp(v[~ok], v[ok], S[i, ok]) if ok.sum() > 1 else 0.0
    gal = SkyCoord(ra=ra_ * u.deg, dec=de_ * u.deg).galactic
    l_, b_ = gal.l.deg, gal.b.deg
    free = (np.abs(v) > 170)
    noise = np.nanstd(S[:, free], 1)
    np.savez_compressed(os.path.join(HERE, "cache", "pix.npz"), v=v, T=S.astype(np.float32), l=l_, b=b_,
                        ra=ra_, dec=de_, az=a_, el=e_, n=n_, noise=noise, valid=valid)
    print("pixels", len(l_), "median noise", np.median(noise))
    # diagnostic l-v / ra-v per track
    tr = sorted(set(zip(a_, e_)))
    fig, axs = plt.subplots(len(tr), 1, figsize=(12, 3.0 * len(tr)))
    for ax, (a, e) in zip(axs, tr):
        m = (a_ == a) & (e_ == e)
        o = np.argsort(ra_[m])
        ax.imshow(S[m][o].T, aspect="auto", origin="lower", vmin=-0.02, vmax=0.4,
                  extent=[0, 360, v[0], v[-1]], cmap="inferno")
        ax.set_title(f"az {a:g} el {e:g} dec {de_[m].mean():.1f}  (x = RA deg)")
        ax2 = ax.twiny(); ax2.set_xlim(0, 360)
        ticks = np.arange(0, 360, 30); ax2.set_xticks(ticks)
        gl = SkyCoord(ra=ticks * u.deg, dec=np.full(len(ticks), de_[m].mean()) * u.deg).galactic
        ax2.set_xticklabels([f"{x:.0f},{y:.0f}" for x, y in zip(gl.l.deg, gl.b.deg)], fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "diag", "tracks_rav.png"), dpi=60)


if __name__ == "__main__":
    main()
