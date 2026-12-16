# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.2_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 2: bandpass-calibrate spectra -> T_line/Tsys on an LSR velocity grid.

R = (Ant/Ref)^2 = g(f) * (1 + T_line/Tsys).  g(f) (the frequency-switch gain
ratio) is estimated per file from the median of high-|b| spectra, with the
region where local HI lives bridged by a smooth polynomial.  Each spectrum is
then divided by a*g(f)*(1+c1 x+c2 x^2) fitted on channels that a generous
kinematic model says are line-free.  Output regridded to common LSR grid.
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
F0, C = 1420.405751768, 299792.458
EDGE = 12                       # roll-off bins dropped at each band edge
VGRID = np.arange(-200.0, 200.01, 2.0)  # km/s LSR output grid


def line_window(l, b):
    """Generous LSR velocity range that may contain Galactic HI (flat RC 220, R0 8.2)."""
    R0, V0 = 8.2, 220.0
    lr, br = np.radians(l), np.radians(b)
    zmax = 4.0 if abs(b) < 10 else 2.5
    dmax = min(30.0, zmax / max(np.sin(abs(br)), 1e-3))
    d = np.linspace(0, dmax, 400)
    dp = d * np.cos(br)
    R = np.sqrt(R0**2 + dp**2 - 2 * R0 * dp * np.cos(lr))
    v = (V0 * R0 / np.maximum(R, 0.5) - V0) * np.sin(lr) * np.cos(br)
    lo, hi = min(v.min(), 0) - 45, max(v.max(), 0) + 45
    # NOTE: an earlier version extended lo to -200 km/s off-plane at 40<l<200 to protect HVCs; that left
    # no negative-side baseline and produced 1-3 K ramps.  Baselines are now always fitted on both sides;
    # high-velocity clouds are searched for afterwards as discrete bumps (step4b_hvc.py).
    return lo, hi


def main():
    d = np.load(os.path.join(HERE, "cache", "raw.npz"))
    f = d["freqs"]
    vtopo = (F0 - f) / F0 * C
    R = (d["ant"] / d["ref"]) ** 2
    l, b, vc, fn = d["l"], d["b"], d["vlsrcorr"], d["fname"]
    n = len(R)
    x = np.linspace(-1, 1, 256)
    out = np.full((n, len(VGRID)), np.nan, np.float32)
    rms = np.full(n, np.nan)
    tpow = (d["ant"] ** 2).mean(1) / (d["ref"] ** 2).mean(1)
    # RFI mask from rfi_nn_mask.py (neural-network flagger hi_rfi_clean, Ant and Ref streams)
    rfi = np.load(os.path.join(HERE, "cache", "rfi_mask.npz"))
    rfimask, rfibroad = rfi["mask"], rfi["broad"]
    for name in np.unique(fn):
        s = fn == name
        # bandpass template: high |b| samples (fall back to lowest-HI quarter)
        hb = s & (abs(b) > 30)
        if hb.sum() < 50:
            core = (abs(vtopo) < 60)
            score = R[:, core].mean(1) / R[:, ~core].mean(1)
            hb = s & (score <= np.percentile(score[s], 25))
        tmpl = np.median(R[hb] / R[hb][:, EDGE:-EDGE].mean(1, keepdims=True), 0)
        m = np.ones(256, bool); m[:EDGE] = m[-EDGE:] = False
        m &= ~((vtopo > -130) & (vtopo < 90))   # local + IV gas, all seasons
        coef = np.polynomial.chebyshev.chebfit(x[m], tmpl[m], 7)
        smooth = np.polynomial.chebyshev.chebval(x, coef)
        fill = (vtopo > -130) & (vtopo < 90)
        tmpl[fill] = smooth[fill]
        idx = np.where(s)[0]
        for i in idx:
            vl = vtopo + vc[i]
            lo, hi = line_window(l[i], b[i])
            free = np.zeros(256, bool); free[EDGE:-EDGE] = True
            free &= (vl < lo) | (vl > hi)
            free &= ~rfimask[i]
            if rfibroad[i]:
                continue
            if free.sum() < 20:
                continue
            y = R[i] / tmpl
            both = ((free & (vl < lo)).sum() >= 8) and ((free & (vl > hi)).sum() >= 8)
            A = np.vstack([np.ones(256), x, x**2]).T if both else np.vstack([np.ones(256), x]).T
            # robust fit (two passes, clip 3 sigma)
            w = free.copy()
            for _ in range(2):
                c, *_ = np.linalg.lstsq(A[w], y[w], rcond=None)
                res = y - A @ c
                sd = np.std(res[w])
                w = free & (abs(res) < 3 * sd)
            tl = y / (A @ c) - 1.0
            tl[rfimask[i]] = np.nan
            rms[i] = np.std(tl[w])
            sl = slice(EDGE, 256 - EDGE)
            order = np.argsort(vl[sl])
            xs_, ys_ = vl[sl][order], tl[sl][order]
            ok = np.isfinite(ys_)
            g = np.interp(VGRID, xs_[ok], ys_[ok], left=np.nan, right=np.nan)
            # re-blank grid points that fall on a flagged channel (no interpolation across RFI)
            bad = np.interp(VGRID, xs_, (~ok).astype(float)) > 0.25
            g[bad] = np.nan
            out[i] = g
        print(name, "template n=", hb.sum(), "median rms", np.nanmedian(rms[s]))
    np.savez_compressed(os.path.join(HERE, "cache", "cal.npz"), v=VGRID, T=out, rms=rms, tpow=tpow,
                        l=l, b=b, ra=d["ra"], dec=d["dec"], jd=d["jd"], fname=fn, lst=d["lst"], el=d["el"], az=d["az"])


if __name__ == "__main__":
    main()
