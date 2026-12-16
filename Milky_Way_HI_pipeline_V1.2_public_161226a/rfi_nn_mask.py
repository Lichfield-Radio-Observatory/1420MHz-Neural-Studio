# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.2_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""RFI mask for the Galaxy pipeline from the neural-network cleaner (hi_rfi_clean/).

Runs hi_rfi_clean.clean_waterfall on the Ant and Ref streams of every file in cache/raw.npz and
writes cache/rfi_mask.npz (mask = pixel flags from either stream, broad = whole spectrum bad),
the file step2_calibrate.py reads. The calibration blanks flagged pixels rather than using the
repaired values, so no interpolated data enters the Galaxy fit.
Also writes cache/rfi_nn_stats.json (comparison with the classical mask, rfi_mask_classical.npz).
"""
import json, os, sys, time, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "hi_rfi_clean")); sys.path.insert(0, HERE)
import hi_rfi_clean as H  # noqa: E402

warnings.simplefilter("ignore", RuntimeWarning)


def ref_flags(name, ja, ref_interp):
    """Flags for the Ref stream at the Ant times. raw.npz stores Ref interpolated to the Ant times,
    which blends neighbouring samples and changes the noise the network expects, so the network is
    run on the file's own Ref rows and each Ant time takes the flags of the two Ref samples that were
    interpolated to make it. Falls back to the interpolated Ref if the file is not found."""
    from astropy.time import Time
    import step1_parse as S1
    path = os.path.join(S1.DATA, name)
    if not os.path.exists(path):
        _, m, _, b = H.clean_waterfall(ref_interp, sky_stream=False)
        return m, b
    _, t, sp, r = S1.parse(path)
    jr = Time(list(t[r]), format="isot", scale="utc").jd
    P = sp[r].astype(float) ** 2
    o = np.argsort(jr, kind="stable"); jr, P = jr[o], P[o]
    _, m, _, b = H.clean_waterfall(P, sky_stream=False)
    i = np.searchsorted(jr, ja).clip(1, len(jr) - 1)
    return m[i - 1] | m[i], b[i - 1] | b[i]


def protect_hi(ma, ba, P, freqs, l, b, vc):
    """Antenna stream only: inside the velocity range where Galactic HI can be (step 2's generous
    kinematic window) keep only strong flags (|z| > 7, plus their +-1 channel guard) and whole bad
    spectra. Bright HI changes as the sky drifts through the beam and the network can mistake it for
    intermittent interference; weaker RFI there is still rejected by the 4-MAD clipping across days
    when the spectra are stacked (step 3)."""
    from scipy.ndimage import binary_dilation
    import step2_calibrate as S2
    vtopo = (S2.F0 - freqs) / S2.F0 * S2.C
    g = H.gain_track(P)
    z, _ = H.zscore(P / g[:, None])
    inwin = np.zeros_like(ma)
    for i in range(len(P)):
        lo, hi = S2.line_window(l[i], b[i])
        vl = vtopo + vc[i]
        inwin[i] = (vl >= lo) & (vl <= hi)
    strong = binary_dilation(ma & (np.abs(z) > H.SPIKE_SIGMA), structure=[[0, 0, 0], [1, 1, 1], [0, 0, 0]]) & ma
    keep = ~inwin | strong | ba[:, None]
    return ma & keep


def main():
    d = np.load(os.path.join(HERE, "cache", "raw.npz"))
    fn, jd = d["fname"], d["jd"]
    ant, ref = d["ant"].astype(float) ** 2, d["ref"].astype(float) ** 2
    n = len(fn)
    mask = np.zeros((n, 256), bool); broad = np.zeros(n, bool)
    per_file = {}; n_protected = 0
    H.load_weights()
    t0 = time.time()
    for k, name in enumerate(np.unique(fn)):
        s = np.where(fn == name)[0]
        s = s[np.argsort(jd[s], kind="stable")]
        if len(s) < 30:
            continue
        _, ma, _, ba = H.clean_waterfall(ant[s], sky_stream=True)
        nprot = ma.sum()
        ma = protect_hi(ma, ba, ant[s], d["freqs"], d["l"][s], d["b"][s], d["vlsrcorr"][s])
        nprot -= ma.sum(); n_protected += int(nprot)
        mr, br = ref_flags(name, jd[s], ref[s])
        mask[s] = ma | mr; broad[s] = ba | br
        per_file[name.split("SAWB_")[1][:9]] = round(float(mask[s].mean() * 100), 4)
        print(f"[{k + 1}] {name[:60]}  ant {ma.mean() * 100:.3f}%  ref {mr.mean() * 100:.3f}%  bad {(ba | br).sum()}", flush=True)
    edge = np.zeros(256, bool); edge[:12] = edge[-12:] = True      # band roll-off, dropped in step 2 anyway
    mask[:, edge] = False
    np.savez_compressed(os.path.join(HERE, "cache", "rfi_mask.npz"), mask=mask, broad=broad)
    print("antenna flags removed inside the HI velocity window:", n_protected)
    st = dict(hi_window_flags_released=n_protected, method="neural network (hi_rfi_clean %s, threshold %.3f)" % (H.__version__ if hasattr(H, "__version__") else "1.0", H.DEFAULT_THRESHOLD),
              pixel_flag_percent=float(mask.mean() * 100), broadband_spectra=int(broad.sum()),
              broadband_flag_percent=float(broad.mean() * 100),
              spectra_with_any_flag_percent=float(mask.any(1).mean() * 100),
              worst_files=sorted(per_file.items(), key=lambda x: -x[1])[:6])
    cp = os.path.join(HERE, "cache", "rfi_mask_classical.npz")
    if os.path.exists(cp):
        c = np.load(cp); cm = c["mask"]
        st.update(classical_pixel_flag_percent=float(cm.mean() * 100),
                  classical_broadband_spectra=int(c["broad"].sum()),
                  overlap_percent_of_classical=float((cm & mask).sum() / max(cm.sum(), 1) * 100))
    json.dump(st, open(os.path.join(HERE, "cache", "rfi_nn_stats.json"), "w"), indent=1)
    print(json.dumps(st, indent=1), f"\n{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
