# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.2_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""RFI characterisation and flagging for LRO-H1 ezCol data.

Idea: on a drift scan the sky changes slowly (beam FWHM 14.7 deg = ~1 hour of
drift), so a running median over ~7 minutes along time removes the astronomy and
leaves noise + interference.  Outliers in that residual waterfall are RFI.

Done separately for the Ant stream (1420.4 MHz) and Ref stream (1423.4 MHz),
because interference in the reference appears as a *negative* feature in Ant/Ref.

Flagging scheme (a simple SumThreshold-style detector):
  * single pixel   |z| > 6
  * 3-chan boxcar  summed z > 6   (narrowband carriers a few channels wide)
  * 5-sample run   summed z > 6   (weak but persistent carriers)
  * flags grown by +-1 channel
  * whole spectrum flagged if broadband excess (median |z| over band > 2)
Output: cache/rfi_mask.npz (per Ant sample: 256-chan mask for Ant/Ref ratio)
"""
import os, json
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
F0, C = 1420.405751768, 299792.458


def zscore_waterfall(P):
    """Residual z-scores after removing slowly varying sky+gain (running median in time and freq)."""
    sm = median_filter(P, size=(21, 1), mode="nearest")          # ~7 min in time
    r = P / sm - 1
    r -= median_filter(r, size=(1, 15), mode="nearest")          # remove residual smooth spectral shape
    mad = np.median(np.abs(r), axis=0) * 1.4826 + 1e-9
    return r / mad


def flag(z):
    """Strict thresholds (~1e-6 false-alarm per pixel for the observed, mildly heavy-tailed noise)."""
    m = np.abs(z) > 6
    m |= np.abs(uniform_filter1d(z, 3, axis=1)) * np.sqrt(3) > 6     # 3-channel carriers
    m |= np.abs(uniform_filter1d(z, 5, axis=0)) * np.sqrt(5) > 6     # persistent weak carriers
    # grow each flag by one channel either side (FFT leakage)
    m = m | np.roll(m, 1, axis=1) | np.roll(m, -1, axis=1)
    broad = np.median(np.abs(z), axis=1) > 2.0                      # broadband bursts
    return m, broad


def main():
    d = np.load(os.path.join(HERE, "cache", "raw.npz"))
    f = d["freqs"]; fn = d["fname"]; jd = d["jd"]
    ant, ref = d["ant"] ** 2, d["ref"] ** 2   # powers
    n = len(jd)
    mask = np.zeros((n, 256), bool); broad = np.zeros(n, bool)
    za_all = np.zeros((n, 256), np.float32); zr_all = np.zeros((n, 256), np.float32)
    for name in np.unique(fn):
        s = np.where(fn == name)[0]
        if len(s) < 30:
            continue
        za = zscore_waterfall(ant[s]); zr = zscore_waterfall(ref[s])
        ma, ba = flag(za); mr, br = flag(zr)
        mask[s] = ma | mr; broad[s] = ba | br
        za_all[s] = za; zr_all[s] = zr
    edge = np.zeros(256, bool); edge[:12] = edge[-12:] = True
    mask[:, edge] = False
    ut = ((jd + 0.5) % 1) * 24
    dow = np.floor(jd + 1.5).astype(int) % 7     # 0=Sunday
    # ---- statistics
    occ_chan_ant = (np.abs(za_all) > 6).mean(0)
    occ_chan_ref = (np.abs(zr_all) > 6).mean(0)
    frac_spec = mask.any(1)
    hours = np.arange(24)
    occ_hour = np.array([mask[(ut >= h) & (ut < h + 1)].mean() * 100 for h in hours])
    broad_hour = np.array([broad[(ut >= h) & (ut < h + 1)].mean() * 100 for h in hours])
    files = np.unique(fn)
    occ_file = np.array([mask[fn == x].mean() * 100 for x in files])
    # positive vs negative excursions in Ant (emission-like RFI vs dropouts)
    pos = (za_all > 6).sum(); neg = (za_all < -6).sum()
    # Persistent internal spurs: channels whose time-median deviates from smooth in BOTH streams
    def spur(P):
        mspec = np.median(P, 0); sm = median_filter(mspec, 9, mode="nearest")
        return (mspec / sm - 1) * 1e3
    spur_a, spur_r = spur(ant), spur(ref)
    # event durations: consecutive flagged spectra (any channel) per file
    durs = []
    for name in files:
        s = np.where(fn == name)[0]; ff = frac_spec[s].astype(int)
        e = np.diff(np.r_[0, ff, 0]); st = np.where(e == 1)[0]; en = np.where(e == -1)[0]
        durs += list(en - st)
    durs = np.array(durs)
    stats = dict(n_spectra=int(n), pixel_flag_percent=float(mask.mean() * 100),
                 spectra_with_any_flag_percent=float(frac_spec.mean() * 100),
                 broadband_flag_percent=float(broad.mean() * 100),
                 ant_positive_spikes=int(pos), ant_negative_spikes=int(neg),
                 worst_channels_ant=[(round(float(f[i]), 4), round(float(occ_chan_ant[i] * 100), 3))
                                     for i in np.argsort(-occ_chan_ant)[:8]],
                 worst_channels_ref=[(round(float(f[i] + 3.0), 4), round(float(occ_chan_ref[i] * 100), 3))
                                     for i in np.argsort(-occ_chan_ref)[:8]],
                 worst_files=[(files[i].split("SAWB_")[1][:9], round(float(occ_file[i]), 3))
                              for i in np.argsort(-occ_file)[:6]],
                 median_event_len_samples=float(np.median(durs)) if len(durs) else 0,
                 longest_event_samples=int(durs.max()) if len(durs) else 0,
                 dayhour_flag_percent=float(occ_hour[7:19].mean()), nighthour_flag_percent=float(np.r_[occ_hour[:7], occ_hour[19:]].mean()),
                 spur_ant_ppt_max=float(np.abs(spur_a[12:-12]).max()), spur_ref_ppt_max=float(np.abs(spur_r[12:-12]).max()))
    json.dump(stats, open(os.path.join(HERE, "cache", "rfi_stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))
    np.savez_compressed(os.path.join(HERE, "cache", "rfi_mask_classical.npz"), mask=mask, broad=broad)

    # ---- figure
    fig, ax = plt.subplots(3, 2, figsize=(15, 13))
    ax[0, 0].semilogy(f, occ_chan_ant * 100 + 1e-4, label="Ant stream (sky, 1419.2-1421.6 MHz)")
    ax[0, 0].semilogy(f, occ_chan_ref * 100 + 1e-4, label="Ref stream (shown at Ant freq; real = +3 MHz)")
    ax[0, 0].axvline(F0, color='g', ls=':', label="HI rest frequency")
    ax[0, 0].set_xlabel("Frequency [MHz]"); ax[0, 0].set_ylabel("% of samples > 6 sigma")
    ax[0, 0].set_title("Where in frequency is the interference?"); ax[0, 0].legend(fontsize=8)
    ax[0, 1].bar(hours + 0.5, occ_hour, width=0.9, label="pixels flagged")
    ax[0, 1].plot(hours + 0.5, broad_hour, 'r.-', label="whole spectra (broadband) flagged")
    ax[0, 1].set_xlabel("UT hour"); ax[0, 1].set_ylabel("%"); ax[0, 1].set_title("When does it happen? (time of day)")
    ax[0, 1].legend(fontsize=8)
    lab = [x.split("SAWB_")[1][:6] for x in files]
    ax[1, 0].bar(range(len(files)), occ_file); ax[1, 0].set_xticks(range(len(files))); ax[1, 0].set_xticklabels(lab, rotation=90, fontsize=7)
    ax[1, 0].set_ylabel("% pixels flagged"); ax[1, 0].set_title("Interference per observing day")
    ax[1, 1].plot(f, spur_a, label="Ant time-median"); ax[1, 1].plot(f, spur_r, label="Ref time-median")
    ax[1, 1].set_xlabel("Frequency [MHz] (Ant scale)"); ax[1, 1].set_ylabel("deviation from smooth [ppt]")
    ax[1, 1].set_title("Persistent spurs / ripples (internal to receiver)"); ax[1, 1].legend(fontsize=8)
    # example waterfall: worst file
    wf = files[np.argmax(occ_file)]; s = np.where(fn == wf)[0]
    ax[2, 0].imshow(np.clip(za_all[s], -8, 8).T, aspect="auto", origin="lower", cmap="RdBu_r",
                    extent=[0, len(s), f[0], f[-1]], vmin=-8, vmax=8)
    ax[2, 0].set_title(f"Residual z waterfall, Ant stream, worst day {wf.split('SAWB_')[1][:9]}")
    ax[2, 0].set_xlabel("sample #"); ax[2, 0].set_ylabel("MHz")
    ax[2, 1].hist(durs, bins=np.arange(1, 40), log=True)
    ax[2, 1].set_xlabel("event length [consecutive Ant samples, ~38 s each]"); ax[2, 1].set_ylabel("count")
    ax[2, 1].set_title("How long do RFI events last?")
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "figures", "rfi_report.png"), dpi=95)


if __name__ == "__main__":
    main()
