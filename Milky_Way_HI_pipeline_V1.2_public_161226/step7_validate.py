# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.2_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 7: how well does the neural Galaxy reproduce the LRO-H1 spectra?"""
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
p = np.load(os.path.join(HERE, "cache", "pix.npz"))
r = np.load(os.path.join(HERE, "cache", "galaxy_nn_seed0.npz"))
idx, pred = r["idx"], r["pred"]
v = p["v"]; T = p["T"][idx]; l = p["l"][idx]; b = p["b"][idx]
Tsys = json.load(open(os.path.join(HERE, "cache", "laws.json")))["Tsys_from_model_K"][0]
m = np.isfinite(T)
res = np.where(m, T - pred, np.nan)
# fraction of variance explained
ss_res = np.nansum(res ** 2); ss_tot = np.nansum((np.where(m, T, np.nan) - np.nanmean(T)) ** 2)
r2 = 1 - ss_res / ss_tot
noise = p["noise"][idx]
chi = np.nanmean(res ** 2, 1) / noise ** 2
stats = dict(R2=float(r2), median_rms_residual_K=float(np.nanmedian(np.sqrt(np.nanmean(res ** 2, 1))) * Tsys),
             median_noise_K=float(np.median(noise) * Tsys), median_reduced_chi2=float(np.median(chi)))
json.dump(stats, open(os.path.join(HERE, "cache", "validation.json"), "w"), indent=1)
print(stats)

fig = plt.figure(figsize=(18, 13))
targets = [(40, 0), (60, 0), (80, 2), (120, 3), (150, -3), (180, 0), (200, -10), (100, 30), (60, -30)]
for k, (lt, bt) in enumerate(targets):
    ax = fig.add_subplot(4, 3, k + 1)
    d = np.hypot(((l - lt + 180) % 360 - 180) * np.cos(np.radians(bt)), b - bt)
    i = int(np.argmin(d))
    ax.plot(v, T[i] * Tsys, "k", lw=1, label="LRO-H1 data")
    ax.plot(v, pred[i] * Tsys, "r", lw=1.5, label="neural Galaxy model")
    ax.set_xlim(-180, 180); ax.set_title(f"l={l[i]:.0f}°, b={b[i]:+.0f}°", fontsize=10)
    if k % 3 == 0: ax.set_ylabel("T_B [K]")
    if k == 0: ax.legend(fontsize=8)
ax = fig.add_subplot(4, 3, (10, 11))
lb = np.arange(0, 361, 3.0); img = np.full((len(lb) - 1, len(v)), np.nan)
low = np.abs(b) < 10
for i in range(len(lb) - 1):
    mm = low & (l >= lb[i]) & (l < lb[i + 1])
    if mm.sum(): img[i] = np.nanmean(res[mm], 0)
im = ax.imshow((img * Tsys).T, origin="lower", aspect="auto", extent=[0, 360, v[0], v[-1]], cmap="RdBu_r", vmin=-8, vmax=8)
ax.set_xlim(220, 25); ax.set_ylim(-180, 180); ax.set_xlabel("l [deg]"); ax.set_ylabel("V_LSR")
ax.set_title("Residual (data - model) l-v diagram, |b|<10°  [K]"); plt.colorbar(im, ax=ax)
ax = fig.add_subplot(4, 3, 12)
import glob
for f in sorted(glob.glob(os.path.join(HERE, "cache", "galaxy_nn_seed*.npz"))):
    L = np.load(f)["loss"]; ax.semilogy(np.convolve(L, np.ones(50) / 50, "valid"), lw=1, label=os.path.basename(f)[10:-4])
ax.axvline(0.35 * len(L), color="k", ls=":", lw=.6); ax.axvline(0.5 * len(L), color="k", ls=":", lw=.6)
ax.set_xlabel("training step"); ax.set_ylabel("Huber loss"); ax.set_title("Training (warp on at 35%, arms at 50%)"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "model_vs_data.png"), dpi=90)
