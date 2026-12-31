# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.6_301226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 9: the plot suite.  Produces figures/gallery/NN_*.png plus figures/gallery/index.json (title + caption per
figure): the recordings, how well the best Galaxy model matches them, and what the fits do not agree on.
The last figures are the stacked spectra (stacked_spectra.py), whose extra outputs (SVG, CSV, 3D HTML, GIF) go to
figures/stacked/.

New in V1.4: the figures of the outer rotation curve, masses, dark matter, thickness, warp, gas density and mid-plane
density are withdrawn, because the recordings do not measure them (see not_measured.py).

Run after step6_results.py.  Safe to re-run; ~2-4 minutes.
"""
import os, glob, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm

from galaxy_model import best_run, best_prediction, load_model, predict, gauge_fix, R0, V0_ADOPTED, HERE
from not_measured import RULE

C = os.path.join(HERE, "cache")
GAL = os.path.join(HERE, "figures", "gallery"); os.makedirs(GAL, exist_ok=True)
for f in glob.glob(os.path.join(GAL, "[0-9][0-9]_*.png")):      # this script's own pictures of the last run: the numbers may change
    os.remove(f)
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": .25, "figure.dpi": 100})
INDEX = []


def save(fig, name, title, caption):
    fn = f"{len(INDEX) + 1:02d}_{name}.png"
    fig.savefig(os.path.join(GAL, fn), dpi=100, bbox_inches="tight"); plt.close(fig)
    INDEX.append(dict(file=fn, title=title, caption=caption)); print("  saved", fn)


# ================================================================== load everything
p = np.load(os.path.join(C, "pix.npz"))
v = p["v"]; Tobs = p["T"]; l = p["l"]; b = p["b"]; noise = p["noise"]; ra = p["ra"]; dec = p["dec"]
az, el, npx = p["az"], p["el"], p["n"]
results = json.load(open(os.path.join(C, "results.json"), encoding="utf-8"))
classic = json.load(open(os.path.join(C, "classic.json")))
best, best_pt = best_run()                       # the sound fit with the lowest misfit: "the model" in all figures
R, V = best["R"], gauge_fix(best["V"], best["R"])
Tsys = results["Tsys_from_model_K"][0]
model = load_model(best_pt)
dv = v[1] - v[0]


# ---- model predictions for every pixel (cached)
Tmod, _ = best_prediction(p)
Tz = np.nan_to_num(Tobs)
lineb = np.abs(v) < 150
W_obs = Tz[:, lineb].sum(1) * dv * Tsys
W_mod = Tmod[:, lineb].sum(1) * dv * Tsys
res = np.where(np.isfinite(Tobs), Tobs - Tmod, np.nan)


def aitoff_xy(lon, lat):
    lw = ((lon + 180) % 360) - 180
    return -np.radians(lw), np.radians(lat)


def lv_image(T, sel, lstep=2.0, bsig=4.0):
    lb = np.arange(0, 361, lstep); img = np.full((len(lb) - 1, len(v)), np.nan)
    for i in range(len(lb) - 1):
        m = sel & (l >= lb[i]) & (l < lb[i + 1])
        if m.sum():
            w = np.exp(-0.5 * (b[m] / bsig) ** 2)[:, None]
            img[i] = np.nansum(np.nan_to_num(T[m]) * w, 0) / w.sum()
    return img


def term_vel(spec, thresh):
    s = np.convolve(np.nan_to_num(spec), np.ones(3) / 3, "same")
    above = np.where((s > thresh) & (v > -20) & (v < 160))[0]
    if len(above) == 0 or above.max() + 1 >= len(v):
        return np.nan
    j = above.max()
    return v[j] + (s[j] - thresh) / (s[j] - s[j + 1]) * dv


print("plotting ...")
# ================================================================== A. DATA & INSTRUMENT
fig = plt.figure(figsize=(14, 7)); ax = fig.add_subplot(111, projection="aitoff")
x, y = aitoff_xy(l, b)
sc = ax.scatter(x, y, c=W_obs, s=6, cmap="inferno", norm=LogNorm(vmin=max(np.percentile(W_obs[W_obs > 0], 2), 1), vmax=W_obs.max()))
ax.set_xticklabels([f"{t}°" for t in [150, 120, 90, 60, 30, 0, 330, 300, 270, 240, 210]])
plt.colorbar(sc, ax=ax, shrink=.6, label="∫T_B dv [K km/s]")
NTR = len(set(zip(az, el)))
ax.set_title(f"Sky coverage of the {NTR} LRO-H1 drift tracks, coloured by integrated HI")
save(fig, "sky_coverage", "Sky coverage and integrated HI",
     f"Every stacked 1° pixel of the {NTR} declination tracks in Galactic coordinates (Aitoff, l increasing to the left), coloured by integrated HI emission. The tracks cross the Galactic plane twice each, from l≈32° (inner Galaxy) to l≈215° (beyond the anticentre).")

tracks = sorted(set(zip(az, el)), key=lambda t: (t[0], t[1]))
fig, axs = plt.subplots(len(tracks), 1, figsize=(13, 1.9 * len(tracks)), sharex=True)
for axx, (a_, e_) in zip(axs, tracks):
    m = (az == a_) & (el == e_); o = np.argsort(ra[m])
    axx.plot(ra[m][o], W_obs[m][o], "k.", ms=2, label="data")
    axx.plot(ra[m][o], W_mod[m][o], "r-", lw=1, label="neural model")
    axx.set_ylabel(f"Dec {dec[m].mean():+.0f}°", fontsize=9)
    for rr_, bb_ in zip(ra[m][o][::1], b[m][o][::1]):
        pass
    cross = np.where(np.diff(np.sign(b[m][o])) != 0)[0]
    for c_ in cross: axx.axvline(ra[m][o][c_], color="c", lw=.8)
axs[0].legend(fontsize=8, ncol=2, loc="upper right"); axs[-1].set_xlabel("Right ascension [deg]  (cyan = Galactic-plane crossing)")
fig.suptitle("Drift curves: integrated HI [K km/s] along every track, data vs neural model", y=1.0)
save(fig, "drift_curves", "Drift curves for every track",
     "Integrated HI along each drift track versus right ascension (black: stacked data; red: neural Galaxy model seen through the 14.7° beam). Each hump is a Galactic-plane crossing (cyan lines).")


def waterfalls(trs, name, part):
    fig, axs = plt.subplots(len(trs), 2, figsize=(15, 2.3 * len(trs)), sharex=True, sharey=True)
    for k, (a_, e_) in enumerate(trs):
        m = (az == a_) & (el == e_)
        grid = np.full((360, len(v)), np.nan); gm = np.full((360, len(v)), np.nan)
        ii = np.clip(ra[m].astype(int), 0, 359)
        grid[ii] = Tobs[m] * Tsys; gm[ii] = Tmod[m] * Tsys
        for j, (G_, t_) in enumerate([(grid, "data"), (gm, "model")]):
            im = axs[k, j].imshow(G_.T, origin="lower", aspect="auto", extent=[0, 360, v[0], v[-1]], cmap="inferno", vmin=0, vmax=40)
            axs[k, j].set_ylim(-150, 150)
            axs[k, j].set_title(f"Dec {dec[m].mean():+.1f}°  {t_}", fontsize=9, loc="left")
            axs[k, j].set_facecolor("0.85")
    for a_ in axs[-1]: a_.set_xlabel("RA [deg]")
    for a_ in axs[:, 0]: a_.set_ylabel("V_LSR")
    fig.colorbar(im, ax=axs, shrink=.5, label="T_B [K]")
    fig.suptitle(f"Position–velocity waterfalls along each track ({part}); grey/white gaps = RA not observed", y=0.995)
    save(fig, name, f"Position–velocity waterfalls ({part})",
         "Spectra along each drift track (horizontal: right ascension, vertical: LSR velocity), observed (left) and predicted by the neural model (right). Gaps are RA ranges with no data on that track.")


waterfalls(tracks[: len(tracks) // 2], "waterfalls_a", "part 1")
waterfalls(tracks[len(tracks) // 2:], "waterfalls_b", "part 2")

# ---- l-v data / model / residual
low = np.abs(b) < 10
I_o, I_m, I_r = lv_image(Tobs, low), lv_image(Tmod, low), lv_image(res, low)
fig, axs = plt.subplots(3, 1, figsize=(14, 13), sharex=True)
for axx, I_, t_, cm, kw in [(axs[0], I_o, "LRO-H1 data", "inferno", dict(vmin=0, vmax=45)),
                            (axs[1], I_m, "neural Galaxy model", "inferno", dict(vmin=0, vmax=45)),
                            (axs[2], I_r, "residual (data − model)", "RdBu_r", dict(vmin=-8, vmax=8))]:
    im = axx.imshow(I_.T * Tsys, origin="lower", aspect="auto", extent=[0, 360, v[0], v[-1]], cmap=cm, **kw)
    axx.set_xlim(225, 25); axx.set_ylim(-160, 160); axx.set_ylabel("V_LSR [km/s]"); axx.set_title(t_)
    plt.colorbar(im, ax=axx, label="T_B [K]")
ll = np.linspace(26, 89, 100)
Vt = np.interp(R0 * np.sin(np.radians(ll)), R, V) - V0_ADOPTED * np.sin(np.radians(ll))
for axx in axs[:2]: axx.plot(ll, Vt, "c--", lw=1, label="model terminal velocity")
axs[0].legend(loc="lower left"); axs[-1].set_xlabel("Galactic longitude l [deg]")
save(fig, "lv_data_model_residual", "Longitude–velocity diagram: data, model, residual",
     "The classic l–v diagram near the plane (|b|<10°, weighted toward b=0). Inner-Galaxy gas reaches the terminal velocity at positive V for l<90°; the outer arms appear at negative V for 90°<l<180°. The residual shows what the smooth model leaves out: individual clouds and arm segments.")

# ---- b-v diagrams
targets = [45, 65, 85, 120, 150, 180]
fig, axs = plt.subplots(2, len(targets), figsize=(18, 8), sharey=True)
for k, lt in enumerate(targets):
    d = np.abs(((l - lt + 180) % 360) - 180) < 4
    for j, (T_, t_) in enumerate([(Tobs, "data"), (Tmod, "model")]):
        o = np.argsort(b[d])
        if d.sum() > 3:
            bb = b[d][o]; grid_b = np.arange(-50, 51, 1.0)
            img = np.array([np.nan_to_num(T_[d][o][np.argmin(np.abs(bb - g))]) if np.min(np.abs(bb - g)) < 2 else np.full(len(v), np.nan) for g in grid_b])
            axs[j, k].imshow(img.T * Tsys, origin="lower", aspect="auto", extent=[-50, 50, v[0], v[-1]], cmap="inferno", vmin=0, vmax=40)
        axs[j, k].set_ylim(-150, 120); axs[j, k].set_title(f"l≈{lt}° {t_}", fontsize=10)
        axs[j, k].set_xlabel("b [deg]")
axs[0, 0].set_ylabel("V_LSR"); axs[1, 0].set_ylabel("V_LSR")
save(fig, "bv_diagrams", "Latitude–velocity cuts",
     "Latitude–velocity diagrams at six longitudes (top: data; bottom: model). Distant (high |V|) gas is confined to low |b|, while local gas near V≈0 spreads to high latitude: the signature of a thin disc seen from inside. The model bends its layer to follow small shifts in latitude, but this analysis does not measure the warp.")

# ---- sky maps data / model / residual
fig = plt.figure(figsize=(18, 11))
for k, (Z_, t_, cm, nrm) in enumerate([(W_obs, "data ∫T dv", "inferno", LogNorm(vmin=20, vmax=W_obs.max())),
                                       (W_mod, "model ∫T dv", "inferno", LogNorm(vmin=20, vmax=W_obs.max())),
                                       (W_obs - W_mod, "residual", "RdBu_r", TwoSlopeNorm(0, -300, 300))]):
    ax = fig.add_subplot(2, 2, k + 1, projection="aitoff")
    sc = ax.scatter(x, y, c=Z_, s=5, cmap=cm, norm=nrm); ax.set_title(t_); ax.set_xticklabels([])
    plt.colorbar(sc, ax=ax, shrink=.6, label="K km/s")
ax = fig.add_subplot(2, 2, 4)
ax.scatter(W_mod, W_obs, s=4, c=np.abs(b), cmap="viridis"); mx = W_obs.max()
ax.plot([0, mx], [0, mx], "k--"); ax.set_xlabel("model ∫T dv [K km/s]"); ax.set_ylabel("data ∫T dv"); ax.set_title("pixel by pixel (colour = |b|)")
save(fig, "sky_maps_integrated", "Integrated-HI sky maps: data, model, residual",
     "Integrated emission on the sky for data and model, the residual, and a pixel-by-pixel comparison. Systematic residuals mark structures not in an axisymmetric-plus-arms disc (e.g. the Gould Belt/local clouds at mid-latitude).")

# ---- first moment
def mom1(T):
    Tp = np.clip(np.nan_to_num(T[:, lineb]), 0, None)
    return (Tp * v[lineb]).sum(1) / np.maximum(Tp.sum(1), 1e-9)
fig = plt.figure(figsize=(18, 6))
for k, (T_, t_) in enumerate([(Tobs, "data"), (Tmod, "model")]):
    ax = fig.add_subplot(1, 2, k + 1, projection="aitoff")
    sc = ax.scatter(x, y, c=mom1(T_), s=5, cmap="RdBu_r", vmin=-50, vmax=50); ax.set_title(f"mean velocity, {t_}"); ax.set_xticklabels([])
    plt.colorbar(sc, ax=ax, shrink=.6, label="⟨V_LSR⟩ [km/s]")
save(fig, "velocity_field_sky", "Mean-velocity field on the sky",
     "Intensity-weighted mean velocity. Positive in the first quadrant (gas inside the solar circle moving away), negative in the second (outer Galaxy approaching): differential Galactic rotation seen directly.")

# ---- cosecant law
fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
hi_ = (np.abs(b) > 10) & (npx >= 5)
sb = np.sin(np.radians(np.abs(b)))
for sgn, c_, lab in [(1, "C0", "north"), (-1, "C3", "south")]:
    m = hi_ & (np.sign(b) == sgn)
    ax[0].plot(np.abs(b[m]), W_obs[m] * sb[m], ".", ms=2, color=c_, alpha=.4, label=f"data {lab}")
    bins = np.arange(10, 60, 5); mid = bins[:-1] + 2.5
    med = [np.median(W_mod[m][(np.abs(b[m]) >= lo) & (np.abs(b[m]) < lo + 5)] * sb[m][(np.abs(b[m]) >= lo) & (np.abs(b[m]) < lo + 5)]) if ((np.abs(b[m]) >= lo) & (np.abs(b[m]) < lo + 5)).sum() else np.nan for lo in bins[:-1]]
    ax[0].plot(mid, med, "-", color=c_, lw=2.5, label=f"model {lab}")
ax[0].axhline(3e20 / 1.823e18, color="k", ls=":", label="slab constant (3×10²⁰ cm⁻²)")
ax[0].set_xlabel("|b| [deg]"); ax[0].set_ylabel("∫T dv · sin|b| [K km/s]"); ax[0].set_ylim(0, 600); ax[0].legend(fontsize=8)
ax[0].set_title("Plane-parallel test: W·sin|b| should be constant")
m = hi_
ax[1].loglog(sb[m], W_obs[m], ".", ms=2, alpha=.4)
ss = np.logspace(np.log10(.17), 0, 50); A0 = np.median(W_obs[m] * sb[m] ** classic["W_vs_sinb_powerlaw_exponent"])
ax[1].loglog(ss, A0 * ss ** -classic["W_vs_sinb_powerlaw_exponent"], "r-", label=f"W ∝ (sin|b|)^−{classic['W_vs_sinb_powerlaw_exponent']:.2f}")
ax[1].loglog(ss, np.median(W_obs[m] * sb[m]) / ss, "k--", label="pure slab, exponent 1")
ax[1].set_xlabel("sin|b|"); ax[1].set_ylabel("W [K km/s]"); ax[1].legend(); ax[1].set_title("The cosecant law")
save(fig, "cosecant_law", "The cosecant law of the HI layer",
     "If the Sun sits inside a uniform plane-parallel layer, the column density scales as 1/sin|b|. The data rise in this way, a little more steeply, with wide scatter and a north–south difference from real clouds.")

# ================================================================== B. KINEMATICS INSIDE THE SUN'S ORBIT
q1 = (l > 12) & (l < 88) & (np.abs(b) < 4) & (npx >= 5)
iq = np.where(q1)[0]
vt_obs = np.array([term_vel(Tobs[i] * Tsys, max(5 * noise[i] * Tsys, 0.02 * Tsys)) for i in iq])
vt_mod = np.array([term_vel(Tmod[i] * Tsys, max(5 * noise[i] * Tsys, 0.02 * Tsys)) for i in iq])
lgrid = np.arange(20, 90, 2.0)
Tpen = predict(model, np.radians(lgrid), np.zeros_like(lgrid), beam=False)
vt_pen = np.array([term_vel(Tpen[i] * Tsys, 0.02 * Tsys) for i in range(len(lgrid))])
vt_true = np.interp(R0 * np.sin(np.radians(lgrid)), R, V) - V0_ADOPTED * np.sin(np.radians(lgrid))
fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
ax[0].plot(l[iq], vt_obs, "k.", ms=4, label="data (beam-smeared)")
ax[0].plot(l[iq], vt_mod, "r.", ms=4, label="model through beam")
ax[0].plot(lgrid, vt_pen, "b-", label="model, pencil beam")
ax[0].plot(lgrid, vt_true, "g--", label="tangent-point velocity of the model")
ax[0].set_xlabel("l [deg]"); ax[0].set_ylabel("terminal velocity [km/s]"); ax[0].legend(fontsize=9)
ax[0].set_title("Why a forward model is needed: beam bias on terminal velocities")
ax[1].plot(l[iq], vt_obs - np.interp(l[iq], lgrid, vt_true), "k.", ms=4, label="data − model's own")
ax[1].plot(l[iq], vt_mod - np.interp(l[iq], lgrid, vt_true), "r.", ms=4, label="model through beam − model's own")
ax[1].axhline(0, color="k", lw=.8); ax[1].set_xlabel("l [deg]"); ax[1].set_ylabel("bias [km/s]"); ax[1].legend()
ax[1].set_title("The 14.7° beam inflates terminal velocities")
save(fig, "terminal_velocity_bias", "Terminal velocities and beam bias",
     "Terminal velocities measured from the data (black) are reproduced by the model seen through the same beam (red), but the model's own velocities at the tangent points (green) are lower: the wide beam drags in emission from smaller l. This is why the spectra are compared with a model seen through the beam.")

# ================================================================== C. MATCH OF THE MODEL, AND WHAT IT DOES NOT TELL
targets = [(35, 0), (45, 0), (60, 0), (75, 0), (85, 3), (110, 5), (125, 2), (140, -2), (160, -3), (180, 0), (200, -5), (210, -12), (60, -30), (100, 30), (150, 40), (30, 50)]
fig, axs = plt.subplots(4, 4, figsize=(18, 13), sharex=True)
Tpen_t = predict(model, np.radians([t[0] for t in targets]), np.radians([t[1] for t in targets]), beam=False)
for k, (lt, bt) in enumerate(targets):
    axx = axs.ravel()[k]
    d = np.hypot(((l - lt + 180) % 360 - 180) * np.cos(np.radians(bt)), b - bt); i = int(np.argmin(d))
    axx.plot(v, Tobs[i] * Tsys, "k", lw=1, label="data")
    axx.plot(v, Tmod[i] * Tsys, "r", lw=1.5, label="model (beam)")
    axx.plot(v, Tpen_t[k] * Tsys, "b", lw=.8, alpha=.6, label="model (pencil beam)")
    axx.set_title(f"l={l[i]:.0f}°, b={b[i]:+.0f}°", fontsize=10); axx.set_xlim(-180, 180)
axs[0, 0].legend(fontsize=8)
for a_ in axs[-1]: a_.set_xlabel("V_LSR [km/s]")
for a_ in axs[:, 0]: a_.set_ylabel("T_B [K]")
save(fig, "spectra_grid", "Spectra: data, model, and what a big dish would see",
     "Sixteen sample spectra: data (black), model through the 14.7° beam (red), and the same model through an infinitely narrow beam (blue), as a large telescope would see this one Galaxy. Other models that match the recordings as well would look different there.")

fig, axs = plt.subplots(2, 2, figsize=(15, 10))
z_ = (res / noise[:, None])[np.isfinite(res)]
axs[0, 0].hist(np.clip(z_, -20, 20), bins=200, density=True, color="0.4")
xx = np.linspace(-6, 6, 200); axs[0, 0].plot(xx, np.exp(-xx ** 2 / 2) / np.sqrt(2 * np.pi), "r", label="pure noise")
axs[0, 0].set_yscale("log"); axs[0, 0].set_xlabel("residual / noise"); axs[0, 0].legend(); axs[0, 0].set_title("Residual distribution")
rr = np.sqrt(np.nanmean(res ** 2, 1)) * Tsys
axs[0, 1].scatter(l, rr, c=np.abs(b), s=4); axs[0, 1].set_xlabel("l [deg]"); axs[0, 1].set_ylabel("rms residual [K]"); axs[0, 1].set_title("Residual vs longitude (colour |b|)")
axs[1, 0].scatter(b, rr, s=4, c="C0"); axs[1, 0].set_xlabel("b [deg]"); axs[1, 0].set_ylabel("rms residual [K]"); axs[1, 0].set_title("Residual vs latitude")
axs[1, 1].plot(v, np.nanmean(res, 0) * Tsys, "k", label="mean residual"); axs[1, 1].plot(v, np.nanstd(res, 0) * Tsys, "r", label="rms residual")
axs[1, 1].set_xlabel("V_LSR"); axs[1, 1].set_ylabel("K"); axs[1, 1].legend(); axs[1, 1].set_title("Residual vs velocity")
save(fig, "residuals", "Residual diagnostics",
     "Where the model misses: residuals are concentrated at low latitude and low velocity (local clouds and arm segments smoother models cannot represent) and in a few directions with extra structure; elsewhere they approach the radiometer noise.")

import shutil
fn = f"{len(INDEX) + 1:02d}_fits_compared.png"
shutil.copyfile(os.path.join(HERE, "figures", "fits_compared.png"), os.path.join(GAL, fn))
INDEX.append(dict(file=fn, title="One sky, many Galaxies: what is not measured", caption=RULE + " Every line is a "
                  "Galaxy that matches the recordings about equally well (made by step 6 from the free fits and those with one "
                  "quantity held). Where the lines differ, nothing is measured: the outer rotation curve, the thickness of the "
                  "layer, how the gas thins outwards and the warp.")); print("  saved", fn)

# beam effect: pencil-beam l-v at b=0
lg = np.arange(0, 360, 1.0)
Tp0 = predict(model, np.radians(lg), np.zeros_like(lg), beam=False)
Tb0 = predict(model, np.radians(lg), np.zeros_like(lg), beam=True)
fig, axs = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
for axx, T_, t_ in [(axs[0], Tp0, "neural Galaxy at b=0, infinitely narrow beam (full 360°, incl. regions never observed)"), (axs[1], Tb0, "same model through the 14.7° LRO-H1 beam")]:
    im = axx.imshow(T_.T * Tsys, origin="lower", aspect="auto", extent=[0, 360, v[0], v[-1]], cmap="inferno", vmin=0, vmax=np.percentile(Tp0 * Tsys, 99.5))
    axx.set_title(t_); axx.set_ylabel("V_LSR [km/s]"); plt.colorbar(im, ax=axx, label="T_B [K]")
    axx.axvspan(0, 30, color="w", alpha=.15); axx.axvspan(215, 360, color="w", alpha=.15)
axs[1].set_xlim(360, 0); axs[1].set_xlabel("l [deg]  (pale = not observed by LRO-H1: extrapolation)")
save(fig, "beam_effect_lv", "The Galaxy at full resolution vs through the dish",
     "The best-matching model Galaxy as a perfect telescope would see it (top) and through the 14.7° beam (bottom). It is one of many Galaxies that match the recordings, so its fine detail is not a finding. Southern longitudes (pale) were never observed: the network filled them in.")

# ---- stacked spectra (stacked_spectra.py, V1.3): NMR-style waterfalls of position in the Galaxy against HI power,
# 2D and 3D. Also writes figures/stacked/ (PNG + SVG, CSV, interactive 3D HTML, animation GIF).
# Map 1 vs map 2: env STACK_COMPARE = another pipeline folder; by default a map-2 analysis under analyses/ if present.
import stacked_spectra
_cmp = os.environ.get("STACK_COMPARE") or next(iter(sorted(glob.glob(os.path.join(HERE, "analyses", "LRO-H1_map2_*")))), None)
_items, _extra = stacked_spectra.make_standard_set(HERE, compare_root=_cmp)
for _it in _items:
    _fn = f"{len(INDEX) + 1:02d}_{_it['name']}.png"
    shutil.copyfile(_it["png"], os.path.join(GAL, _fn))
    INDEX.append(dict(file=_fn, title=_it["title"], caption=_it["caption"])); print("  saved", _fn)

json.dump(INDEX, open(os.path.join(GAL, "index.json"), "w"), indent=1, ensure_ascii=False)
print(f"{len(INDEX)} figures written to {GAL}")
