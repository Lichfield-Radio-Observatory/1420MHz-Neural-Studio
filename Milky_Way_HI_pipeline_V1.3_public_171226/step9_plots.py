# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.3_171226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 9: the plot suite.  Produces figures/gallery/NN_*.png plus figures/gallery/index.json
(title + caption per figure), demonstrating the data, the neural Galaxy model, and every
relationship it finds between Galactic structure, mass and rotation.  V1.3: the last figures are the
stacked-spectra views from stacked_spectra.py, whose extra outputs (SVG, CSV, 3D HTML, GIF) go to figures/stacked/.

Run after step6_laws.py.  Safe to re-run; ~2-4 minutes.
"""
import os, glob, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
import torch

from galaxy_model import (load_model, predict, gauge_fix, R0, VDAT, V0_ADOPTED, HERE)

C = os.path.join(HERE, "cache")
GAL = os.path.join(HERE, "figures", "gallery"); os.makedirs(GAL, exist_ok=True)
G_kpc, G_pc = 4.30091e-6, 4.30091e-3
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
laws = json.load(open(os.path.join(C, "laws.json")))
classic = json.load(open(os.path.join(C, "classic.json")))
run_files = sorted(glob.glob(os.path.join(C, "galaxy_nn_seed*.npz")))
runs = [dict(np.load(f)) for f in run_files]
R = runs[0]["R"]
Rlo, Rhi = laws["R_supported"]
stack = lambda k: np.array([r[k] for r in runs])
V_raw = stack("V"); V_all = gauge_fix(V_raw, R)
S_all, h_all = stack("Sigma"), stack("h")
A_all = np.array([r["A"] for r in runs])
iR0 = int(np.argmin(np.abs(R - R0)))
Tsys_k = 6.0e20 / (1.823e18 * A_all * S_all[:, iR0])          # per-run calibration (Dickey & Lockman local column)
Tsys = float(np.mean(Tsys_k))
SigHI = 1.823e18 * (A_all * Tsys_k)[:, None] * S_all / 1.25e20  # Msun/pc^2
sup = (R >= Rlo) & (R <= Rhi)
model = load_model(os.path.join(C, "galaxy_nn_seed0.pt"))
dv = v[1] - v[0]


def band(ax, x, Y, color, label=None, lw=2):
    m, s = Y.mean(0), (Y.std(0, ddof=1) if len(Y) > 1 else 0 * Y[0])
    ax.fill_between(x, m - s, m + s, color=color, alpha=.25, lw=0)
    ax.plot(x, m, color=color, lw=lw, label=label)
    return m, s


def shade(ax, xmax=30):
    ax.axvspan(0, Rlo, color="0.92", zorder=0); ax.axvspan(Rhi, xmax, color="0.92", zorder=0)


# ---- model predictions for every pixel (cached)
pc = os.path.join(C, "pred_all_seed0.npy")
if os.path.exists(pc) and os.path.getmtime(pc) > os.path.getmtime(os.path.join(C, "galaxy_nn_seed0.pt")):
    Tmod = np.load(pc)
else:
    print("predicting all pixels ...")
    Tmod = predict(model, np.radians(l), np.radians(b)); np.save(pc, Tmod)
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
ax.set_title("Sky coverage of the 14 LRO-H1 drift tracks, coloured by integrated HI")
save(fig, "sky_coverage", "Sky coverage and integrated HI",
     "Every stacked 1° pixel of the 14 declination tracks in Galactic coordinates (Aitoff, l increasing to the left), coloured by integrated HI emission. The tracks cross the Galactic plane twice each, from l≈32° (inner Galaxy) to l≈215° (beyond the anticentre).")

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
Vt = np.interp(R0 * np.sin(np.radians(ll)), R, V_all.mean(0)) - V0_ADOPTED * np.sin(np.radians(ll))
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
     "Latitude–velocity diagrams at six longitudes (top: data; bottom: model). Distant (high |V|) gas is confined to low |b|, while local gas near V≈0 spreads to high latitude: the signature of a thin disc seen from inside. Asymmetries in b at high |V| trace the warp.")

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
k_ = laws.get("W_vs_sinb_powerlaw_exponent", classic["W_vs_sinb_powerlaw_exponent"])
ss = np.logspace(np.log10(.17), 0, 50); A0 = np.median(W_obs[m] * sb[m] ** classic["W_vs_sinb_powerlaw_exponent"])
ax[1].loglog(ss, A0 * ss ** -classic["W_vs_sinb_powerlaw_exponent"], "r-", label=f"W ∝ (sin|b|)^−{classic['W_vs_sinb_powerlaw_exponent']:.2f}")
ax[1].loglog(ss, np.median(W_obs[m] * sb[m]) / ss, "k--", label="pure slab, exponent 1")
ax[1].set_xlabel("sin|b|"); ax[1].set_ylabel("W [K km/s]"); ax[1].legend(); ax[1].set_title("The cosecant law")
save(fig, "cosecant_law", "The cosecant law of the HI layer",
     "If the Sun sits inside a uniform plane-parallel layer, the column density scales as 1/sin|b|. The data follow it closely, with a steeper exponent and a north–south difference caused by local clouds and the Sun's height above the mid-plane.")

# ================================================================== B. ROTATION & KINEMATICS
q1 = (l > 12) & (l < 88) & (np.abs(b) < 4) & (npx >= 5)
iq = np.where(q1)[0]
vt_obs = np.array([term_vel(Tobs[i] * Tsys, max(5 * noise[i] * Tsys, 0.02 * Tsys)) for i in iq])
vt_mod = np.array([term_vel(Tmod[i] * Tsys, max(5 * noise[i] * Tsys, 0.02 * Tsys)) for i in iq])
lgrid = np.arange(20, 90, 2.0)
Tpen = predict(model, np.radians(lgrid), np.zeros_like(lgrid), beam=False)
vt_pen = np.array([term_vel(Tpen[i] * Tsys, 0.02 * Tsys) for i in range(len(lgrid))])
vt_true = np.interp(R0 * np.sin(np.radians(lgrid)), R, V_all.mean(0)) - V0_ADOPTED * np.sin(np.radians(lgrid))
fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
ax[0].plot(l[iq], vt_obs, "k.", ms=4, label="data (beam-smeared)")
ax[0].plot(l[iq], vt_mod, "r.", ms=4, label="model through beam")
ax[0].plot(lgrid, vt_pen, "b-", label="model, pencil beam")
ax[0].plot(lgrid, vt_true, "g--", label="true tangent-point velocity of model")
ax[0].set_xlabel("l [deg]"); ax[0].set_ylabel("terminal velocity [km/s]"); ax[0].legend(fontsize=9)
ax[0].set_title("Why a forward model is needed: beam bias on terminal velocities")
ax[1].plot(l[iq], vt_obs - np.interp(l[iq], lgrid, vt_true), "k.", ms=4, label="data − true")
ax[1].plot(l[iq], vt_mod - np.interp(l[iq], lgrid, vt_true), "r.", ms=4, label="model-through-beam − true")
ax[1].axhline(0, color="k", lw=.8); ax[1].set_xlabel("l [deg]"); ax[1].set_ylabel("bias [km/s]"); ax[1].legend()
ax[1].set_title("The 14.7° beam inflates terminal velocities")
save(fig, "terminal_velocity_bias", "Terminal velocities and beam bias",
     "Terminal velocities measured from the data (black) are reproduced by the model seen through the same beam (red), but the model's true tangent-point velocities (green) are lower: the wide beam drags in emission from smaller l. The neural model corrects for this automatically.")

fig, ax = plt.subplots(1, 2, figsize=(16, 6))
for r_ in V_all: ax[0].plot(R, r_, color="0.7", lw=.7)
Vm, Vs = band(ax[0], R, V_all, "C0", "neural V(R), V0 from Sgr A*")
rt = R0 * np.sin(np.radians(l[iq]))
ax[0].plot(rt, vt_obs + V0_ADOPTED * np.sin(np.radians(l[iq])), "k.", ms=3, alpha=.5, label="raw tangent points (beam-biased)")
flatV0 = laws.get("V0_if_flat")
if flatV0:
    ax[0].plot(R, gauge_fix(V_raw, R, V0=flatV0).mean(0), "m:", lw=2, label=f"same data, V0={flatV0:.0f} (flattest curve)")
for d in laws["rotation_curve_laws"][:3]:
    pass
ax[0].axhline(V0_ADOPTED, color="k", lw=.6, ls="--")
shade(ax[0]); ax[0].set_xlim(0, 30); ax[0].set_ylim(100, max(330, float(np.nanmax(V_all[:, sup])) * 1.08))
ax[0].set_xlabel("R [kpc]"); ax[0].set_ylabel("V_circ [km/s]"); ax[0].legend(fontsize=8)
ax[0].set_title("Rotation curve of the Milky Way from LRO-H1")
dOm = V_raw / R[None] - np.array([np.interp(R0, R, r_) for r_ in V_raw])[:, None] / R0
band(ax[1], R, dOm, "C2", "Ω(R) − Ω0 (what HI measures)")
ax[1].axhline(0, color="k", lw=.6); shade(ax[1])
Om = V_all / R[None]; band(ax[1], R, Om - 30, "C1", "Ω(R) − 30, with Ω0 from Sgr A*")
ax[1].set_xlim(2, 30); ax[1].set_ylim(-25, 60); ax[1].set_xlabel("R [kpc]"); ax[1].set_ylabel("km s⁻¹ kpc⁻¹")
ax[1].legend(fontsize=9); ax[1].set_title("Angular velocity: the directly measured quantity")
save(fig, "rotation_curve", "Rotation curve and angular velocity",
     f"Left: circular speed V(R) (blue band = bootstrap spread incl. 5 km/s scale uncertainty; grey = individual fits). Right: the gauge-free observable Ω(R)−Ω0. HI kinematics fix the shape; the absolute level uses the Sgr A* proper motion (V0={V0_ADOPTED:.0f} km/s). A perfectly flat curve would need V0≈{flatV0:.0f} km/s.")

# ---- law ranking / Pareto
fig, axs = plt.subplots(1, 3, figsize=(18, 5))
for axx, key, t_ in [(axs[0], "rotation_curve_laws", "rotation V(R)"), (axs[1], "surface_density_laws", "surface density Σ(R)"), (axs[2], "flaring_laws", "thickness h(R)")]:
    L_ = laws[key]; b0 = L_[0]["bic"]
    for d in L_:
        axx.scatter(d["k"], d["bic"] - b0, s=60, color="C3" if d is L_[0] else "C0", zorder=3)
        axx.annotate(d["name"], (d["k"], d["bic"] - b0), textcoords="offset points", xytext=(6, 4), fontsize=9)
    axx.set_yscale("symlog", linthresh=2); axx.set_xlabel("number of free constants (complexity)"); axx.set_ylabel("ΔBIC (lower = better)")
    axx.set_title(f"Symbolic regression: {t_}"); axx.set_xlim(.5, 3.8)
save(fig, "law_pareto", "Symbolic-regression law ranking",
     "Every candidate closed-form law fitted to the neural fields, plotted as complexity versus ΔBIC (red = winner). A law is preferred only if its extra constants buy a real improvement; ΔBIC > 10 is decisive evidence against a law.")

# ================================================================== C. MASS
M_all = V_all ** 2 * R[None] / G_kpc
fig, ax = plt.subplots(1, 3, figsize=(19, 5.5))
band(ax[0], R, M_all / 1e10, "C0", "M(<R) = V²R/G")
mm = laws["mass_model"]
from laws_lib import model_bary, v_hern, v_expdisc, v_nfw, BULGE, RD  # noqa: E402
pf = mm["baryons_plus_NFW"]
Mb = model_bary(R, pf["Mdisc"]) ** 2 * R / G_kpc
Mgas = np.array([np.trapezoid(SigHI.mean(0)[:i + 1] * 1.36 * 2 * np.pi * R[:i + 1] * 1e6, R[:i + 1]) for i in range(len(R))])
ax[0].plot(R, Mb / 1e10, "g:", lw=2, label="stars (bulge+disc, fit)")
ax[0].plot(R, Mgas / 1e10, "c-.", lw=2, label="atomic gas (measured)")
ax[0].plot(R, (M_all.mean(0) - Mb - Mgas) / 1e10, "k--", label="dark (difference)")
shade(ax[0]); ax[0].set_xlim(0, 30); ax[0].set_ylim(0, None); ax[0].set_xlabel("R [kpc]"); ax[0].set_ylabel("10¹⁰ M⊙"); ax[0].legend(fontsize=8)
ax[0].set_title("Enclosed mass and its parts")
fdm = 1 - (Mb + Mgas)[None] / M_all
band(ax[1], R, fdm * 100, "k", "dark-matter fraction inside R")
shade(ax[1]); ax[1].set_xlim(0, 30); ax[1].set_ylim(0, 100); ax[1].set_xlabel("R [kpc]"); ax[1].set_ylabel("%"); ax[1].legend()
ax[1].set_title("How much of the mass is unseen?")
lnM = np.log(M_all.mean(0)); slope = np.gradient(lnM, np.log(R))
ax[2].plot(R, slope, "C0", lw=2, label="d ln M / d ln R")
ax[2].axhline(1, color="k", ls="--", label="flat curve: M ∝ R"); ax[2].axhline(0, color="g", ls=":", label="Keplerian: M = const")
shade(ax[2]); ax[2].set_xlim(0, 30); ax[2].set_ylim(-.2, 2); ax[2].set_xlabel("R [kpc]"); ax[2].legend()
ax[2].set_title("Mass-growth law: M ∝ R^slope")
save(fig, "mass", "Enclosed mass, dark matter fraction, mass-growth law",
     "Dynamical mass from M=V²R/G compared with stars (fitted bulge+exponential disc) and measured atomic gas. Mass keeps growing roughly ∝R long after the light runs out: the classic dark-matter signature.")

fig, ax = plt.subplots(1, 2, figsize=(16, 6))
Vfit = np.sqrt(model_bary(R, pf["Mdisc"]) ** 2 + v_nfw(R, pf["rho_s"], pf["rs"]) ** 2)
Vgas = np.sqrt(G_kpc * Mgas / R)
band(ax[0], R, V_all, "k", "measured V(R)")
ax[0].plot(R, v_hern(R, *BULGE), label="bulge (fixed)"); ax[0].plot(R, v_expdisc(R, pf["Mdisc"], RD), label="stellar disc")
ax[0].plot(R, Vgas, label="HI+He gas (sph. approx)"); ax[0].plot(R, v_nfw(R, pf["rho_s"], pf["rs"]), label="NFW dark halo")
ax[0].plot(R, Vfit, "r--", lw=2, label="total model"); ax[0].plot(R, model_bary(R, mm["baryons_only"]["Mdisc"]), "g:", lw=2, label="best baryons-only")
shade(ax[0]); ax[0].set_xlim(0, 30); ax[0].set_ylim(0, 320); ax[0].set_xlabel("R [kpc]"); ax[0].set_ylabel("V [km/s]"); ax[0].legend(fontsize=8)
ax[0].set_title("Rotation-curve decomposition")
rho_sph = np.gradient(M_all.mean(0), R) / (4 * np.pi * R ** 2) / 1e9    # Msun/pc^3
ax[1].loglog(R, rho_sph, "C0", lw=2, label="ρ from dM/dR (spherical)")
mfit = sup & (R > 6)
kk, cc = np.polyfit(np.log(R[mfit]), np.log(np.clip(rho_sph[mfit], 1e-9, None)), 1)
ax[1].loglog(R, np.exp(cc) * R ** kk, "r--", label=f"law: ρ ∝ R^{kk:.2f}")
ax[1].loglog(R, 10 ** 0 * pf["rho_s"] / 1e9 / ((R / pf["rs"]) * (1 + R / pf["rs"]) ** 2), "k:", label="NFW halo fit")
ax[1].set_xlim(2, 30); ax[1].set_xlabel("R [kpc]"); ax[1].set_ylabel("ρ [M⊙/pc³]"); ax[1].legend(); ax[1].set_title("Mass density law")
save(fig, "mass_decomposition", "Rotation-curve decomposition and density law",
     f"Contributions of bulge, stellar disc, gas and an NFW dark halo to the rotation curve, and the spherical-equivalent density profile. The density falls as ρ∝R^{kk:.1f} over the supported range (an isothermal dark halo gives R^-2).")

# ================================================================== D. GAS DISC STRUCTURE
fig, ax = plt.subplots(1, 2, figsize=(16, 6))
band(ax[0], R, SigHI, "C0", "Σ_HI(R), neural")
from laws_lib import sd_cands  # noqa: E402
for d in laws["surface_density_laws"][:3]:
    f_ = [c for c in sd_cands if c[0] == d["name"]][0][1]
    curve = np.exp(f_(R, *d["params"]))
    ax[0].plot(R, curve / np.interp(R0, R, curve) * SigHI.mean(0)[iR0], "--", label=f"law: {d['name']}")
ax[0].set_yscale("log"); shade(ax[0]); ax[0].set_xlim(0, 30); ax[0].set_ylim(.05, 50)
ax[0].set_xlabel("R [kpc]"); ax[0].set_ylabel("Σ_HI [M⊙/pc²]"); ax[0].legend(fontsize=8); ax[0].set_title("HI surface density")
cum = np.array([np.trapezoid(SigHI.mean(0)[:i + 1] * 2 * np.pi * R[:i + 1] * 1e6, R[:i + 1]) for i in range(len(R))])
ax[1].plot(R, cum / 1e9, "C0", lw=2, label="HI mass inside R (axisymmetric)")
ax[1].plot(R, cum * 1.36 / 1e9, "C1", lw=2, label="× 1.36 helium")
shade(ax[1]); ax[1].set_xlim(0, 30); ax[1].set_xlabel("R [kpc]"); ax[1].set_ylabel("10⁹ M⊙"); ax[1].legend(); ax[1].set_title("Cumulative atomic gas mass")
save(fig, "surface_density", "HI surface density and gas mass",
     "Face-on HI surface density (calibrated to the standard local column) with the competing laws, and the cumulative atomic gas mass. Most HI lies outside the solar circle, unlike the stars.")

fig, ax = plt.subplots(1, 2, figsize=(16, 6))
band(ax[0], R, h_all * 0.8814 * 1e3, "C0", "HWHM of HI layer")
from laws_lib import fl_cands  # noqa: E402
for d in laws["flaring_laws"][:3]:
    f_ = [c for c in fl_cands if c[0] == d["name"]][0][1]
    ax[0].plot(R, f_(R, *d["params"]) * 0.8814 * 1e3, "--", label=f"law: {d['name']}")
ax[0].set_yscale("log"); shade(ax[0]); ax[0].set_xlim(0, 30); ax[0].set_xlabel("R [kpc]"); ax[0].set_ylabel("pc"); ax[0].legend(fontsize=8)
ax[0].set_title("Flaring: the gas disc thickens outward")
zz = np.linspace(-3, 3, 400)
for Rr in [6, R0, 12, 16, 20]:
    hh = np.interp(Rr, R, h_all.mean(0)); Ss = np.interp(Rr, R, SigHI.mean(0))
    nz = Ss * 1.25e20 / (2 * hh * 3.086e21) / np.cosh(zz / hh) ** 2
    ax[1].semilogy(zz, nz, label=f"R={Rr:.1f} kpc")
ax[1].set_ylim(1e-4, 2); ax[1].set_xlabel("z [kpc]"); ax[1].set_ylabel("n_HI [cm⁻³]"); ax[1].legend(); ax[1].set_title("Vertical density profiles")
save(fig, "flaring", "Flaring of the HI layer",
     "Half-thickness of the HI layer versus radius with the candidate flaring laws, and the vertical density profiles n(z) at several radii: the outer disc is thinner in density but much thicker in height.")

# meridional slices from the full model (warp included)
with torch.no_grad():
    Rg = torch.linspace(0, 25, 251); Zg = torch.linspace(-3, 3, 241)
    RR, ZZ = torch.meshgrid(Rg, Zg, indexing="ij")
    fig, axs = plt.subplots(2, 2, figsize=(16, 8), sharex=True, sharey=True)
    for axx, phd in zip(axs.ravel(), [0, 90, 180, 270]):
        ph = np.radians(phd)
        n = model.density(RR * np.cos(ph), RR * np.sin(ph), ZZ - model.zsun, RR).numpy()
        n_cm = n / np.interp(R0, R, runs[0]["Sigma"]) * (6e20 / 3.086e21)
        im = axx.imshow(n_cm.T, origin="lower", aspect="auto", extent=[0, 25, -3, 3], cmap="magma", norm=LogNorm(1e-3, 2))
        z0 = model.z0(Rg, Rg * np.cos(ph), Rg * np.sin(ph)).numpy()
        axx.plot(Rg, z0, "c-", lw=1, label="mid-plane z0")
        axx.set_title(f"galactocentric azimuth φ = {phd}°" + ("  (towards Sun)" if phd == 0 else ""))
        axx.axvline(R0, color="w", lw=.5, ls=":")
    for a_ in axs[-1]: a_.set_xlabel("R [kpc]")
    for a_ in axs[:, 0]: a_.set_ylabel("z [kpc]")
    fig.colorbar(im, ax=axs, label="n_HI [cm⁻³]")
save(fig, "edge_on_slices", "Edge-on (meridional) density slices",
     "Slices through the neural HI disc at four azimuths: the layer flares strongly beyond the solar circle and its mid-plane (cyan) bends up on one side and down on the other: the warp.")

# face-on maps
xs = runs[0]["xs"]; XX, YY = np.meshgrid(xs, xs, indexing="ij"); RRf = np.hypot(XX, YY)
face = np.mean([r["face"] / r["Sigma"][iR0] for r in runs], 0) * SigHI.mean(0)[iR0]
modl = np.mean([np.log(r["face"] / np.interp(np.hypot(XX, YY), r["R"], r["Sigma"])) for r in runs], 0)
fig, axs = plt.subplots(1, 2, figsize=(17, 7.5))
im = axs[0].imshow(face.T, origin="lower", extent=[xs[0], xs[-1], xs[0], xs[-1]], cmap="viridis", norm=LogNorm(.3, 30))
plt.colorbar(im, ax=axs[0], label="Σ_HI [M⊙/pc²]")
im2 = axs[1].imshow(np.where(RRf < Rhi + 2, modl, np.nan).T, origin="lower", extent=[xs[0], xs[-1], xs[0], xs[-1]], cmap="RdBu_r", vmin=-1, vmax=1)
plt.colorbar(im2, ax=axs[1], label="ln(Σ / Σ_axisymmetric)")
sr = laws.get("spiral_ridge")
th = np.linspace(0, 2 * np.pi, 300)
for axx in axs:
    axx.plot(R0, 0, "y*", ms=15, mec="k"); axx.plot(0, 0, "k+", ms=12)
    for rr in [R0, Rhi]: axx.plot(rr * np.cos(th), rr * np.sin(th), "k:", lw=.6)
    for lg in [30, 60, 90, 120, 150, 180, 210]:
        lr = np.radians(lg); s_ = np.linspace(0, 20, 2)
        axx.plot(R0 - s_ * np.cos(lr), s_ * np.sin(lr), color="0.5", lw=.4)
        axx.text(R0 - 19 * np.cos(lr), 19 * np.sin(lr), f"l={lg}°", fontsize=7, color="0.3")
    axx.set_xlim(-22, 22); axx.set_ylim(-22, 22); axx.set_aspect("equal"); axx.set_xlabel("x [kpc]"); axx.set_ylabel("y [kpc]")
if sr:
    pts = np.array(sr["points"]); axs[1].plot(pts[:, 1] * np.cos(np.radians(pts[:, 0])), pts[:, 1] * np.sin(np.radians(pts[:, 0])), "g.-", lw=2, label=f"ridge, pitch ≈{sr['pitch_deg']:.0f}°"); axs[1].legend(loc="lower left")
axs[0].set_title("Face-on HI surface density (neural model)"); axs[1].set_title("Non-axisymmetric structure (arms / inter-arm)")
save(fig, "face_on", "Face-on view of the HI disc",
     "Bird's-eye view reconstructed by the network: total surface density (left) and departures from axisymmetry (right; red = more gas). Grey rays are lines of sight from the Sun (star) at labelled longitudes; only the sectors those rays cross are constrained.")

# warp
warp_m = np.mean([r["warp"] for r in runs], 0) * 1e3
wl = laws["warp_law"]
fig, axs = plt.subplots(1, 2, figsize=(17, 6.5))
im = axs[0].imshow(np.where(RRf < Rhi + 2, warp_m, np.nan).T, origin="lower", extent=[xs[0], xs[-1], xs[0], xs[-1]], cmap="RdBu_r", vmin=-800, vmax=800)
plt.colorbar(im, ax=axs[0], label="mid-plane height z0 [pc]"); axs[0].plot(R0, 0, "y*", ms=15, mec="k")
axs[0].set_aspect("equal"); axs[0].set_xlim(-22, 22); axs[0].set_ylim(-22, 22); axs[0].set_title("Warp: height of the gas mid-plane")
phg = np.linspace(-180, 180, 361)
for k, Rr in enumerate([10, 12, 14, 16]):
    if Rr > Rhi + 1: continue
    zz_ = [warp_m[np.argmin(np.abs(xs - Rr * np.cos(np.radians(p_)))), np.argmin(np.abs(xs - Rr * np.sin(np.radians(p_))))] for p_ in phg]
    axs[1].plot(phg, zz_, color=f"C{k}", label=f"R={Rr} kpc (model)")
    axs[1].plot(phg, wl["a_kpc_inv"] * max(Rr - wl["R_w"], 0) ** 2 * np.sin(np.radians(phg) - np.radians(wl["phi_node_deg"])) * 1e3, "--", color=f"C{k}")
axs[1].set_xlabel("galactocentric azimuth φ [deg] (0 = Sun)"); axs[1].set_ylabel("z0 [pc]"); axs[1].legend(fontsize=8)
axs[1].set_title(f"Warp law z0 = a(R−{wl['R_w']:.1f})² sin(φ−{wl['phi_node_deg']:.0f}°) (dashed)")
save(fig, "warp", "The warp of the outer HI disc",
     "Height of the HI mid-plane across the disc and as a function of azimuth at fixed radius, with the fitted integral-sign warp law (dashed). The disc is flat inside the solar circle and bends beyond it: upward towards l≈90–180° and downward in the third quadrant, the same sense as the known Milky Way warp. The deepest part of the dip (y<0) lies beyond l=215°, which LRO-H1 never observed, so its depth there is extrapolated.")

# velocity field / kinematic distance
fig, axs = plt.subplots(1, 2, figsize=(17, 7))
Vm_ = V_all.mean(0)
Vxy = np.interp(RRf, R, Vm_)
phx = np.arctan2(YY, XX)
# LOS velocity from Sun at (R0,0): v = (V R0/R - V0) sin l, sin l = y_rel ... use geometry
dxs, dys = R0 - XX, YY
lsun = np.arctan2(dys, dxs)
vlos = (Vxy * R0 / np.maximum(RRf, .3) - V0_ADOPTED) * np.sin(lsun)
im = axs[0].imshow(np.where(RRf < 25, vlos, np.nan).T, origin="lower", extent=[xs[0], xs[-1], xs[0], xs[-1]], cmap="RdBu_r", vmin=-150, vmax=150)
axs[0].contour(xs, xs, vlos.T, levels=np.arange(-150, 151, 25), colors="k", linewidths=.4)
axs[0].plot(R0, 0, "y*", ms=15, mec="k"); axs[0].set_aspect("equal"); plt.colorbar(im, ax=axs[0], label="V_LSR [km/s]")
axs[0].set_title("Velocity field seen from the Sun (spider diagram)")
for lg in [30, 50, 70, 110, 140, 170, 200]:
    s_ = np.linspace(0, 25, 300); lr = np.radians(lg)
    Rr = np.sqrt(R0 ** 2 + s_ ** 2 - 2 * R0 * s_ * np.cos(lr))
    axs[1].plot(s_, (np.interp(Rr, R, Vm_) * R0 / np.maximum(Rr, .3) - V0_ADOPTED) * np.sin(lr), label=f"l={lg}°")
axs[1].set_xlabel("distance from Sun [kpc]"); axs[1].set_ylabel("V_LSR [km/s]"); axs[1].legend(fontsize=8, ncol=2)
axs[1].set_title("Kinematic distance relation (from the discovered V(R))")
save(fig, "velocity_field", "Velocity field and kinematic distances",
     "The line-of-sight velocity every point of the disc would have, as seen from the Sun, using the discovered rotation curve; and the velocity–distance relation along several longitudes. This is how a velocity in a spectrum becomes a position in the Galaxy.")

# ================================================================== E. PHYSICAL RELATIONSHIPS
sig_eff = np.sqrt((1 - stack("frac")) * stack("sig")[:, 0] ** 2 + stack("frac") * stack("sig")[:, 1] ** 2)
hg_pc = 0.7486 * h_all * 1e3
rho0 = sig_eff[:, None] ** 2 / (4 * np.pi * G_pc * hg_pc ** 2)
dlnV = np.gradient(np.log(V_all), np.log(R), axis=1)
kappa = np.sqrt(2) * V_all / R[None] * np.sqrt(np.clip(1 + dlnV, 0.05, None))     # km/s/kpc
Qgas = sig_eff[:, None] * (kappa / 1e3) / (np.pi * G_pc * SigHI * 1.36)
fig, ax = plt.subplots(1, 3, figsize=(19, 5.5))
band(ax[0], R, rho0, "C0", "ρ0 = σ²/(4πG h_g²)")
ax[0].axhline(0.1, color="k", ls=":", label="Oort limit ≈0.1 M⊙/pc³")
ax[0].set_yscale("log"); shade(ax[0]); ax[0].set_xlim(4, 30); ax[0].set_xlabel("R [kpc]"); ax[0].set_ylabel("M⊙/pc³"); ax[0].legend(fontsize=8)
ax[0].set_title("Mid-plane dynamical density from gas pressure")
band(ax[1], R, Qgas, "C3", "Toomre Q of the gas")
ax[1].axhline(1, color="k", ls="--", label="Q = 1 (unstable below)")
ax[1].set_yscale("log"); shade(ax[1]); ax[1].set_xlim(4, 30); ax[1].set_xlabel("R [kpc]"); ax[1].legend(); ax[1].set_title("Gravitational stability of the gas disc")
band(ax[2], R, kappa, "C2", "epicyclic frequency κ")
band(ax[2], R, V_all / R[None], "C1", "angular velocity Ω")
ax[2].set_yscale("log"); shade(ax[2]); ax[2].set_xlim(2, 30); ax[2].set_xlabel("R [kpc]"); ax[2].set_ylabel("km s⁻¹ kpc⁻¹"); ax[2].legend()
ax[2].set_title("Orbital frequencies (κ/Ω = √2 for a flat curve)")
save(fig, "dynamics", "Vertical gravity, stability and orbital frequencies",
     f"Left: total mid-plane density implied by the gas being held in a layer of thickness h against its velocity dispersion σ_eff={sig_eff.mean():.1f} km/s. Middle: Toomre Q of the gas from κ, σ and Σ. Right: angular and epicyclic frequencies derived from the rotation curve.")

# relationship matrix
qty = {"V [km/s]": V_all.mean(0), "Ω [km/s/kpc]": (V_all / R[None]).mean(0), "M(<R) [M⊙]": M_all.mean(0),
       "Σ_HI [M⊙/pc²]": SigHI.mean(0), "HWHM [pc]": (h_all * 0.8814e3).mean(0), "ρ0,dyn [M⊙/pc³]": rho0.mean(0)}
keys = list(qty); nq = len(keys); msk = sup & (R > 5)
fig, axs = plt.subplots(nq, nq, figsize=(17, 17))
slopes = {}
for i, ki in enumerate(keys):
    for j, kj in enumerate(keys):
        axx = axs[i, j]
        if i == j:
            axx.plot(R[msk], qty[ki][msk], "k"); axx.set_xlabel("R [kpc]", fontsize=8); axx.set_yscale("log")
        else:
            X_, Y_ = np.log10(qty[kj][msk]), np.log10(qty[ki][msk])
            sc = axx.scatter(10 ** X_, 10 ** Y_, c=R[msk], s=6, cmap="viridis"); axx.set_xscale("log"); axx.set_yscale("log")
            if np.ptp(X_) > 1e-3:
                k_, c_ = np.polyfit(X_, Y_, 1); r_ = np.corrcoef(X_, Y_)[0, 1]
                axx.text(.04, .86, f"∝ x^{k_:.2f}\nr={r_:+.2f}", transform=axx.transAxes, fontsize=8, bbox=dict(fc="w", alpha=.7, lw=0))
                slopes[f"{ki} vs {kj}"] = (float(k_), float(r_))
        if i == nq - 1 and i != j: axx.set_xlabel(kj, fontsize=8)
        if j == 0: axx.set_ylabel(ki, fontsize=8)
        axx.tick_params(labelsize=7)
fig.suptitle(f"Relationships between discovered quantities (R = 5–{Rhi:.0f} kpc; colour = R; power-law slope and correlation in each panel)", y=1.0)
save(fig, "relationship_matrix", "Relationship matrix: structure × mass × rotation",
     "Every pair of discovered quantities plotted against each other across the supported radii, with the best power-law slope and correlation coefficient. Strong couplings (e.g. thickness rising as dynamical density falls, h ∝ ρ0^−½ expected from vertical equilibrium; gas density falling as enclosed mass grows) show how mass, rotation and structure are linked.")
json.dump(slopes, open(os.path.join(C, "relationship_slopes.json"), "w"), indent=1)

# ================================================================== F. MODEL QUALITY & ROBUSTNESS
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
     "Sixteen sample spectra: data (black), model through the 14.7° beam (red), and the same model through an infinitely narrow beam (blue), i.e. the sharper structure a large telescope would resolve.")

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

fig, axs = plt.subplots(2, 3, figsize=(19, 10))
for k, r_ in enumerate(runs):
    lab = os.path.basename(run_files[k])[11:-4]
    axs[0, 0].plot(R, r_["V"], label=lab); axs[0, 1].plot(R, gauge_fix(r_["V"], R), label=lab)
    axs[0, 2].semilogy(R, r_["Sigma"] / r_["Sigma"][iR0], label=lab); axs[1, 0].semilogy(R, r_["h"] * 0.8814e3, label=lab)
    L_ = r_["loss"]; axs[1, 1].semilogy(np.convolve(L_, np.ones(50) / 50, "valid"), label=lab)
for a_, t_ in zip(axs.ravel(), ["raw learned V(R): solid-body offsets differ", "after fixing Ω0 (Sgr A*): curves agree", "Σ(R)/Σ(R0)", "HWHM [pc]", "training loss (warp on 35%, arms 50%)"]):
    a_.set_title(t_, fontsize=10); a_.legend(fontsize=8)
for a_ in [axs[0, 0], axs[0, 1], axs[0, 2], axs[1, 0]]: shade(a_); a_.set_xlim(0, 30); a_.set_xlabel("R [kpc]")
sc_names = ["z_sun [pc]", "σ narrow", "σ broad", "broad frac", "A=Ts/Tsys", "Tsys [K]"]
vals = np.array([[r_["zsun"] * 1e3, r_["sig"][0], r_["sig"][1], r_["frac"], r_["A"], Tsys_k[k]] for k, r_ in enumerate(runs)])
axs[1, 2].axis("off")
tab = axs[1, 2].table(cellText=[[f"{x:.2f}" for x in row] for row in vals.T], rowLabels=sc_names,
                      colLabels=[os.path.basename(f)[11:-4] for f in run_files], loc="center")
tab.scale(1, 1.6); axs[1, 2].set_title("Scalar parameters per bootstrap fit")
save(fig, "ensemble", "Bootstrap ensemble: what is robust",
     "Four independent fits (full data + 3 bootstrap resamples). The raw V(R) curves differ by solid-body rotation, which HI cannot measure; once Ω0 is fixed they coincide. Spread elsewhere gives the error bars used throughout.")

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
     "The learned Galaxy rendered as a perfect telescope would see it (top) and through the 14.7° beam (bottom). Southern longitudes (pale) were never observed and are the network's extrapolation from symmetry.")

# ---- rotation-curve tests (written by diag_profile.py; optional, ~1 h of refits)
D = os.path.join(HERE, "diag")
tests = [("free_long", "free curve (control)", "C0"), ("flat_long", "flat 236 km/s", "C3"),
         ("free_lops", "free + lopsided disc allowed", "C0"), ("flat_lops", "flat + lopsided disc allowed", "C3"),
         ("free_sun2", "free + Sun's motion fitted", "C0"), ("flat_sun2", "flat + Sun's motion fitted", "C3"),
         ("lit", "literature −1.7 km/s/kpc (shorter refit)", "C2"), ("rising", "straight rise +12 km/s/kpc (shorter refit)", "C1")]
tests = [(k, n, c) for k, n, c in tests if os.path.exists(os.path.join(D, f"profile_{k}.json"))]
if len(tests) >= 2:
    J = {k: json.load(open(os.path.join(D, f"profile_{k}.json"))) for k, _, _ in tests}
    regs = [("inner_terminal (l20-90,|b|<15,v>+20)", "inner Galaxy\nterminal velocities\n(R<R0)"),
            ("inner_forbidden (l20-90,|b|<15,v<-20)", "first quadrant\nfar side, v<−20\n(R>R0)"),
            ("outer (l90-215,|b|<15,v<-20)", "outer Galaxy\nl 90–215°, v<−20\n(R>R0)"),
            ("all", "all data")]
    fig, ax = plt.subplots(1, 2, figsize=(19, 6.5), gridspec_kw=dict(width_ratios=[1, 1.5]))
    for k, n, c in tests:
        ls = "-" if "free" in k else ("--" if k.startswith("flat") else ":")
        ax[0].plot(J[k]["R"], J[k]["V_gauge"], ls, color=c, lw=1.8, label=n,
                   alpha=1 if ("lops" in k or k in ("lit", "rising")) else .5)
    ax[0].axvline(R0, color="k", lw=.6); ax[0].set_xlabel("R [kpc]"); ax[0].set_ylabel("V [km/s] (V0 = 236)")
    ax[0].set_title("Rotation curves tested (all other model parts refitted)"); ax[0].legend(fontsize=8)
    w = 0.8 / len(tests); x0 = np.arange(len(regs))
    for j, (k, n, c) in enumerate(tests):
        vals = [J[k]["end"][r] for r, _ in regs]
        hatch = "//" if "lops" in k else ("xx" if "sun" in k else None)
        ax[1].bar(x0 + (j - len(tests) / 2 + .5) * w, vals, w, color=c, alpha=.85 if "free" not in k else .6,
                  hatch=hatch, edgecolor="w", label=n)
    ax[1].set_xticks(x0); ax[1].set_xticklabels([r[1] for r in regs], fontsize=9)
    ax[1].set_ylabel("fit loss (lower = better)"); ax[1].legend(fontsize=7, ncol=2)
    ax[1].set_title("Where each rotation curve fits or fails")
    save(fig, "rotation_curve_tests", "Is the rising rotation curve real? Profile-likelihood tests",
         "The network was restarted with its rotation curve held fixed (flat, literature, straight rise) or left free, and every other part refitted. "
         "Variants also allowed a lopsided outer disc or fitted the Sun's own motion (found to be within 2 km/s of the classic value, so your LSR velocities are sound). "
         "Inside the solar circle a flat curve fits the terminal velocities as well as the network's curve, and the straight rise is strongly rejected there. "
         "The preference for a rise comes only from gas beyond the solar circle, mainly the far side of the first quadrant, and shrinks by more than half when the outer disc may be lopsided. "
         "This is the known degeneracy of HI-only outer rotation curves: without independent distances, a rising curve and a lopsided or elliptical outer disc look alike to a 15° beam.")

# ---- stacked spectra (stacked_spectra.py, V1.3): NMR-style waterfalls of position in the Galaxy against HI power,
# 2D and 3D. Also writes figures/stacked/ (PNG + SVG, CSV, interactive 3D HTML, animation GIF).
# Map 1 vs map 2: env STACK_COMPARE = another pipeline folder; by default a map-2 analysis under analyses/ if present.
import shutil
import stacked_spectra
_cmp = os.environ.get("STACK_COMPARE") or next(iter(sorted(glob.glob(os.path.join(HERE, "analyses", "LRO-H1_map2_*")))), None)
_items, _extra = stacked_spectra.make_standard_set(HERE, compare_root=_cmp)
for _it in _items:
    _fn = f"{len(INDEX) + 1:02d}_{_it['name']}.png"
    shutil.copyfile(_it["png"], os.path.join(GAL, _fn))
    INDEX.append(dict(file=_fn, title=_it["title"], caption=_it["caption"])); print("  saved", _fn)

json.dump(INDEX, open(os.path.join(GAL, "index.json"), "w"), indent=1, ensure_ascii=False)
print(f"{len(INDEX)} figures written to {GAL}")
