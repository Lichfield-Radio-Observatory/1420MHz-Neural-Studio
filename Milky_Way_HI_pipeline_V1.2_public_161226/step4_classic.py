# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.2_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 4: classic (non-neural) analyses on the stacked pixels.

 a) integrated emission W(b): test the plane-parallel slab law  W = W_perp / sin|b|
 b) intensity calibration T/Tsys -> K using the slab constant from the literature
    (Dickey & Lockman 1990: N_HI sin|b| ~ 3e20 cm^-2 per hemisphere at |b|>15)
 c) raw terminal velocities v_t(l) on plane crossings (beam-smeared; corrected later by the model)
 d) composite l-v diagram for |b|<12 deg
"""
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
p = np.load(os.path.join(HERE, "cache", "pix.npz"))
v, T, l, b, noise, n = p["v"], p["T"], p["l"], p["b"], p["noise"], p["n"]
dv = v[1] - v[0]
Tz = np.nan_to_num(T)
lineband = np.abs(v) < 150
W = Tz[:, lineband].sum(1) * dv               # Tsys*km/s
eW = noise * np.sqrt(lineband.sum()) * dv
out = {}

# ---------- a) cosecant law
hi = (np.abs(b) > 15) & (n >= 5)
sb = np.sin(np.radians(np.abs(b)))
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
for sgn, c, lab in [(1, 'C0', 'north b>0'), (-1, 'C3', 'south b<0')]:
    m = hi & (np.sign(b) == sgn)
    ax[0].plot(1 / sb[m], W[m], '.', ms=2, color=c, alpha=.5, label=lab)
    # law fit W = A csc|b| + B
    A, cv = np.polyfit(1 / sb[m], W[m], 1, cov=True)
    out[f"csc_fit_{'N' if sgn>0 else 'S'}"] = dict(slope=float(A[0]), slope_err=float(np.sqrt(cv[0, 0])),
                                                   intercept=float(A[1]))
    xx = np.linspace(1, 4, 10); ax[0].plot(xx, np.polyval(A, xx), c + '-')
# power-law exponent test:  W ∝ (sin|b|)^-k  (slab => k = 1)
m = hi
k, lnA = np.polyfit(np.log(sb[m]), np.log(np.clip(W[m], 1e-3, None)), 1)
out["W_vs_sinb_powerlaw_exponent"] = float(-k)
ax[0].set_xlabel("csc|b|"); ax[0].set_ylabel("W  [Tsys km/s]"); ax[0].legend()
ax[0].set_title(f"Plane-parallel slab law: W ∝ csc|b|  (fitted exponent {-k:.2f})")
# b) calibration
Wperp = np.mean([out["csc_fit_N"]["slope"], out["csc_fit_S"]["slope"]])   # Tsys km/s
N_DL = 3.0e20      # cm^-2, Dickey & Lockman (1990) half-layer column N sin|b|
Wperp_K = N_DL / 1.823e18                 # K km/s
Tsys = Wperp_K / Wperp
out["Wperp_Tsys_kms"] = float(Wperp); out["Tsys_K_implied"] = float(Tsys)
print("slab constant W sin|b| =", Wperp, "Tsys km/s  -> implied Tsys", Tsys, "K")

# ---------- c) raw terminal velocity: plane-crossing pixels, quadrant I
def term_vel(spec, nz, thresh):
    """highest velocity where the (smoothed) spectrum exceeds thresh, refined by interpolation."""
    s = np.convolve(np.nan_to_num(spec), np.ones(3) / 3, 'same')
    above = np.where((s > thresh) & (v > -20) & (v < 160))[0]
    if len(above) == 0:
        return np.nan
    j = above.max()
    if j + 1 >= len(v):
        return np.nan
    return v[j] + (s[j] - thresh) / (s[j] - s[j + 1]) * dv

q1 = (l > 12) & (l < 88) & (np.abs(b) < 4) & (n >= 5)
vt_raw = np.array([term_vel(Tz[i], noise[i], max(5 * noise[i], 0.02)) for i in np.where(q1)[0]])
lq = l[q1]
R0, V0 = 8.2, 233.0
ok = np.isfinite(vt_raw)
Rt = R0 * np.sin(np.radians(lq[ok])); Vt = vt_raw[ok] + V0 * np.sin(np.radians(lq[ok]))
out["raw_tangent"] = dict(l=lq[ok].tolist(), vt=vt_raw[ok].tolist(), R=Rt.tolist(), V=Vt.tolist())
ax[1].plot(lq[ok], vt_raw[ok], 'o', ms=3)
ll = np.linspace(10, 90, 100); ax[1].plot(ll, V0 * (1 - np.sin(np.radians(ll))), 'k--', label="flat V=233: V0(1-sin l)")
ax[1].set_xlabel("l [deg]"); ax[1].set_ylabel("v_t raw [km/s]"); ax[1].legend()
ax[1].set_title("Raw terminal velocities (beam-smeared, 14.7° beam)")
ax[2].plot(Rt, Vt, 'o', ms=3)
ax[2].set_xlabel("R = R0 sin l [kpc]"); ax[2].set_ylabel("V = v_t + V0 sin l [km/s]"); ax[2].set_ylim(150, 300)
ax[2].set_title("Raw tangent-point rotation curve")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "classic_csc_terminal.png"), dpi=95)

# ---------- d) composite l-v diagram
fig, ax = plt.subplots(figsize=(15, 6))
lowb = (np.abs(b) < 12) & (n >= 3)
lb = np.arange(0, 361, 2.0); img = np.full((len(lb) - 1, len(v)), np.nan)
for i in range(len(lb) - 1):
    m = lowb & (l >= lb[i]) & (l < lb[i + 1])
    if m.sum():
        wgt = np.exp(-0.5 * (b[m] / 4) ** 2)[:, None]
        img[i] = (Tz[m] * wgt).sum(0) / wgt.sum()
im = ax.imshow((img * Tsys).T, origin="lower", aspect="auto", extent=[0, 360, v[0], v[-1]], cmap="inferno",
               vmin=0, vmax=np.nanpercentile(img * Tsys, 99.5))
ax.set_xlim(360, 0); ax.set_xlabel("Galactic longitude l [deg]"); ax.set_ylabel("V_LSR [km/s]")
for lab_, x_ in [("Cygnus", 80), ("Perseus arm (l≈130)", 130), ("anticentre", 180), ("inner Galaxy", 40)]:
    ax.text(x_, 170, lab_, color="w", ha="center", fontsize=9)
ll = np.linspace(1, 89, 200); ax.plot(ll, V0 * (1 - np.sin(np.radians(ll))), 'c--', lw=1, label="flat-curve terminal velocity")
ax.legend(loc="lower left")
plt.colorbar(im, ax=ax, label="T_B [K] (beam-averaged, calibrated via csc law)")
ax.set_title("LRO-H1 longitude-velocity diagram, |b|<12°, Gaussian-weighted to b=0")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "lv_diagram.png"), dpi=95)
json.dump(out, open(os.path.join(HERE, "cache", "classic.json"), "w"), indent=1)
print({k: v_ for k, v_ in out.items() if k != "raw_tangent"})
