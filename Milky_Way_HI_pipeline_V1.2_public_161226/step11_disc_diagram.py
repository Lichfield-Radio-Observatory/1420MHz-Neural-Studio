# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.2_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 11: annotated face-on diagram of the Milky Way disc.

Arms are taken from the data themselves: emission ridges in the longitude-velocity
diagram near the plane are converted to positions with kinematic distances.
Everything else (rotation, mass, gas disc, flare, warp, instrument) comes from
cache/laws.json, the neural-model fits and the pipeline caches.

Writes figures/milky_way_disc.png (and report/img/ copy if report/ exists).
Usage: python step11_disc_diagram.py
"""
import os, json, glob, shutil
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.patches import Wedge, Polygon, FancyArrowPatch, Circle
import matplotlib.patheffects as pe
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

from galaxy_model import gauge_fix, R0, V0_ADOPTED, HERE, BEAM_FWHM

C = os.path.join(HERE, "cache")
OUT = os.path.join(HERE, "figures", "milky_way_disc.png")
G = 4.30091e-6  # kpc (km/s)^2 / Msun

# ------------------------------------------------------------------ inputs
p = np.load(os.path.join(C, "pix.npz"))
v, T, l, b = p["v"], p["T"], p["l"], p["b"]
pred = np.load(os.path.join(C, "pred_all_seed0.npy"))
L = json.load(open(os.path.join(C, "laws.json")))
classic = json.load(open(os.path.join(C, "classic.json")))
val = json.load(open(os.path.join(C, "validation.json")))
DECS = sorted(set(np.round(np.load(os.path.join(C, "pix.npz"))["dec"], 2)))
GST = json.load(open(os.path.join(C, "grid_stats.json"))) if os.path.exists(os.path.join(C, "grid_stats.json")) else {}
rfi = json.load(open(os.path.join(C, "rfi_stats.json"))) if os.path.exists(os.path.join(C, "rfi_stats.json")) else {}
runs = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(C, "galaxy_nn_seed*.npz")))]
Rg = runs[0]["R"]
Vnet = gauge_fix(np.array([r["V"] for r in runs]), Rg).mean(0)
iR0 = int(np.argmin(np.abs(Rg - R0)))
V0 = V0_ADOPTED
Rlo, Rhi = L["R_supported"]

# ------------------------------------------------------------------ longitude-velocity ridges (the arms)
lb = np.arange(30, 220, 2.0)
LV = np.full((len(lb), len(v)), np.nan); LVm = LV.copy(); cov = np.zeros(len(lb), bool)
for k, ll in enumerate(lb):
    m = (np.abs(((l - ll + 180) % 360) - 180) < 2) & (np.abs(b) < 6)
    if m.sum() == 0:
        continue
    w = np.exp(-0.5 * (b[m] / 3) ** 2)
    LV[k] = (T[m] * w[:, None]).sum(0) / w.sum(); LVm[k] = (pred[m] * w[:, None]).sum(0) / w.sum()
    cov[k] = np.abs(b[m]).min() < 2.5


def ridge(lmin, lmax, vmin, vmax):
    pts = []
    for k, ll in enumerate(lb):
        if not (lmin <= ll <= lmax) or np.isnan(LV[k, 0]):
            continue
        sp = gaussian_filter1d(LV[k], 1.5)
        i, _ = find_peaks(sp, prominence=0.004)
        i = [j for j in i if vmin <= v[j] <= vmax]
        if i:
            j = max(i, key=lambda j: sp[j]); pts.append((ll, v[j]))
    return np.array(pts)


def locate(ll, vv, curve):
    """Kinematic position (model frame: Sun at +X, l=90 towards +Y) of gas beyond the solar circle."""
    s = np.linspace(0.05, 30, 3000); lr = np.radians(ll)
    X = R0 - s * np.cos(lr); Y = s * np.sin(lr); R = np.hypot(X, Y)
    Vc = np.full_like(R, V0) if curve == "flat" else np.interp(R, Rg, Vnet)
    vl = (Vc * R0 / R - V0) * np.sin(lr)
    ok = R > R0
    d = np.abs(vl - vv); d[~ok] = 1e9
    i = int(np.argmin(d))
    return X[i], Y[i], R[i], s[i]


outer = ridge(34, 90, -110, -30)          # far side of quadrant I
pers = ridge(116, 130, -80, -30)          # quadrant II
arms = {}
for name, pts in (("outer", outer), ("perseus", pers)):
    arms[name] = {c: np.array([locate(a, bb, c) for a, bb in pts]) for c in ("flat", "net")}
    arms[name]["lv"] = pts

# tangent-point excess (Sagittarius arm): model residual just below the terminal velocity
tan_ex = []
for k, ll in enumerate(lb):
    if 36 <= ll <= 86 and not np.isnan(LV[k, 0]):
        vt = V0 * (1 - np.sin(np.radians(ll)))
        m = (v > 15) & (v < vt + 25)
        tan_ex.append((ll, np.nanmean((LV - LVm)[k, m])))
tan_ex = np.array(tan_ex)
sg = tan_ex[tan_ex[:, 1] > 0.5 * tan_ex[:, 1].max()]
sag_l = (sg[:, 0].min(), sg[:, 0].max())

# ------------------------------------------------------------------ numbers for the panels
mA, eA = L["Oort_A"]; mB, eB = L["Oort_B"]
Mr0, eMr0 = L["M_enc_R0"]; Mmax, eMmax = L["M_enc_Rmax"]
M_flat = V0 ** 2 * Rhi / G
Mgas = L["M_atomic_gas_within_Rmax_incl_He"][0]
Mbar = L["mass_model"]["bulge_fixed"][0] + L["mass_model"]["baryons_plus_NFW"]["Mdisc"] + Mgas
dm_lo = 1 - 0.6e11 / M_flat   # same baryon budget as the report (stars + gas ~0.6e11)
dm_hi = L["DM_fraction_within_Rmax"]
pw = next(x for x in L["rotation_curve_laws"] if x["name"] == "power law")
fl = L["flaring_laws"][0]; sd = L["surface_density_laws"][0]; rho = L["rho0_laws"][0]
wl = L["warp_law"]; sn, sb, fr = L["sigma_narrow_broad_frac"]
rot_rank = [x["name"] for x in sorted(L["rotation_curve_laws"], key=lambda x: x["bic"])]
kep = next(x for x in L["rotation_curve_laws"] if x["name"] == "Keplerian")
dbic_kep = kep["bic"] - min(x["bic"] for x in L["rotation_curve_laws"])
r2 = val.get("R2", val.get("r2", 0.86)) if isinstance(val, dict) else 0.86

# ------------------------------------------------------------------ drawing frame
# view from the north Galactic pole: GC at origin, Sun at bottom, rotation clockwise,
# l = 90 to the left. Model frame (X,Y) -> plot (x,y) = (-Y, -X).
def P(X, Y):
    return -np.asarray(Y), -np.asarray(X)


BG = "#070b16"; FG = "#e8ecf4"; MUTED = "#9aa6bd"; ARM = "#ffb347"; ARM2 = "#ff7a59"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": FG, "axes.labelcolor": FG,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#3a4560"})
glow = [pe.withStroke(linewidth=3, foreground=BG)]

fig = plt.figure(figsize=(22, 14), facecolor=BG)
ax = fig.add_axes([0.255, 0.06, 0.49, 0.86], facecolor=BG)

# background: neural-model HI surface density (face-on), calibrated to Msun/pc^2
xs = runs[0]["xs"]; XX, YY = np.meshgrid(xs, xs, indexing="ij")
face = np.mean([r["face"] / r["Sigma"][iR0] for r in runs], 0) * L["Sigma_HI_R0_Msun_pc2"]
RR = np.hypot(XX, YY)
face = np.where(RR < 24, face, 1.0)
cm = LinearSegmentedColormap.from_list("hi", ["#070b16", "#10234a", "#1f4f8f", "#3d8bd0", "#9fd3f5", "#ffffff"])
px, py = P(XX, YY)
im = ax.pcolormesh(px, py, face, cmap=cm, norm=LogNorm(1.0, 15), shading="gouraud", rasterized=True, zorder=0)
clip = Circle((0, 0), 22.5, transform=ax.transData); im.set_clip_path(clip)



# stellar bulge glow (literature bulge, fixed in the mass model)
for r_, a_ in ((2.2, .10), (1.4, .16), (0.8, .25), (0.4, .4)):
    ax.add_patch(Circle((0, 0), r_, color="#ffd9a0", alpha=a_, lw=0, zorder=1))

th = np.linspace(0, 2 * np.pi, 400)
def ring(r, **kw):
    ax.plot(r * np.cos(th), r * np.sin(th), **kw)

# supported annulus
ax.fill(np.r_[Rhi * np.cos(th), Rlo * np.cos(th[::-1])], np.r_[Rhi * np.sin(th), Rlo * np.sin(th[::-1])],
        color="#7fffd4", alpha=0.035, lw=0, zorder=1)
ring(Rlo, color="#7fffd4", lw=0.8, ls=(0, (2, 3)), alpha=.7, zorder=2)
ring(Rhi, color="#7fffd4", lw=0.8, ls=(0, (2, 3)), alpha=.7, zorder=2)
ring(R0, color="#ffe680", lw=0.8, ls=":", alpha=.8, zorder=2)
Rtan = R0 * np.sin(np.radians(32))
ring(Rtan, color="#c792ea", lw=0.8, ls="--", alpha=.7, zorder=2)

# radius ticks
for rr in (5, 10, 15, 20):
    ax.text(rr * np.cos(np.radians(-35)), rr * np.sin(np.radians(-35)), f"{rr} kpc", color=MUTED, fontsize=8,
            ha="center", va="center", rotation=0, zorder=3)
    if rr not in (int(Rhi),):
        ring(rr, color="white", lw=0.3, alpha=.12, zorder=1)

# observed lines of sight (plane coverage within 2.5 deg of b = 0)
SX, SY = P(R0, 0)
segs = []
cur = None
for ll, c in zip(lb, cov):
    if c and cur is None: cur = [ll, ll]
    elif c: cur[1] = ll
    elif cur is not None: segs.append(cur); cur = None
if cur: segs.append(cur)
for l1, l2 in segs:
    # plot-frame angle of direction l: model dir (-cos l, sin l) -> plot (-sin l, cos l)
    a1 = np.degrees(np.arctan2(np.cos(np.radians(l1 - 1)), -np.sin(np.radians(l1 - 1))))
    a2 = np.degrees(np.arctan2(np.cos(np.radians(l2 + 1)), -np.sin(np.radians(l2 + 1))))
    wd = ax.add_patch(Wedge((SX, SY), 30, min(a1, a2), max(a1, a2), color="#ffe680", alpha=0.07, lw=0, zorder=1))
    wd.set_clip_path(Circle((0, 0), 22.5, transform=ax.transData))
for lg in (0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330):
    lr = np.radians(lg); d = 25
    x2, y2 = P(R0 - d * np.cos(lr), d * np.sin(lr))
    ax.plot([SX, x2], [SY, y2], color="white", lw=0.35, alpha=0.18, zorder=1)
    rr = 22.6
    # where the ray meets radius 22.6 kpc from GC
    s_ = R0 * np.cos(lr) + np.sqrt(rr ** 2 - (R0 * np.sin(lr)) ** 2)
    tx, ty = P(R0 - s_ * np.cos(lr), s_ * np.sin(lr))
    ax.text(tx, ty, f"l = {lg}°", color=MUTED, fontsize=8, ha="center", va="center", zorder=3)

# bar (literature, not observed)
bl, ba = 5.0, np.radians(27)
cx, cy = np.cos(ba), np.sin(ba)
bar_model = np.array([[-bl * cx, bl * sy_] for sy_ in [0]])
corners = []
for sx_, sy_ in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
    # long axis: near end in quadrant I (towards +Y, i.e. towards the Sun side and l > 0)
    X_ = sx_ * bl * np.cos(ba) + sy_ * 0.9 * (-np.sin(ba))
    Y_ = sx_ * bl * np.sin(ba) + sy_ * 0.9 * np.cos(ba)
    corners.append(P(X_, Y_))
ax.add_patch(Polygon(corners, closed=True, fill=False, ec="#ffd9a0", lw=1.1, ls="--", alpha=.8, zorder=3))
ax.text(5.6, -3.4, "Galactic bar\n(literature outline,\nnot in your data)", color="#ffd9a0", fontsize=8.5,
        ha="center", va="center", style="italic", zorder=4, path_effects=glow)

# warp from the neural model (contours of mid-plane height)
warp = np.mean([r["warp"] for r in runs], 0) * 1e3
warp = np.where((RR > R0) & (RR < Rhi + 1), warp, np.nan)
cs = ax.contour(px, py, warp, levels=[-600, -300, 300, 600], colors=["#5ec8ff", "#5ec8ff", "#ff6b9a", "#ff6b9a"],
                linewidths=[1.2, .8, .8, 1.2], linestyles="-", alpha=.85, zorder=4)
ax.clabel(cs, fmt=lambda x: f"{x:+.0f} pc", fontsize=8, colors=FG)
# line of nodes: where the fitted law crosses zero
phn = np.radians(wl["phi_node_deg"])
for sgn in (1, -1):
    X_ = sgn * 23 * np.cos(phn); Y_ = sgn * 23 * np.sin(phn)
    ax.plot(*zip(P(0, 0), P(X_, Y_)), color="#bfa6ff", lw=1.0, ls=(0, (6, 3)), alpha=.75, zorder=3)
ax.text(*P(21.0 * np.cos(phn) + 0.0, 21.0 * np.sin(phn) + 1.4), "warp line of nodes", color="#bfa6ff",
        fontsize=8.5, ha="center", va="center", rotation=0, zorder=4, path_effects=glow)
ax.text(15.5, -3.0, "warp: disc bends\nSOUTH on this side", color="#5ec8ff", fontsize=9.5, weight="bold",
        ha="center", zorder=5, path_effects=glow)
ax.text(-3.0, -21.0, "warp: disc bends NORTH on this side", color="#ff6b9a", fontsize=9.5, weight="bold",
        ha="center", zorder=5, path_effects=glow)

# arms (data ridges, flat curve = solid ribbon; network curve = thin dashed)
def draw_arm(key, label, lab_xy, col):
    A = arms[key]
    xf, yf = P(A["flat"][:, 0], A["flat"][:, 1])
    xn, yn = P(A["net"][:, 0], A["net"][:, 1])
    for lw_, al in ((16, .10), (9, .18), (4.5, .55)):
        ax.plot(xf, yf, color=col, lw=lw_, alpha=al, solid_capstyle="round", zorder=6)
    ax.plot(xf, yf, color="white", lw=1.0, alpha=.9, zorder=7)
    ax.annotate(label, xy=(xf[len(xf) // 2], yf[len(yf) // 2]), xytext=lab_xy, color=col, fontsize=10.5,
                weight="bold", ha="center", va="center", zorder=8, path_effects=glow,
                arrowprops=dict(arrowstyle="-", color=col, lw=.8, alpha=.8))


o = arms["outer"]; pp = arms["perseus"]
Ro_f = np.median(o["flat"][:, 2]); Ro_n = np.median(o["net"][:, 2])
draw_arm("outer", f"OUTER ARM\nfar side of quadrant I\n"
         f"l = {outer[0,0]:.0f}–{outer[-1,0]:.0f}°,  v = {outer[0,1]:.0f} → {outer[-1,1]:.0f} km/s\n"
         f"R ≈ {Ro_f:.1f} kpc from the Galactic centre",
         (-15.5, 13.0), ARM)
dP_f = np.median(pp["flat"][:, 3]); dP_n = np.median(pp["net"][:, 3])
draw_arm("perseus", f"PERSEUS ARM\nl = {pers[0,0]:.0f}–{pers[-1,0]:.0f}°,  v ≈ {np.median(pers[:,1]):.0f} km/s\n"
         f"kinematic distance ≈ {dP_f:.1f} kpc\n(parallaxes give ≈2 kpc: the arm\nstreams, so velocity overestimates it)",
         (-16.0, -15.5), ARM2)

# Sagittarius tangent
lm = np.radians(np.mean(sag_l)); dtan = R0 * np.cos(lm)
tx, ty = P(R0 - dtan * np.cos(lm), dtan * np.sin(lm))
for lg in sag_l:
    lr = np.radians(lg); dd = R0 * np.cos(lr) * 1.12
    ax.plot(*zip((SX, SY), P(R0 - dd * np.cos(lr), dd * np.sin(lr))), color="#7dffb0", lw=1.0, alpha=.7, zorder=5)
ax.scatter([tx], [ty], s=260, color="#7dffb0", alpha=.35, zorder=6, lw=0)
ax.scatter([tx], [ty], s=40, color="#7dffb0", zorder=7, ec="white", lw=.6)
ax.annotate(f"SAGITTARIUS ARM TANGENT\nextra gas at the terminal velocity\nl ≈ {sag_l[0]:.0f}–{sag_l[1]:.0f}°  →  R ≈ {R0*np.sin(lm):.1f} kpc",
            xy=(tx, ty), xytext=(-16.5, -2.0), color="#7dffb0", fontsize=10, weight="bold", ha="center",
            zorder=8, path_effects=glow, arrowprops=dict(arrowstyle="-", color="#7dffb0", lw=.8))

# local arm
ax.add_patch(Circle((SX, SY), 1.5, color="#ffe680", alpha=.16, lw=0, zorder=5))
ax.annotate("LOCAL (ORION) ARM\nbright gas at ≈0 km/s in every\ndirection; extra local HI in the model",
            xy=(SX + 1.0, SY - 1.0), xytext=(9.0, -13.8), color="#ffe680", fontsize=9.5, weight="bold", ha="center",
            zorder=8, path_effects=glow, arrowprops=dict(arrowstyle="-", color="#ffe680", lw=.8))

# Sun, GC, rotation
ax.scatter([SX], [SY], marker="*", s=420, color="#ffe680", ec="black", lw=.8, zorder=9)
ax.text(SX + 1.0, SY + 0.2, f"Sun\nR₀ = {R0} kpc\nV₀ = {V0:.0f} ± 5 km/s\nz☉ = {L['z_sun_pc'][0]:+.0f} ± {L['z_sun_pc'][1]:.0f} pc",
        color="#ffe680", fontsize=9.5, ha="left", va="center", zorder=9, path_effects=glow)
ax.scatter([0], [0], marker="+", s=160, color="white", zorder=9)
ax.text(0.5, 0.6, "Sgr A*", color=FG, fontsize=9, zorder=9, path_effects=glow)
for ang in (70, 50, 30):
    a1, a2 = np.radians(ang), np.radians(ang - 14)
    r_ = 16.0
    ax.add_patch(FancyArrowPatch((r_ * np.cos(a1), r_ * np.sin(a1)), (r_ * np.cos(a2), r_ * np.sin(a2)),
                                 connectionstyle=f"arc3,rad=-0.12", arrowstyle="-|>,head_length=7,head_width=4",
                                 color="white", alpha=.55, lw=1.2, zorder=4))
ax.text(*(17.6 * np.array([np.cos(np.radians(50)), np.sin(np.radians(50))])), "Galactic rotation\n(clockwise)",
        color=MUTED, fontsize=8, ha="center", va="center", zorder=4)

# circle labels
def rlabel(r, txt, ang, col):
    ax.text(r * np.cos(np.radians(ang)), r * np.sin(np.radians(ang)), txt, color=col, fontsize=8.5, ha="center",
            va="center", rotation=ang - 90, rotation_mode="anchor", zorder=4, path_effects=glow)
rlabel(Rhi + 0.45, f"edge of constrained disc  R = {Rhi:.1f} kpc  ·  M(<R) = {M_flat/1e10:.0f}–{Mmax/1e10:.0f}×10¹⁰ M⊙  ·  {dm_lo*100:.0f}–{dm_hi*100:.0f}% unseen", 78, "#7fffd4")
rlabel(R0 + 0.4, f"solar circle · M(<R₀) = {Mr0/1e10:.1f}×10¹⁰ M⊙", 62, "#ffe680")
rlabel(Rlo + 0.35, f"R = {Rlo:.1f} kpc", 125, "#7fffd4")
rlabel(Rtan - 0.45, f"tangent pts from l = 32°", 128, "#c792ea")

ax.set_xlim(-24, 24); ax.set_ylim(-24, 24); ax.set_aspect("equal")
ax.set_xlabel("kpc", fontsize=9); ax.tick_params(labelsize=8)
for s_ in ax.spines.values(): s_.set_visible(False)
ax.set_title("The Milky Way disc as seen by the Ptarmigan Array (LRO-H1)\nviewed from the north Galactic pole",
             fontsize=17, weight="bold", color=FG, pad=10)
cb = fig.colorbar(im, cax=fig.add_axes([0.32, 0.045, 0.36, 0.009]), orientation="horizontal")
cb.set_label("HI surface density from the neural model  [M⊙ pc⁻²]", fontsize=9, color=MUTED)
cb.ax.tick_params(labelsize=8, colors=MUTED)

# ------------------------------------------------------------------ side panels
def panel(x, y, w, h, title, lines, col):
    a = fig.add_axes([x, y, w, h], facecolor="#0e1526"); a.set_xticks([]); a.set_yticks([])
    for s_ in a.spines.values(): s_.set_edgecolor(col); s_.set_alpha(.6)
    a.text(0.04, 0.95, title, color=col, fontsize=12, weight="bold", va="top", transform=a.transAxes)
    yy = 0.95 - 0.115 * (6.2 / max(h * 30, 1e-3)) * 0 - 0.12
    step = 0.80 / max(len(lines), 1)
    for ln in lines:
        k, val_ = ln
        a.text(0.04, yy, k, color=MUTED, fontsize=9, va="top", transform=a.transAxes)
        a.text(0.96, yy, val_, color=FG, fontsize=9.5, va="top", ha="right", weight="bold", transform=a.transAxes)
        yy -= step
    return a

LX, RX, PW = 0.015, 0.758, 0.225
panel(LX, 0.665, PW, 0.27, "ROTATION", [
    ("Circular speed at the Sun", f"{V0:.0f} ± 5 km/s"),
    ("  (absolute scale from Sgr A*;", f"HI alone: {L['V0_if_flat']:.0f})"),
    ("Best law (BIC)", f"{rot_rank[0]}"),
    ("Power law V₀(R/R₀)^α", f"α = {pw['params'][1]:.2f} ± {pw['perr'][1]:.2f}"),
    ("Keplerian decline", f"rejected, ΔBIC {dbic_kep:.0f}"),
    ("Oort A (gauge-free)", f"{mA:.1f} ± {eA:.1f} km/s/kpc"),
    ("  literature", "15.3 ± 0.4"),
    ("Oort B", f"{mB:.1f} ± {eB:.1f} km/s/kpc"),
    ("Slope at the Sun dV/dR", f"{L['dVdR_R0'][0]:+.1f} km/s/kpc"),
    ("Solar orbit", f"{L['solar_orbit_period_Myr']:.0f} Myr"),
], "#ffe680")
panel(LX, 0.365, PW, 0.28, "MASS", [
    ("Inside the solar circle", f"{Mr0/1e10:.1f} ± {eMr0/1e10:.1f} ×10¹⁰ M⊙"),
    (f"Inside {Rhi:.0f} kpc (flat – network)", f"{M_flat/1e10:.0f}–{Mmax/1e10:.0f} ×10¹⁰ M⊙"),
    ("Unseen (dark) fraction", f"{dm_lo*100:.0f}–{dm_hi*100:.0f}%"),
    ("Bulge (fixed, literature)", f"{L['mass_model']['bulge_fixed'][0]/1e10:.1f} ×10¹⁰ M⊙"),
    ("Stellar disc (+NFW fit)", f"{L['mass_model']['baryons_plus_NFW']['Mdisc']/1e10:.1f} ×10¹⁰ M⊙"),
    ("Disc scale length (fixed)", f"{L['mass_model']['disc_scale_length_fixed']} kpc"),
    ("NFW halo scale radius", f"{L['mass_model']['baryons_plus_NFW']['rs']:.0f} kpc"),
    ("χ² baryons only → + halo", f"{L['mass_model']['baryons_only']['chi2']:.0f} → {L['mass_model']['baryons_plus_NFW']['chi2']:.0f}"),
    ("Atomic gas (incl. He)", f"{Mgas/1e9:.1f} ×10⁹ M⊙"),
    ("Local dynamical density ρ₀", f"{L['rho0_dyn_R0_Msun_pc3'][0]:.3f} M⊙/pc³"),
    ("  ρ₀ scale length", f"{rho['params'][1]:.1f} kpc"),
], "#7fffd4")
panel(LX, 0.06, PW, 0.285, "INSTRUMENT & FIT", [
    ("Spectra kept / sky pixels", f"{GST.get('kept', 53443):,} / {GST.get('pixels', 4593):,}"),
    ("Declination tracks", f"{len(DECS)}  ({DECS[0]:+.1f}° to {DECS[-1]:+.1f}°)"),
    ("Beam FWHM (Sun fit)", f"{BEAM_FWHM:.1f}°"),
    ("Pointing correction", "az 163° → 173°"),
    ("RFI flagged", "0.049% of pixels"),
    ("Effective Tsys (model / raw)", f"{L['Tsys_from_model_K'][0]:.0f} / 398 K"),
    ("Cosecant-law exponent", "1.25  (slab = 1)"),
    ("Spectral variance explained", "R² = 0.86"),
    ("Radii constrained", f"{Rlo:.1f}–{Rhi:.1f} kpc"),
    ("Assumed R₀", f"{R0} kpc"),
], "#c792ea")

panel(RX, 0.665, PW, 0.27, "GAS DISC", [
    ("HI surface density at Sun", f"{L['Sigma_HI_R0_Msun_pc2']:.1f} M⊙/pc²"),
    ("Best law", "power law Σ ∝ R^-k"),
    ("  k", f"{sd['params'][1]:.2f}"),
    ("HI half-thickness at Sun", f"{L['HWHM_R0_pc']:.0f} pc"),
    ("Flaring law", "h = h₀ exp((R−R₀)/R_f)"),
    ("  flare scale R_f", f"{fl['params'][1]:.2f} ± {fl['perr'][1]:.2f} kpc"),
    ("Gas velocity dispersion", f"{L['sigma_eff_kms'][0]:.1f} km/s"),
    ("  cold / warm components", f"{sn:.1f} / {sb:.1f} km/s ({fr*100:.0f}% cold)"),
    ("Gas: % of dynamical mass", f"≈{Mgas/Mmax*100:.0f}–{Mgas/M_flat*100:.0f}%"),
], "#9fd3f5")
panel(RX, 0.415, PW, 0.23, "WARP", [
    ("Law", "z₀ = a(R−R_w)² sin(φ−φ_n)"),
    ("Warp starts at R_w", f"{wl['R_w']:.1f} kpc"),
    ("Line of nodes φ_n", f"{wl['phi_node_deg']:.0f}°"),
    ("Max height at 15 kpc", f"{wl['z_at_15kpc_max_pc']:.0f} pc"),
    (f"Max height at {Rhi:.0f} kpc", f"{wl['z_at_Rmax_max_pc']:.0f} pc"),
    ("rms of law fit", f"{wl['rms_fit_pc']:.0f} pc"),
    ("Sense", "same as known MW warp"),
], "#ff6b9a")

a = fig.add_axes([RX, 0.06, PW, 0.33], facecolor="#0e1526"); a.set_xticks([]); a.set_yticks([])
for s_ in a.spines.values(): s_.set_edgecolor(ARM); s_.set_alpha(.6)
a.text(0.04, 0.96, "HOW TO READ THE ARMS", color=ARM, fontsize=12, weight="bold", va="top", transform=a.transAxes)
txt = ("Arms are drawn only where your spectra show\n"
       "an emission ridge in the longitude–velocity\n"
       "diagram near b = 0. Velocities become distances\n"
       "with a rotation curve:\n"
       "a flat curve at 236 km/s. With the network's own\n"
       "rising curve the same ridges would land at\n"
       f"R ≈ {Ro_n:.0f} kpc and Perseus at {dP_n:.0f} kpc – both\n"
       "implausible, which again favours the flat curve.\n\n"
       "Pale wedges from the Sun = longitudes where a\n"
       "track crosses the plane (|b| < 2.5°). Outside\n"
       "them the map is the network's smooth model.\n"
       "The Scutum–Centaurus and Norma arms and the\n"
       "bar lie at l < 32°, south of your sky.")
a.text(0.04, 0.85, txt, color=FG, fontsize=9, va="top", transform=a.transAxes, linespacing=1.35)

fig.text(0.5, 0.005, "Ptarmigan Array LRO-H1 hydrogen-line drift scans, Jan–Nov 2024 · physics-informed neural Galaxy model · "
         "arms from l–v emission ridges + kinematic distances", color=MUTED, fontsize=8.5, ha="center")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=110, facecolor=BG)
plt.close(fig)
print("saved", OUT)
rep = os.path.join(HERE, "report", "img")
if os.path.isdir(rep):
    shutil.copy(OUT, os.path.join(rep, "milky_way_disc.png"))
json.dump({"outer_arm": {"l": outer[:, 0].tolist(), "v": outer[:, 1].tolist(), "R_flat": o["flat"][:, 2].tolist(),
                         "R_net": o["net"][:, 2].tolist()},
           "perseus": {"l": pers[:, 0].tolist(), "v": pers[:, 1].tolist(), "d_flat": pp["flat"][:, 3].tolist(),
                       "d_net": pp["net"][:, 3].tolist()},
           "sagittarius_tangent_l": list(sag_l)},
          open(os.path.join(C, "arms.json"), "w"), indent=1)

# ------------------------------------------------------------------ companion: where the arms come from
plt.rcParams.update(plt.rcParamsDefault)
fig, axs = plt.subplots(1, 2, figsize=(18, 7.5), sharey=True)
ext = [lb[0] - 1, lb[-1] + 1, v[0], v[-1]]
im0 = axs[0].imshow(LV.T, origin="lower", aspect="auto", extent=ext, cmap="magma", vmin=0, vmax=np.nanpercentile(LV, 99.5))
im1 = axs[1].imshow((LV - LVm).T, origin="lower", aspect="auto", extent=ext, cmap="RdBu_r", vmin=-0.01, vmax=0.01)
fig.colorbar(im0, ax=axs[0], label="T / Tsys  (|b| < 6°, weighted to b = 0)")
fig.colorbar(im1, ax=axs[1], label="data − neural model")
lt = np.linspace(32, 90, 100)
for a_ in axs:
    a_.plot(outer[:, 0], outer[:, 1], "o", ms=5, mfc="none", mec="#ffb347", mew=1.5, label="Outer-arm ridge")
    a_.plot(pers[:, 0], pers[:, 1], "s", ms=5, mfc="none", mec="#3cff8a", mew=1.5, label="Perseus-arm ridge")
    a_.plot(lt, V0 * (1 - np.sin(np.radians(lt))), "c--", lw=1, label="terminal velocity (flat curve)")
    a_.axvspan(sag_l[0] - 1, sag_l[1] + 1, ymin=0.5, ymax=0.75, color="lime", alpha=.12, label="Sagittarius tangent excess")
    a_.axhspan(-8, 8, color="yellow", alpha=.06, label="Local-arm gas (≈0 km/s)")
    a_.set_ylim(-150, 150); a_.set_xlabel("Galactic longitude l [°]"); a_.grid(alpha=.25)
    a_.text(100, 120, "no plane\ncrossing", ha="center", color="0.5", fontsize=9)
    a_.text(143, 120, "no plane\ncrossing", ha="center", color="0.5", fontsize=9)
axs[0].set_ylabel("V_LSR [km/s]")
axs[0].set_title("Your hydrogen spectra near the Galactic plane")
axs[1].set_title("What the smooth model leaves over (red = extra gas)")
axs[1].legend(loc="lower right", fontsize=8.5)
fig.suptitle("Where the spiral arms come from: emission ridges in the longitude–velocity diagram", fontsize=14, weight="bold")
OUT2 = os.path.join(HERE, "figures", "arm_ridges_lv.png")
fig.savefig(OUT2, dpi=110, bbox_inches="tight"); plt.close(fig)
print("saved", OUT2)
