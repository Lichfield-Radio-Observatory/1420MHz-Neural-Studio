# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.6_301226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 11: annotated face-on diagram of the Milky Way disc.

The arms and the background come from the recordings themselves: emission ridges in the longitude-velocity diagram near
the plane, and all other hydrogen, are put in place by their velocity and a flat rotation curve (placement.py).  Only
the faint Sagittarius tangent needs the neural model, as what is left when it is taken away.

New in V1.4: no outer rotation curve, masses beyond the Sun's orbit, thickness or warp.  They are not measured (see
not_measured.py).

Writes figures/milky_way_disc.png (and report/img/ copy if report/ exists).
Usage: python step11_disc_diagram.py
"""
import os, json, shutil
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Wedge, Polygon, FancyArrowPatch, Circle
import matplotlib.patheffects as pe
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from galaxy_model import R0, V0_ADOPTED, HERE, BEAM_FWHM, best_prediction, load_runs
from held_values import held_runs
from placement import locate, place, plot_frame as P, track_decs

C = os.path.join(HERE, "cache")
OUT = os.path.join(HERE, "figures", "milky_way_disc.png")

# ------------------------------------------------------------------ inputs
p = np.load(os.path.join(C, "pix.npz"))
v, T, l, b = p["v"], p["T"], p["l"], p["b"]
pred, _ = best_prediction(p)                                # the best fit
L = json.load(open(os.path.join(C, "results.json"), encoding="utf-8"))
classic = json.load(open(os.path.join(C, "classic.json")))
val = json.load(open(os.path.join(C, "validation.json")))
DECS = track_decs(p)
GST = json.load(open(os.path.join(C, "grid_stats.json"))) if os.path.exists(os.path.join(C, "grid_stats.json")) else {}
V0 = V0_ADOPTED
Rtan = R0 * np.sin(np.radians(32))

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


outer = ridge(34, 90, -110, -30)          # far side of quadrant I
pers = ridge(116, 130, -80, -30)          # quadrant II
arms = {}
for name, pts in (("outer", outer), ("perseus", pers)):
    arms[name] = dict(flat=np.array([locate(a, bb) for a, bb in pts]), lv=pts)

# tangent-point excess (Sagittarius arm): what the Galaxy models leave over just below the terminal velocity.  It depends on
# the model, so a longitude counts only if every fit that matches about equally well (step 6) leaves extra gas there.
def extra_gas(r):
    i = r["idx"]; dT = np.nan_to_num(T[i]) - r["pred"]; out = []
    for ll in lb[(lb >= 36) & (lb <= 86)]:
        m = (np.abs(l[i] - ll) < 2) & (np.abs(b[i]) < 6)
        q = (v > 15) & (v < V0 * (1 - np.sin(np.radians(ll))) + 25)
        out.append((dT[m][:, q].mean(1) * (w := np.exp(-0.5 * (b[i][m] / 3) ** 2))).sum() / w.sum() if m.any() else np.nan)
    return out


NEAR = {f["name"] for f in L["fits"] + L["held_values"] if f["matches_about_equally_well"]}
ex = np.array([extra_gas(r) for r in load_runs() + held_runs() if str(r["name"]) in NEAR])
lx = lb[(lb >= 36) & (lb <= 86)]
sag_l = None
if not np.isnan(ex).all():
    ok = (np.nan_to_num(ex, nan=-1) > 0).all(0) & (np.nan_to_num(ex.mean(0), nan=-1) > 0.5 * np.nanmax(ex.mean(0)))
    if ok.any():
        k0 = k1 = int(np.argmax(np.where(ok, ex.mean(0), -1)))        # its strongest place, and the longitudes that join on
        while k0 > 0 and ok[k0 - 1]:
            k0 -= 1
        while k1 < len(lx) - 1 and ok[k1 + 1]:
            k1 += 1
        sag_l = (float(lx[k0]), float(lx[k1]))
print(f"possible Sagittarius tangent, extra gas in all {len(ex)} fits that match about equally well:", sag_l or "none")

# ------------------------------------------------------------------ numbers for the panels
AD = L["adopted"]
Mr0, eMr0 = AD["mass_inside_R0_Msun"]

# ------------------------------------------------------------------ drawing frame
# view from the north Galactic pole: GC at origin, Sun at bottom, rotation clockwise,
# l = 90 to the left. Model frame (X,Y) -> plot (x,y) = (-Y, -X).
BG = "#070b16"; FG = "#e8ecf4"; MUTED = "#9aa6bd"; ARM = "#ffb347"; ARM2 = "#ff7a59"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": FG, "axes.labelcolor": FG,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#3a4560"})
glow = [pe.withStroke(linewidth=3, foreground=BG)]

fig = plt.figure(figsize=(22, 14), facecolor=BG)
ax = fig.add_axes([0.255, 0.06, 0.49, 0.86], facecolor=BG)

# background: the recorded hydrogen, placed by its velocity
PT = place(p)
e_ = np.arange(-23, 23.01, 0.25)
H, _, _ = np.histogram2d(*P(PT["X"], PT["Y"]), bins=[e_, e_], weights=PT["W"])
N_, _, _ = np.histogram2d(*P(PT["X"], PT["Y"]), bins=[e_, e_])
H = gaussian_filter(H, 1.6) / np.maximum(gaussian_filter(N_, 1.6), 0.05)
cm = LinearSegmentedColormap.from_list("hi", ["#070b16", "#10234a", "#1f4f8f", "#3d8bd0", "#9fd3f5"])
im = ax.imshow(H.T, origin="lower", extent=[-23, 23, -23, 23], cmap=cm, vmin=0, vmax=np.percentile(H[H > 0], 99), zorder=0, interpolation="bilinear")
clip = Circle((0, 0), 22.5, transform=ax.transData); im.set_clip_path(clip)

# stellar bulge glow (for orientation, not observed)
for r_, a_ in ((2.2, .10), (1.4, .16), (0.8, .25), (0.4, .4)):
    ax.add_patch(Circle((0, 0), r_, color="#ffd9a0", alpha=a_, lw=0, zorder=1))

th = np.linspace(0, 2 * np.pi, 400)
def ring(r, **kw):
    ax.plot(r * np.cos(th), r * np.sin(th), **kw)

ring(R0, color="#ffe680", lw=0.8, ls=":", alpha=.8, zorder=2)
ring(Rtan, color="#c792ea", lw=0.8, ls="--", alpha=.7, zorder=2)

# radius ticks
for rr in (5, 10, 15, 20):
    ax.text(rr * np.cos(np.radians(-35)), rr * np.sin(np.radians(-35)), f"{rr} kpc", color=MUTED, fontsize=8,
            ha="center", va="center", rotation=0, zorder=3)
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

# arms (ridges in the recordings, placed with a flat curve)
def draw_arm(key, label, lab_xy, col):
    A = arms[key]
    xf, yf = P(A["flat"][:, 0], A["flat"][:, 1])
    for lw_, al in ((16, .10), (9, .18), (4.5, .55)):
        ax.plot(xf, yf, color=col, lw=lw_, alpha=al, solid_capstyle="round", zorder=6)
    ax.plot(xf, yf, color="white", lw=1.0, alpha=.9, zorder=7)
    ax.annotate(label, xy=(xf[len(xf) // 2], yf[len(yf) // 2]), xytext=lab_xy, color=col, fontsize=10.5,
                weight="bold", ha="center", va="center", zorder=8, path_effects=glow,
                arrowprops=dict(arrowstyle="-", color=col, lw=.8, alpha=.8))


o = arms["outer"]; pp = arms["perseus"]
Ro_f = o["flat"][:, 2]
draw_arm("outer", f"OUTER ARM\nfar side of quadrant I\n"
         f"l = {outer[0,0]:.0f}–{outer[-1,0]:.0f}°,  v = {outer[0,1]:.0f} → {outer[-1,1]:.0f} km/s\n"
         f"R ≈ {Ro_f.min():.1f} to {Ro_f.max():.1f} kpc from the Galactic centre",
         (-15.5, 13.0), ARM)
dP_f = np.median(pp["flat"][:, 3])
draw_arm("perseus", f"PERSEUS ARM\nl = {pers[0,0]:.0f}–{pers[-1,0]:.0f}°,  v ≈ {np.median(pers[:,1]):.0f} km/s\n"
         f"kinematic distance ≈ {dP_f:.1f} kpc\n(parallaxes give ≈2 kpc: the arm\nstreams, so velocity overestimates it)",
         (-16.0, -15.5), ARM2)

# Sagittarius tangent
if sag_l:
    lm = np.radians(np.mean(sag_l)); dtan = R0 * np.cos(lm)
    tx, ty = P(R0 - dtan * np.cos(lm), dtan * np.sin(lm))
    for lg in sag_l:
        lr = np.radians(lg); dd = R0 * np.cos(lr) * 1.12
        ax.plot(*zip((SX, SY), P(R0 - dd * np.cos(lr), dd * np.sin(lr))), color="#7dffb0", lw=1.0, alpha=.7, zorder=5)
    ax.scatter([tx], [ty], s=260, color="#7dffb0", alpha=.35, zorder=6, lw=0)
    ax.scatter([tx], [ty], s=40, color="#7dffb0", zorder=7, ec="white", lw=.6)
    ax.annotate(f"SAGITTARIUS ARM TANGENT?\n(possible, not certain)\nextra gas at the terminal velocity\nl ≈ {sag_l[0]:.0f}–{sag_l[1]:.0f}° in every fit  →  R ≈ {R0*np.sin(lm):.1f} kpc",
                xy=(tx, ty), xytext=(-16.5, -2.0), color="#7dffb0", fontsize=10, weight="bold", ha="center",
                zorder=8, path_effects=glow, arrowprops=dict(arrowstyle="-", color="#7dffb0", lw=.8))

# local arm
ax.add_patch(Circle((SX, SY), 1.5, color="#ffe680", alpha=.16, lw=0, zorder=5))
ax.annotate("LOCAL (ORION) ARM\nbright gas at ≈0 km/s\nin every direction",
            xy=(SX + 1.0, SY - 1.0), xytext=(9.0, -13.8), color="#ffe680", fontsize=9.5, weight="bold", ha="center",
            zorder=8, path_effects=glow, arrowprops=dict(arrowstyle="-", color="#ffe680", lw=.8))

# Sun, GC, rotation
ax.scatter([SX], [SY], marker="*", s=420, color="#ffe680", ec="black", lw=.8, zorder=9)
ax.text(SX + 1.0, SY + 0.2, f"Sun\nR₀ = {R0} kpc\nV₀ = {V0:.0f} ± 5 km/s (adopted)",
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
rlabel(R0 + 0.4, "the Sun's orbit", 62, "#ffe680")
rlabel(Rtan - 0.45, f"tangent pts from l = 32°", 128, "#c792ea")

ax.set_xlim(-24, 24); ax.set_ylim(-24, 24); ax.set_aspect("equal")
ax.set_xlabel("kpc", fontsize=9); ax.tick_params(labelsize=8)
for s_ in ax.spines.values(): s_.set_visible(False)
ax.set_title("The Milky Way disc as seen by the Ptarmigan Array (LRO-H1)\nviewed from the north Galactic pole",
             fontsize=17, weight="bold", color=FG, pad=10)
cb = fig.colorbar(im, cax=fig.add_axes([0.32, 0.045, 0.36, 0.009]), orientation="horizontal")
cb.set_ticks([]); cb.set_label("recorded hydrogen, placed by its velocity (less → more). Kinematic distances smear it along the lines of sight.", fontsize=9, color=MUTED)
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
panel(LX, 0.735, PW, 0.20, "ADOPTED, NOT MEASURED HERE", [
    ("Distance to the Galactic centre", f"{R0} kpc"),
    ("Speed of the Sun's orbit", f"{V0:.0f} ± {AD['V0_kms'][1]:.0f} km/s"),
    ("  from the motion of Sgr A*", ""),
    ("One orbit", f"{AD['solar_orbit_Myr']:.0f} million years"),
    ("Mass inside the Sun's orbit", f"({Mr0/1e11:.2f} ± {eMr0/1e11:.2f}) ×10¹¹ M⊙"),
    ("  follows from the speed", ""),
], "#ffe680")
panel(LX, 0.405, PW, 0.31, "MEASURED", [
    ("Outer arm", f"l = {outer[0,0]:.0f}–{outer[-1,0]:.0f}°, {outer[0,1]:.0f} to {outer[-1,1]:.0f} km/s"),
    ("  distance from the centre", f"{Ro_f.min():.1f}–{Ro_f.max():.1f} kpc (kinematic)"),
    ("Perseus arm", f"l = {pers[0,0]:.0f}–{pers[-1,0]:.0f}°, {np.median(pers[:,1]):.0f} km/s"),
    ("  distance from us", f"{dP_f:.1f} kpc (kinematic: too far)"),
    ("Beam width, from the Sun", f"{BEAM_FWHM:.1f}°"),
    ("Pointing correction", "az 163° → 173°"),
    ("Spectra kept", f"{GST['kept']:,}" if GST else "–"),
    ("Sky pixels, tracks", f"{len(l):,}, {len(DECS)}"),
    ("Declinations", f"{DECS[0]:+.1f}° to {DECS[-1]:+.1f}°"),
    ("Match of the best model", f"R² = {val['R2']:.2f}"),
], "#7fffd4")
panel(LX, 0.06, PW, 0.325, "NOT MEASURED", [(q, "") for q in (
    "Thickness of the hydrogen layer",
    "Rotation curve outside the Sun's orbit",
    "Oort's constants A and B",
    "Mass beyond the Sun's orbit, dark matter",
    "Warp of the disc, height of the Sun",
    "Density of matter in the mid-plane",
    "How the gas thins outwards, its total mass",
    "Very different Galaxies match these",
    "recordings about equally well.")], "#ff6b9a")

a = fig.add_axes([RX, 0.595, PW, 0.34], facecolor="#0e1526"); a.set_xticks([]); a.set_yticks([])
for s_ in a.spines.values(): s_.set_edgecolor(ARM); s_.set_alpha(.6)
a.text(0.04, 0.96, "HOW TO READ THE ARMS", color=ARM, fontsize=12, weight="bold", va="top", transform=a.transAxes)
txt = ("Arms are drawn only where your spectra show\n"
       "an emission ridge in the longitude–velocity\n"
       "diagram near b = 0. Velocities become distances\n"
       "with a flat rotation curve at 236 km/s. Gas that\n"
       "streams lands at a wrong distance: Perseus\n"
       "about twice too far.\n\n"
       "Pale wedges from the Sun = longitudes where a\n"
       "track crosses the plane (|b| < 2.5°).\n\n"
       "Dark areas inside the wedges are not empty:\n"
       "gas there has no single distance.\n\n"
       "The Scutum–Centaurus and Norma arms and the\n"
       "bar lie at l < 32°, south of your sky.")
a.text(0.04, 0.85, txt, color=FG, fontsize=9, va="top", transform=a.transAxes, linespacing=1.35)

fig.text(0.5, 0.005, "Ptarmigan Array LRO-H1 hydrogen-line drift scans, Jan–Nov 2024 · "
         "positions from velocities and a flat rotation curve", color=MUTED, fontsize=8.5, ha="center")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=110, facecolor=BG)
plt.close(fig)
print("saved", OUT)
rep = os.path.join(HERE, "report", "img")
if os.path.isdir(rep):
    shutil.copy(OUT, os.path.join(rep, "milky_way_disc.png"))
json.dump({"outer_arm": {"l": outer[:, 0].tolist(), "v": outer[:, 1].tolist(), "R_flat": o["flat"][:, 2].tolist(),
                         "d_flat": o["flat"][:, 3].tolist()},
           "perseus": {"l": pers[:, 0].tolist(), "v": pers[:, 1].tolist(), "d_flat": pp["flat"][:, 3].tolist()},
           "sagittarius_tangent_l": list(sag_l) if sag_l else None},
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
    if sag_l:
        a_.axvspan(sag_l[0] - 1, sag_l[1] + 1, ymin=0.5, ymax=0.75, color="lime", alpha=.12, label="possible Sagittarius tangent")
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
