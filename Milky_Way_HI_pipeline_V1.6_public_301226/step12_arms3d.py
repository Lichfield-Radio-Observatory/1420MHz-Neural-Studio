# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.6_301226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 12: 3D maps of the Milky Way's arms from the LRO-H1 spectra.

1. Every spectrum channel is placed in 3D by its velocity with a flat rotation curve (placement.py): gas outside the
   Sun's orbit has one distance; inside it only gas at its tangent point is used. Its height is z = d tan b.
2. Points close (in l and v) to the arm ridges found by step 11 are labelled by arm.
3. The way an arm's emission changes with latitude across the tracks gives its height above or below the plane. Only
   the Outer arm's height can be measured with LRO-H1: near the Perseus arm no track crosses the plane, and the
   Sagittarius tangent has too few usable longitudes.

New in V1.4: the plane is drawn flat. The warp and the thickness of the gas layer, which came from the neural model, are
not measured (see not_measured.py), and the 3D map of the model's surface (step 13) is withdrawn.

Outputs (figures/):
  arms3d_oblique.png       - 3D view of the arms
  arms3d_views.png         - the same from four directions (top, two edge-on, oblique)
  arms3d_heights.png       - the latitude measurements behind each arm's height
  milky_way_arms_3d.html   - interactive 3D map (rotate/zoom in any browser)
  cache/arms3d.json        - arm heights
Usage: python step12_arms3d.py [--no-annotate]   (needs step 11's cache/arms.json)
       env MW3D_ANNOTATE=0/1 sets the default.
"""
import os, json, argparse
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

from galaxy_model import R0, V0_ADOPTED, HERE, BEAM_FWHM
from placement import place, plot_frame as P

ANNOTATE = os.environ.get("MW3D_ANNOTATE", "1").strip().lower() not in ("0", "false", "no", "off")
if __name__ == "__main__":
    _ap = argparse.ArgumentParser(description="Step 12: 3D maps of the Milky Way's arms")
    _ap.add_argument("--no-annotate", action="store_true", help="draw the 3D maps without labelled callouts")
    if _ap.parse_known_args()[0].no_annotate:
        ANNOTATE = False

C = os.path.join(HERE, "cache"); FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
V0 = V0_ADOPTED
ZX = 5.0                                     # vertical exaggeration in the 3D views
BG, FG, MUTED = "#070b16", "#e8ecf4", "#9aa6bd"
ARMS = {  # key in arms.json, label, colour
    "outer_arm": ("Outer arm", "#ffb347"),
    "perseus": ("Perseus arm", "#ff5e7a"),
    "sagittarius": ("Sagittarius arm (tangent, possible)", "#7dffb0"),
    "local": ("Local (Orion) arm", "#ffe680"),
}

p = np.load(os.path.join(C, "pix.npz"))
v, T, l, b = p["v"], p["T"], p["l"], p["b"]
A = json.load(open(os.path.join(C, "arms.json")))
L = json.load(open(os.path.join(C, "results.json"), encoding="utf-8"))["adopted"]
M0, M0e = L["mass_inside_R0_Msun"]

# ------------------------------------------------------------------ 1. spectra -> 3D points
PT = place(p)
X, Y, Z, W, LL, BB, VVp, is_tan = (PT[k] for k in ("X", "Y", "Z", "W", "l", "b", "v", "tangent"))
print(f"3D points: {len(W):,}")

# ------------------------------------------------------------------ 2. label points by arm
lab = np.full(len(W), "", object)
for key in ("outer_arm", "perseus"):
    a = A[key]; la, va = np.array(a["l"]), np.array(a["v"])
    near = (LL >= la.min() - 2) & (LL <= la.max() + 2)
    vr = np.interp(LL, la, va)
    lab[near & (np.abs(VVp - vr) < 9) & ~is_tan] = key
SAG = A["sagittarius_tangent_l"]                # None: no extra gas that every fit agrees on
s1, s2 = SAG or (0.0, -9.0)
lab[is_tan & (LL >= s1 - 2) & (LL <= s2 + 2)] = "sagittarius"

# ------------------------------------------------------------------ 3. arm heights from latitude profiles
sig_beam = BEAM_FWHM / 2.3548
gfun = lambda x, a, c, s, o: a * np.exp(-0.5 * ((x - c) / s) ** 2) + o


def lat_profile(lc, vc, dl=3, dv=6):
    m = np.abs(((l - lc + 180) % 360) - 180) < dl
    win = np.abs(v - vc) < dv
    side = (np.abs(v - vc) >= dv + 4) & (np.abs(v - vc) < dv + 14)
    e = T[m][:, win].mean(1) - T[m][:, side].mean(1)
    o = np.argsort(b[m])
    return b[m][o], e[o]


heights = {}
prof_store = {}
for key in ("outer_arm", "perseus"):
    a = A[key]; rows = []
    dist = a.get("d_flat")
    for k in range(len(a["l"])):
        bb, e = lat_profile(a["l"][k], a["v"][k])
        try:
            pp, cov = curve_fit(gfun, bb, e, p0=[max(e.max(), 1e-3), 0, 6, 0], bounds=([0, -30, 2, -1], [1, 30, 40, 1]))
        except Exception:
            continue
        lrad = np.radians(a["l"][k])
        R = a["R_flat"][k] if "R_flat" in a else None
        if dist is not None:
            dk = dist[k]
        else:
            dk = R0 * np.cos(lrad) + np.sqrt(R ** 2 - (R0 * np.sin(lrad)) ** 2)
        rows.append(dict(l=a["l"][k], v=a["v"][k], d=dk, b_c=pp[1], b_err=float(np.sqrt(cov[1, 1])),
                         sig=pp[2], z_pc=1e3 * dk * np.tan(np.radians(pp[1])),
                         z_err_pc=1e3 * dk * np.radians(np.sqrt(cov[1, 1])),
                         thick_lim_pc=1e3 * dk * np.tan(np.radians(max(pp[2], sig_beam))),
                         good=bool(np.sqrt(cov[1, 1]) < 1.0 and 2.5 < pp[2] < 12 and pp[0] > 1e-3)))
        prof_store[(key, len(rows) - 1)] = (bb, e, pp)
    heights[key] = rows

# Sagittarius tangent: latitude profile at the tangent velocity
sag_rows = []
for lc in np.arange(s1, s2 + 1, 2.0):
    vtc = V0 * (1 - np.sin(np.radians(lc)))
    bb, e = lat_profile(lc, vtc - 4, dv=8)
    try:
        pp, cov = curve_fit(gfun, bb, e, p0=[max(e.max(), 1e-3), 0, 6, 0], bounds=([0, -30, 2, -1], [1, 30, 40, 1]))
    except Exception:
        continue
    dk = R0 * np.cos(np.radians(lc))
    sag_rows.append(dict(l=float(lc), v=float(vtc), d=dk, b_c=pp[1], b_err=float(np.sqrt(cov[1, 1])), sig=pp[2],
                         z_pc=1e3 * dk * np.tan(np.radians(pp[1])), z_err_pc=1e3 * dk * np.radians(np.sqrt(cov[1, 1])),
                         thick_lim_pc=1e3 * dk * np.tan(np.radians(max(pp[2], sig_beam))),
                         good=bool(np.sqrt(cov[1, 1]) < 1.0 and 2.5 < pp[2] < 12 and pp[0] > 1e-3)))
    prof_store[("sagittarius", len(sag_rows) - 1)] = (bb, e, pp)
heights["sagittarius"] = sag_rows

# lowest |b| sampled near Perseus (no plane crossing there)
mP = (l > 116) & (l < 130)
perseus_bmin = float(np.abs(b[mP]).min())


def summ(rows):
    rows = [r for r in rows if r["good"]]
    z = np.array([r["z_pc"] for r in rows]); w = 1 / np.maximum(np.array([r["z_err_pc"] for r in rows]), 20) ** 2
    return float((z * w).sum() / w.sum()), float(np.std(z)), float(np.median([r["thick_lim_pc"] for r in rows]))


summary = {k: dict(zip(("z_mean_pc", "z_scatter_pc", "thickness_upper_limit_pc"), summ(r)), n_good=sum(x["good"] for x in r),
               n_all=len(r)) for k, r in heights.items() if any(x["good"] for x in r)}
MIN_GOOD = 5                                    # usable longitudes that a height needs
WHY_NOT = {k: (f"no track crosses the plane here (|b| >= {perseus_bmin:.1f} deg)" if k == "perseus" and perseus_bmin > 2.5 else
               "the fits do not agree on any extra gas" if not r else
               f"only {sum(x['good'] for x in r)} of {len(r)} longitudes usable") for k, r in heights.items()}
for k in heights:
    summary.setdefault(k, dict(n_good=0, n_all=len(heights[k])))
    summary[k]["height_measured"] = bool(summary[k]["n_good"] >= MIN_GOOD and not (k == "perseus" and perseus_bmin > 2.5))
    if not summary[k]["height_measured"]:
        summary[k]["note"] = "height not measured: " + WHY_NOT[k]
json.dump({"summary": summary, "rows": heights, "vertical_exaggeration": ZX}, open(os.path.join(C, "arms3d.json"), "w"), indent=1)
for k, s_ in summary.items():
    print(k, {kk: (round(vv) if isinstance(vv, float) else vv) for kk, vv in s_.items()})

# arm centre lines: ridge positions, at the measured height (smoothed) or in the plane where there is none
from scipy.ndimage import gaussian_filter1d as _gf
tubes = {}
for key in ("outer_arm", "perseus", "sagittarius"):
    G = [r for r in heights.get(key, []) if r["good"]]
    if key == "sagittarius" and not SAG:
        continue
    if key == "sagittarius":
        lc = np.radians((s1 + s2) / 2); dk = R0 * np.cos(lc)
        Xt0, Yt0 = R0 - dk * np.cos(lc), dk * np.sin(lc)
        tx_, ty_ = -np.sin(lc), -np.cos(lc)                    # tangent direction (perpendicular to line of sight)
        u_ = np.linspace(-1.2, 1.2, 9)
        Xt, Yt = Xt0 + u_ * tx_, Yt0 + u_ * ty_
        Zt = 0 * u_
    else:
        a = A[key]
        lr_ = np.radians(np.array(a["l"])); dk = np.array(a["d_flat"]) if "d_flat" in a else None
        if dk is None:
            Rr = np.array(a["R_flat"]); dk = R0 * np.cos(lr_) + np.sqrt(Rr ** 2 - (R0 * np.sin(lr_)) ** 2)
        Xt, Yt = R0 - dk * np.cos(lr_), dk * np.sin(lr_)
        if summary[key]["height_measured"]:
            Zt = _gf(np.interp(a["l"], [r["l"] for r in G], [r["z_pc"] / 1e3 for r in G]), 1.5)
        else:
            Zt = 0 * np.array(a["l"], float)
    tubes[key] = dict(X=Xt, Y=Yt, Z=Zt)
json.dump({"summary": summary, "rows": heights, "vertical_exaggeration": ZX}, open(os.path.join(C, "arms3d.json"), "w"), indent=1)

# ------------------------------------------------------------------ 4. labels
TH = np.linspace(0, 2 * np.pi, 241)
RINGS = (5, 10, 15, 20)


def spoke(lon, r_out):
    lr = np.radians(lon); d = R0 * np.cos(lr) + np.sqrt(max(r_out ** 2 - (R0 * np.sin(lr)) ** 2, 0))
    return R0 - d * np.cos(lr), d * np.sin(lr)


SUN_TEXT = (f"Sun: {R0} kpc from the centre\norbits at {V0:.0f} ± {L['V0_kms'][1]:.0f} km/s (adopted from Sgr A*)\n"
            f"mass inside its orbit, from that speed:\n({M0 / 1e11:.2f} ± {M0e / 1e11:.2f}) × 10¹¹ M☉")
NOT_TEXT = ("Not measured, so not drawn:\nthe warp, the thickness of the layer,\nspeeds and masses outside the Sun's orbit")


def annotate(ax, full=True, fs=8):
    """Distance rings, longitudes, the Sun and the Galactic centre."""
    for r in RINGS:
        ax.plot(*P(r * np.cos(TH), r * np.sin(TH)), 0, color="#c9d3e6", lw=0.5, alpha=0.4, zorder=2)
        a = np.radians(-62); ax.text(*map(float, P(r * np.cos(a), r * np.sin(a))), 0.15, f"{r} kpc", color=MUTED, fontsize=fs - 1, ha="center", zorder=30)
    for lon in (0, 90, 180, 270):
        x, y = P(*spoke(lon, max(RINGS))); sx, sy = P(R0, 0)
        ax.plot([sx, x], [sy, y], [0, 0], color="#ffe680", lw=0.6, ls=(0, (3, 3)), alpha=0.45, zorder=2)
        ax.text(*map(float, P(*spoke(lon, max(RINGS) * 1.07))), 0.1, f"l = {lon}°", color="#ffe680", fontsize=fs - 1, ha="center", zorder=30)
    ax.text(0, 0, 0.7, "Sgr A*", color="#ffd9a0", fontsize=fs, ha="center", zorder=30)
    sx, sy = P(R0, 0)
    ax.text(float(sx), float(sy), -1.0, "Sun", color="#ffe680", fontsize=fs, ha="center", va="top", zorder=30)
    if full:
        box = dict(boxstyle="round,pad=0.4", fc=(0.05, 0.08, 0.15, 0.85), ec="#3a4560", lw=0.6)
        ax.text2D(0.01, 0.80, SUN_TEXT, transform=ax.transAxes, color="#ffe680", fontsize=fs + 1, va="top", bbox=box)
        ax.text2D(0.99, 0.80, NOT_TEXT, transform=ax.transAxes, color="#ff9fb4", fontsize=fs + 1, va="top", ha="right", bbox=box)


# ------------------------------------------------------------------ 5. matplotlib 3D figures
plt.rcParams.update({"text.color": FG, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def style3d(ax):
    ax.set_facecolor(BG)
    for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
        a_.set_pane_color((0.03, 0.05, 0.09, 1)); a_._axinfo["grid"]["color"] = (1, 1, 1, 0.07)
    ax.set_xlabel("kpc", fontsize=8); ax.set_ylabel("kpc", fontsize=8); ax.set_zlabel(f"z ×{ZX:.0f} [kpc]", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_xlim(-20, 20); ax.set_ylim(-20, 20); ax.set_zlim(-6, 6)
    ax.set_box_aspect((1, 1, 0.35))


def draw_scene(ax, labels=True):
    rr = np.linspace(0.2, 22, 12); RRn, PHn = np.meshgrid(rr, TH[::4], indexing="ij")
    ax.plot_surface(*P(RRn * np.cos(PHn), RRn * np.sin(PHn)), 0 * RRn, color="#1f4f8f", alpha=.28, lw=0, shade=False, zorder=1)
    sx, sy = P(R0, 0)
    ax.scatter([sx], [sy], [0], marker="*", s=260, c="#ffe680", edgecolors="k", depthshade=False, zorder=10)
    ax.scatter([0], [0], [0], marker="o", s=60, c="#ffd9a0", depthshade=False, zorder=10)
    ax.plot(R0 * np.cos(TH), R0 * np.sin(TH), 0 * TH, color="#ffe680", lw=.6, ls=":", alpha=.6)
    sel = np.where(lab == "")[0]
    sel = sel[np.argsort(W[sel])[-9000:]]
    ax.scatter(*P(X[sel], Y[sel]), Z[sel] * ZX, s=1.2, c="#8fb8ff", alpha=.18, lw=0, depthshade=False)
    for key in ("outer_arm", "perseus", "sagittarius"):
        sel = np.where(lab == key)[0]
        if not len(sel):
            continue
        sel = sel[np.argsort(W[sel])[-2500:]]
        ax.scatter(*P(X[sel], Y[sel]), Z[sel] * ZX, s=4, c=ARMS[key][1], alpha=.55, lw=0, depthshade=False, label=ARMS[key][0])
    for key, t in tubes.items():
        xx, yy = P(t["X"], t["Y"]); hm = summary[key]["height_measured"]
        ax.plot(xx, yy, t["Z"] * ZX, color=ARMS[key][1], lw=7 if hm else 3, alpha=.9, ls="-" if hm else (0, (2, 1)), zorder=8)
        if hm:
            ax.plot(xx, yy, t["Z"] * ZX, color="white", lw=1.2, alpha=.9, zorder=9)
    if labels:
        ax.text(float(sx) + 1.5, float(sy) - 3.5, -2.5, ARMS["local"][0], color=ARMS["local"][1], fontsize=9, weight="bold")
        for key, t in tubes.items():
            m_ = len(t["X"]) // 2; xt, yt = P(t["X"][m_], t["Y"][m_])
            ax.text(xt, yt, t["Z"][m_] * ZX + (2.0 if key != "perseus" else -2.2), ARMS[key][0], color=ARMS[key][1], fontsize=9, weight="bold", ha="center")


fig = plt.figure(figsize=(16, 11), facecolor=BG)
ax = fig.add_subplot(111, projection="3d", computed_zorder=False); style3d(ax)
draw_scene(ax)
ax.view_init(elev=24, azim=-62)
if ANNOTATE:
    annotate(ax)
ax.text2D(0.5, 0.95, "The Milky Way's arms in 3D, from your LRO-H1 spectra", transform=ax.transAxes, ha="center",
          fontsize=17, weight="bold", color=FG)
ax.text2D(0.5, 0.915, f"dots: your hydrogen, placed by its velocity (flat curve, {V0:.0f} km/s) and latitude  ·  thick tube: Outer arm at its measured height  ·  "
          f"dashed: arm whose height is not measured, drawn in the plane  ·  heights ×{ZX:.0f}",
          transform=ax.transAxes, ha="center", fontsize=10, color=MUTED)
ax.legend(loc="lower left", fontsize=9, facecolor="#0e1526", edgecolor="#3a4560", labelcolor=FG, markerscale=4)
fig.savefig(os.path.join(FIG, "arms3d_oblique.png"), dpi=110, facecolor=BG, bbox_inches="tight"); plt.close(fig)

fig = plt.figure(figsize=(18, 13), facecolor=BG)
views = [("From above (north Galactic pole)", 89, -90), ("Edge-on, looking from the Sun's side", 0, -90),
         ("Edge-on, looking along the Sun–centre line", 0, 0), ("Oblique, from beyond the outer disc", 28, 120)]
for k, (ttl, el, az) in enumerate(views):
    ax = fig.add_subplot(2, 2, k + 1, projection="3d", computed_zorder=False); style3d(ax)
    draw_scene(ax, labels=(k == 0) if ANNOTATE else (k in (0, 3)))
    ax.view_init(elev=el, azim=az); ax.set_title(ttl, color=FG, fontsize=12)
    if ANNOTATE and k in (0, 3):      # edge-on panels stay clean (labels would pile up along the line of sight)
        annotate(ax, full=False, fs=7)
fig.suptitle(f"The arms from four directions (heights ×{ZX:.0f})", color=FG, fontsize=16, weight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "arms3d_views.png"), dpi=100, facecolor=BG, bbox_inches="tight"); plt.close(fig)

# latitude evidence
plt.rcParams.update(plt.rcParamsDefault)
keys = [k for k in ("outer_arm", "perseus", "sagittarius") if heights[k]]
fig, axs = plt.subplots(2, 3, figsize=(18, 9.5))
for c_, key in enumerate(keys):
    ax = axs[0, c_]
    rows = heights[key]
    gi = [i for i, r in enumerate(rows) if r["good"]]
    picks = [gi[0], gi[len(gi) // 2], gi[-1]] if len(gi) > 2 else gi
    for j, k in enumerate(dict.fromkeys(picks)):
        bb, e, pp = prof_store[(key, k)]
        ax.plot(bb, e * 1e3, ".", ms=3, color=f"C{j}", alpha=.5)
        xx = np.linspace(-60, 60, 300)
        ax.plot(xx, gfun(xx, *pp) * 1e3, color=f"C{j}", lw=2, label=f"l = {rows[k]['l']:.0f}°, v = {rows[k]['v']:.0f}: b = {pp[1]:+.1f}°")
    ax.axvline(0, color="k", lw=.5); ax.set_xlim(-45, 45); ax.grid(alpha=.3)
    ax.set_title(f"{ARMS[key][0]}: arm emission vs latitude", fontsize=11); ax.set_xlabel("b [°]"); ax.set_ylabel("ridge emission [10⁻³ T/Tsys]")
    ax.legend(fontsize=8)
    ax = axs[1, c_]
    G = [r for r in rows if r["good"]]; Bd = [r for r in rows if not r["good"]]
    ax.errorbar([r["l"] for r in G], [r["z_pc"] for r in G], [r["z_err_pc"] for r in G], fmt="o", color=ARMS[key][1],
                mec="k", capsize=3, label="well-sampled fit")
    if Bd:
        zl = max([abs(r["z_pc"]) + r["z_err_pc"] for r in G] or [500]) * 1.4
        ax.plot([r["l"] for r in Bd], np.clip([r["z_pc"] for r in Bd], -zl, zl), "o", mfc="none", mec="0.6",
                label="rejected (arm not sampled on both sides / width at limit)")
        ax.set_ylim(-zl, zl)
    ax.legend(fontsize=8, loc="upper right")
    ax.axhline(0, color="k", lw=.5); ax.grid(alpha=.3)
    s_ = summary[key]
    ax.set_title(f"height where the fit is usable ({s_['n_good']} of {s_['n_all']} longitudes)\nan error of 1° in latitude is {1e3 * min(r['d'] for r in rows) * np.radians(1):.0f}–{1e3 * max(r['d'] for r in rows) * np.radians(1):.0f} pc here: rough values" if s_["height_measured"] else
                 "HEIGHT NOT MEASURED\n" + WHY_NOT[key], fontsize=10, color="k" if s_["height_measured"] else "C3")
    ax.set_xlabel("Galactic longitude l [°]"); ax.set_ylabel("z above plane [pc]")
for k in range(len(keys), 3):
    axs[0, k].axis("off"); axs[1, k].axis("off")
fig.suptitle("How each arm's height is measured: the arm's emission across the drift tracks' latitudes, beam-limited",
             fontsize=13, weight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "arms3d_heights.png"), dpi=100, bbox_inches="tight"); plt.close(fig)
print("saved PNGs")

# ------------------------------------------------------------------ 6. interactive plotly
import plotly.graph_objects as go
tr = []
rr = np.linspace(0.2, 22, 12); RRn, PHn = np.meshgrid(rr, TH[::4], indexing="ij")
px, py = P(RRn * np.cos(PHn), RRn * np.sin(PHn))
tr.append(go.Surface(x=px, y=py, z=0 * px, surfacecolor=0 * px, colorscale=[[0, "#1f4f8f"], [1, "#1f4f8f"]], opacity=0.35,
                     showscale=False, name="plane of the Galaxy (drawn flat)", showlegend=True, hoverinfo="skip"))
o = np.where(lab == "")[0]; o = o[np.argsort(W[o])[-12000:]]
xx, yy = P(X[o], Y[o])
tr.append(go.Scatter3d(x=xx, y=yy, z=Z[o] * ZX, mode="markers", name="other HI (your spectra)",
                       marker=dict(size=1.5, color="#8fb8ff", opacity=.25),
                       text=[f"l={a:.0f}° b={c:.0f}° v={e:.0f} km/s" for a, c, e in zip(LL[o], BB[o], VVp[o])], hoverinfo="text"))
for key in ("outer_arm", "perseus", "sagittarius"):
    s_ = np.where(lab == key)[0]
    if not len(s_):
        continue
    s_ = s_[np.argsort(W[s_])[-3000:]]
    xx, yy = P(X[s_], Y[s_])
    tr.append(go.Scatter3d(x=xx, y=yy, z=Z[s_] * ZX, mode="markers", name=ARMS[key][0],
                           marker=dict(size=2.6, color=ARMS[key][1], opacity=.7),
                           text=[f"{ARMS[key][0]}<br>l={a:.0f}° b={c:+.0f}° v={e:.0f} km/s<br>z={zz*1e3:+.0f} pc"
                                 for a, c, e, zz in zip(LL[s_], BB[s_], VVp[s_], Z[s_])], hoverinfo="text"))
for key, t in tubes.items():
    xx, yy = P(t["X"], t["Y"])
    hm = summary[key]["height_measured"]
    tr.append(go.Scatter3d(x=xx, y=yy, z=t["Z"] * ZX, mode="lines", line=dict(color=ARMS[key][1], width=14 if hm else 6, dash="solid" if hm else "dash"),
                           name=ARMS[key][0] + (" – centre at its measured height" if hm else " – in the plane (height not measured)"),
                           hovertext=[f"{ARMS[key][0]}<br>z = {z * 1e3:+.0f} pc (rough)" if hm else f"{ARMS[key][0]}<br>height not measured" for z in t["Z"]],
                           hoverinfo="text"))
sx, sy = P(R0, 0)
if ANNOTATE:   # arm names on the tubes
    for key, t in tubes.items():
        m_ = len(t["X"]) // 2; xx, yy = P(t["X"][m_], t["Y"][m_])
        tr.append(go.Scatter3d(x=[xx], y=[yy], z=[t["Z"][m_] * ZX + 1.0], mode="text", text=[ARMS[key][0]],
                               textfont=dict(color=ARMS[key][1], size=13), showlegend=False, hoverinfo="skip"))
tr.append(go.Scatter3d(x=[sx], y=[sy], z=[0], mode="markers+text", text=["Sun"], textposition="bottom center", name="Sun",
                       marker=dict(size=7, color="#ffe680", symbol="diamond"), textfont=dict(color="#ffe680"),
                       hoverinfo="text", hovertext=SUN_TEXT.replace("\n", "<br>")))
tr.append(go.Scatter3d(x=[0], y=[0], z=[0], mode="markers+text", text=["Sgr A*"], textposition="top center", hoverinfo="name",
                       marker=dict(size=5, color="#ffd9a0"), name="Galactic centre", textfont=dict(color="#ffd9a0")))
tr.append(go.Scatter3d(x=R0 * np.cos(TH), y=R0 * np.sin(TH), z=0 * TH, mode="lines", line=dict(color="#ffe680", dash="dot"),
                       name="the Sun's orbit", hoverinfo="name"))
if ANNOTATE:     # rings and longitudes
    for k, r in enumerate(RINGS):
        x_, y_ = P(r * np.cos(TH), r * np.sin(TH))
        tr.append(go.Scatter3d(x=x_, y=y_, z=0 * TH, mode="lines", line=dict(color="#8d97ab", width=2), legendgroup="rings",
                               name="distance rings and longitudes", showlegend=k == 0, hoverinfo="text", hovertext=f"{r} kpc from the Galactic centre"))
        x_, y_ = P(r * np.cos(np.radians(-62)), r * np.sin(np.radians(-62)))
        tr.append(go.Scatter3d(x=[x_], y=[y_], z=[0.3], mode="text", text=[f"{r} kpc"], textfont=dict(color=MUTED, size=11),
                               legendgroup="rings", showlegend=False, hoverinfo="skip"))
    for lon in (0, 90, 180, 270):
        x_, y_ = P(*spoke(lon, max(RINGS)))
        tr.append(go.Scatter3d(x=[sx, x_], y=[sy, y_], z=[0, 0], mode="lines+text", text=["", f"l = {lon}°"], textfont=dict(color="#ffe680", size=12),
                               line=dict(color="#ffe680", width=2, dash="dash"), legendgroup="rings", showlegend=False,
                               hoverinfo="text", hovertext=f"Galactic longitude l = {lon}°"))
fig = go.Figure(tr)
ax_ = dict(backgroundcolor=BG, gridcolor="#1d2740", color=MUTED, showspikes=False)
fig.update_layout(
    title=dict(text="The Milky Way's arms in 3D from Ptarmigan Array LRO-H1 spectra"
               f"<br><sup>drag to rotate · scroll to zoom · click legend items to hide/show · heights exaggerated ×{ZX:.0f} · "
               "the warp and the thickness of the layer are not measured, so the plane is flat</sup>", x=0.5, font=dict(color=FG)),
    paper_bgcolor=BG, font=dict(color=FG),
    scene=dict(xaxis=dict(title="kpc", range=[-21, 21], **ax_), yaxis=dict(title="kpc", range=[-21, 21], **ax_),
               zaxis=dict(title=f"z ×{ZX:.0f} [kpc]", range=[-7, 7], **ax_), aspectmode="manual",
               aspectratio=dict(x=1, y=1, z=0.35), camera=dict(eye=dict(x=0.6, y=-1.5, z=0.8))),
    legend=dict(bgcolor="rgba(14,21,38,0.8)", bordercolor="#3a4560", borderwidth=1, itemsizing="constant", font=dict(size=10), x=0.0, y=0.0, xanchor="left", yanchor="bottom"),
    margin=dict(l=0, r=0, t=70, b=0))
html_path = os.path.join(FIG, "milky_way_arms_3d.html")
fig.write_html(html_path, include_plotlyjs=True, full_html=True)
from stacked_spectra import add_stack_link      # V1.3: link to the stacked-spectra 3D view (figures/stacked/, report/stacked/)
add_stack_link(html_path, "stacked/stacked_l_3d.html")
rep_dir = os.path.join(HERE, "report")
if os.path.isdir(rep_dir):
    import shutil
    shutil.copyfile(html_path, os.path.join(rep_dir, "milky_way_arms_3d.html"))
print("saved", html_path, f"{os.path.getsize(html_path)/1e6:.1f} MB")
