# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.3_171226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 12: 3D maps of the Milky Way's arms from the LRO-H1 spectra.

1. Every spectrum channel is placed in 3D with a kinematic distance (flat rotation curve at V0):
   gas beyond the solar circle has a unique distance; inner-Galaxy gas is used only at its
   tangent point. Height above the plane is z = d tan b.
2. Points close (in l and v) to the arm ridges found by step11 are labelled by arm.
3. Each arm's latitude profile is fitted to measure its height above/below the plane.
4. The neural model supplies the warped, flaring gas layer for context.

Outputs (figures/):
  arms3d_oblique.png       – 3D view of the arms on the warped HI layer
  arms3d_views.png         – the same from four directions (top, two edge-on, oblique)
  arms3d_gas_layer.png     – the neural model's flaring, warped HI layer in 3D
  arms3d_heights.png       – the latitude measurements behind each arm's height
  milky_way_arms_3d.html   – interactive 3D map (rotate/zoom in any browser)
  cache/arms3d.json        – measured arm heights
The 3D maps carry labelled callouts (rotation velocity & enclosed mass, Sun, Sgr A*, warp, flaring,
distance rings, longitude spokes, solar circle; helpers shared with step13_surface3d.py).
Usage: python step12_arms3d.py [--no-annotate]   (needs step11's cache/arms.json)
       env MW3D_ANNOTATE=0/1 sets the default of the module-level ANNOTATE flag.
"""
import os, json, glob, argparse
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

from galaxy_model import load_model, R0, V0_ADOPTED, HERE, BEAM_FWHM
from step13_surface3d import annotate_mpl, annotate_plotly, _env_flag

ANNOTATE = _env_flag("MW3D_ANNOTATE", True)     # module-level switch (GUI / env MW3D_ANNOTATE=0/1)
if __name__ == "__main__":
    _ap = argparse.ArgumentParser(description="Step 12: 3D maps of the Milky Way's arms")
    _ap.add_argument("--no-annotate", action="store_true", help="draw the 3D maps without labelled callouts")
    if _ap.parse_known_args()[0].no_annotate:
        ANNOTATE = False

C = os.path.join(HERE, "cache"); FIG = os.path.join(HERE, "figures")
V0 = V0_ADOPTED
ZX = 5.0                                     # vertical exaggeration in the 3D views
BG, FG, MUTED = "#070b16", "#e8ecf4", "#9aa6bd"
ARMS = {  # key in arms.json, label, colour
    "outer_arm": ("Outer arm", "#ffb347"),
    "perseus": ("Perseus arm", "#ff5e7a"),
    "sagittarius": ("Sagittarius arm (tangent)", "#7dffb0"),
    "local": ("Local (Orion) arm", "#ffe680"),
}

p = np.load(os.path.join(C, "pix.npz"))
v, T, l, b, noise = p["v"], p["T"], p["l"], p["b"], p["noise"]
A = json.load(open(os.path.join(C, "arms.json")))
L = json.load(open(os.path.join(C, "laws.json")))
model = load_model(os.path.join(C, "galaxy_nn_seed0.pt"))
runs = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(C, "galaxy_nn_seed*.npz")))]
Rhi = L["R_supported"][1]

# ------------------------------------------------------------------ 1. spectra -> 3D points
lr = np.radians(l)[:, None]; br = np.radians(b)[:, None]; VV = v[None, :]
sl = np.sin(lr) * np.cos(br)
with np.errstate(divide="ignore", invalid="ignore"):
    Rg = R0 / (1 + VV / (V0 * sl))                                  # flat curve: v = V0 (R0/R - 1) sin l cos b
    disc = Rg ** 2 - (R0 * np.sin(lr)) ** 2
    dp = R0 * np.cos(lr) + np.sqrt(disc)                            # in-plane distance, far (R > R0) root
    # |dv/ds| for the T -> density conversion
    eps = 0.05
    R2 = np.sqrt(R0 ** 2 + (dp + eps) ** 2 - 2 * R0 * (dp + eps) * np.cos(lr))
    dvds = np.abs(V0 * (R0 / R2 - 1) * sl - VV) / eps
outer_ok = (Rg > R0 + 0.3) & (Rg < 24) & np.isfinite(dp) & (dp > 0.3) & (np.abs(np.sin(lr)) > 0.25) & (np.abs(VV) >= 10)
# inner Galaxy: tangent points only (|v - v_t| < 8 km/s, quadrant I)
vt = V0 * (1 - np.sin(lr)) * np.cos(br)
tan_ok = (np.degrees(lr) < 88) & (np.abs(VV - vt) < 8) & (VV > 10)
d = np.where(tan_ok, R0 * np.cos(lr), dp)
ok = (outer_ok | tan_ok) & (T > 3 * noise[:, None]) & (np.abs(b)[:, None] < 40)
dens = T * np.clip(np.nan_to_num(dvds, nan=1), 3, 60)
dens = np.where(tan_ok, T * 8.0, dens)

ii, jj = np.where(ok)
dd = d[ii, jj]
X = R0 - dd * np.cos(np.radians(l[ii])); Y = dd * np.sin(np.radians(l[ii]))
Z = dd * np.tan(np.radians(b[ii]))
W = dens[ii, jj]
keep = (np.abs(b[ii]) < BEAM_FWHM) & (np.abs(Z) < 1.2) & ~(tan_ok[ii, jj] & (np.abs(b[ii]) > 5))
ii, jj, dd, X, Y, Z, W = ii[keep], jj[keep], dd[keep], X[keep], Y[keep], Z[keep], W[keep]
LL, VVp, BB = l[ii], v[jj], b[ii]
print(f"3D points: {len(W):,}")

# ------------------------------------------------------------------ 2. label points by arm
lab = np.full(len(W), "", object)
for key in ("outer_arm", "perseus"):
    a = A[key]; la, va = np.array(a["l"]), np.array(a["v"])
    near = (LL >= la.min() - 2) & (LL <= la.max() + 2)
    vr = np.interp(LL, la, va)
    lab[near & (np.abs(VVp - vr) < 9) & ~tan_ok[ii, jj]] = key
s1, s2 = A["sagittarius_tangent_l"]
lab[tan_ok[ii, jj] & (LL >= s1 - 2) & (LL <= s2 + 2)] = "sagittarius"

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
summary["perseus"]["note"] = f"no plane crossing at l=116-130: tracks only reach |b|>={perseus_bmin:.1f} deg, so only the sign of z is reliable"
json.dump({"summary": summary, "rows": heights, "vertical_exaggeration": ZX}, open(os.path.join(C, "arms3d.json"), "w"), indent=1)
for k, s_ in summary.items():
    print(k, {kk: (round(vv) if isinstance(vv, float) else vv) for kk, vv in s_.items()})

# arm centre lines: ridge positions at the measured height (smoothed); model mid-plane for comparison
from scipy.ndimage import gaussian_filter1d as _gf
tubes = {}
for key in ("outer_arm", "perseus", "sagittarius"):
    G = [r for r in heights.get(key, []) if r["good"]]
    if not G:
        continue
    if key == "sagittarius":
        lc = np.radians(np.mean([r["l"] for r in G])); dk = R0 * np.cos(lc)
        Xt0, Yt0 = R0 - dk * np.cos(lc), dk * np.sin(lc)
        tx_, ty_ = -np.sin(lc), -np.cos(lc)                    # tangent direction (perpendicular to line of sight)
        u_ = np.linspace(-1.2, 1.2, 9)
        Xt, Yt = Xt0 + u_ * tx_, Yt0 + u_ * ty_
        Zt = np.full_like(u_, G[0]["z_pc"] / 1e3)
    else:
        a = A[key]
        lr_ = np.radians(np.array(a["l"])); dk = np.array(a["d_flat"]) if "d_flat" in a else None
        if dk is None:
            Rr = np.array(a["R_flat"]); dk = R0 * np.cos(lr_) + np.sqrt(Rr ** 2 - (R0 * np.sin(lr_)) ** 2)
        Xt, Yt = R0 - dk * np.cos(lr_), dk * np.sin(lr_)
        zg = np.interp(a["l"], [r["l"] for r in G], [r["z_pc"] / 1e3 for r in G])
        Zt = _gf(zg, 1.5) if len(zg) > 4 else zg
    with torch.no_grad():
        Rt = torch.tensor(np.hypot(Xt, Yt), dtype=torch.float32)
        zm = model.z0(Rt, torch.tensor(Xt, dtype=torch.float32), torch.tensor(Yt, dtype=torch.float32)).numpy()
        ht = model.h(Rt).numpy() * 0.8814
    tubes[key] = dict(X=Xt, Y=Yt, Z=Zt, Zmodel=zm, H=ht)
    summary.setdefault(key, {})["model_midplane_z_pc"] = float(np.mean(zm) * 1e3)
json.dump({"summary": summary, "rows": heights, "vertical_exaggeration": ZX}, open(os.path.join(C, "arms3d.json"), "w"), indent=1)

# ------------------------------------------------------------------ 4. neural-model layer (mid-plane & thickness)
with torch.no_grad():
    rr = torch.linspace(0.5, Rhi, 56); ph = torch.linspace(-np.pi, np.pi, 121)
    RRm, PPm = torch.meshgrid(rr, ph, indexing="ij")
    Xm, Ym = RRm * torch.cos(PPm), RRm * torch.sin(PPm)
    z0m = model.z0(RRm, Xm, Ym).numpy()
    hm = model.h(RRm).numpy() * 0.8814                          # sech^2 HWHM
    Sm = (model.Sigma(RRm) * torch.exp(model.mxy(Xm, Ym))).numpy()
Xm, Ym, RRn = Xm.numpy(), Ym.numpy(), RRm.numpy()


def zfun12(Xa, Ya):
    """Mid-plane height [kpc] of the plotted model sheet (seed 0), used to place the callouts."""
    Xa, Ya = np.broadcast_arrays(np.asarray(Xa, float), np.asarray(Ya, float))
    with torch.no_grad():
        Xt = torch.tensor(Xa.reshape(-1), dtype=torch.float32); Yt = torch.tensor(Ya.reshape(-1), dtype=torch.float32)
        return model.z0(torch.hypot(Xt, Yt), Xt, Yt).numpy().reshape(Xa.shape)


ANN = dict(zfun=zfun12, rings=(5, 10, 15, 20), zclip=(-6, 6), markers=False)
Sm = Sm / np.interp(R0, rr.numpy(), Sm.mean(1)) * L["Sigma_HI_R0_Msun_pc2"]


# plot frame (as step11): view from NGP, GC at origin, Sun at bottom: (x, y) = (-Y, -X)
def P(Xa, Ya):
    return -np.asarray(Ya), -np.asarray(Xa)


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


def draw_scene(ax, layer_alpha=0.55, pts=True, labels=True, envelope=False):
    px, py = P(Xm, Ym)
    cm = plt.get_cmap("Blues_r")
    col = cm(np.clip(np.log10(np.maximum(Sm, 0.3)) / np.log10(30), 0, 1) * 0.85)
    col[..., 3] = layer_alpha * np.clip((RRn - 0.5) / 2, 0, 1) * np.where(RRn > Rhi, 0.35, 1)
    ax.plot_surface(px, py, z0m * ZX, facecolors=col, rstride=1, cstride=1, lw=0, antialiased=False, shade=False, zorder=1)
    if envelope:
        for sgn in (1, -1):
            ax.plot_wireframe(px, py, np.clip(z0m + sgn * hm, -1.2, 1.2) * ZX, rstride=6, cstride=8, color="#5ec8ff", lw=.3, alpha=.35)
    # Sun, GC
    sx, sy = P(R0, 0)
    ax.scatter([sx], [sy], [L["z_sun_pc"][0] / 1e3 * ZX], marker="*", s=260, c="#ffe680", edgecolors="k", depthshade=False, zorder=10)
    ax.scatter([0], [0], [0], marker="o", s=60, c="#ffd9a0", depthshade=False, zorder=10)
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(R0 * np.cos(th), R0 * np.sin(th), 0 * th, color="#ffe680", lw=.6, ls=":", alpha=.6)
    if not pts:
        return
    # unlabelled HI
    o = lab == ""
    sel = np.where(o)[0]
    sel = sel[np.argsort(W[sel])[-9000:]]
    xx, yy = P(X[sel], Y[sel])
    ax.scatter(xx, yy, Z[sel] * ZX, s=1.2, c="#8fb8ff", alpha=.18, lw=0, depthshade=False)
    for key in ("outer_arm", "perseus", "sagittarius"):
        sel = np.where(lab == key)[0]
        if not len(sel):
            continue
        sel = sel[np.argsort(W[sel])[-2500:]]
        xx, yy = P(X[sel], Y[sel])
        ax.scatter(xx, yy, Z[sel] * ZX, s=4, c=ARMS[key][1], alpha=.55, lw=0, depthshade=False, label=ARMS[key][0])
    for key, t in tubes.items():
        xx, yy = P(t["X"], t["Y"])
        ax.plot(xx, yy, t["Z"] * ZX, color=ARMS[key][1], lw=7, alpha=.9, solid_capstyle="round", zorder=8)
        ax.plot(xx, yy, t["Z"] * ZX, color="white", lw=1.2, alpha=.9, zorder=9)
        ax.plot(xx, yy, t["Zmodel"] * ZX, color=ARMS[key][1], lw=1.2, ls="--", alpha=.9, zorder=8)
        for sgn in (1, -1):
            ax.plot(xx, yy, np.clip(t["Z"] + sgn * t["H"], -1.2, 1.2) * ZX, color=ARMS[key][1], lw=.6, alpha=.5, zorder=8)
    # local arm: gas around the Sun (distance not measurable at ~0 km/s) – shown as the model's local layer
    u = np.linspace(0, 2 * np.pi, 30); w_ = np.linspace(0, np.pi, 15)
    hl = L["HWHM_R0_pc"] / 1e3
    ex = 1.2 * np.outer(np.cos(u), np.sin(w_)); ey = 2.0 * np.outer(np.sin(u), np.sin(w_)); ez = hl * np.outer(np.ones_like(u), np.cos(w_))
    sx, sy = P(R0, 0)
    ax.plot_surface(sx + ex, sy + ey, ez * ZX, color=ARMS["local"][1], alpha=.25, lw=0, shade=False)
    if labels:
        for key, (txt, colr) in ARMS.items():
            sel = np.where(lab == key)[0] if key != "local" else []
            if key == "local":
                xt, yt, zt = sx + 1.5, sy - 3.5, -3.5
            elif key in tubes:
                t = tubes[key]; m_ = len(t["X"]) // 2
                xt, yt = P(t["X"][m_], t["Y"][m_]); zt = t["Z"][m_] * ZX + (2.0 if key != "perseus" else -2.2)
            else:
                continue
            ax.text(xt, yt, zt, txt, color=colr, fontsize=9, weight="bold", ha="left" if key == "local" else "center")


fig = plt.figure(figsize=(16, 11), facecolor=BG)
ax = fig.add_subplot(111, projection="3d", computed_zorder=False); style3d(ax)
draw_scene(ax)
ax.view_init(elev=24, azim=-62)
if ANNOTATE:
    annotate_mpl(ax, level="full", info_xy=(0.0, 0.88), right_col=(0.83, 0.80, 0.36), left_col=(0.0, 0.62, 0.30), **ANN)
ax.text2D(0.5, 0.95, "The Milky Way's arms in 3D, from your LRO-H1 spectra", transform=ax.transAxes, ha="center",
          fontsize=17, weight="bold", color=FG)
ax.text2D(0.5, 0.915, f"dots: your HI placed by velocity (flat curve 236 km/s) and latitude  ·  thick tubes: arm centre at its measured height, "
          f"thin lines ± layer half-thickness  ·  dashed: model warp along the arm  ·  blue sheet: model mid-plane  ·  heights ×{ZX:.0f}",
          transform=ax.transAxes, ha="center", fontsize=10, color=MUTED)
lg = ax.legend(loc="lower left", fontsize=9, facecolor="#0e1526", edgecolor="#3a4560", labelcolor=FG, markerscale=4)
fig.savefig(os.path.join(FIG, "arms3d_oblique.png"), dpi=110, facecolor=BG, bbox_inches="tight"); plt.close(fig)

fig = plt.figure(figsize=(18, 13), facecolor=BG)
views = [("From above (north Galactic pole)", 89, -90), ("Edge-on, looking from the Sun's side", 0, -90),
         ("Edge-on, looking along the Sun–centre line", 0, 0), ("Oblique, from beyond the outer disc", 28, 120)]
for k, (ttl, el, az) in enumerate(views):
    ax = fig.add_subplot(2, 2, k + 1, projection="3d", computed_zorder=False); style3d(ax)
    draw_scene(ax, labels=(k == 0) if ANNOTATE else (k in (0, 3)))
    ax.view_init(elev=el, azim=az); ax.set_title(ttl, color=FG, fontsize=12)
    if ANNOTATE and k in (0, 3):      # edge-on panels stay clean (labels would pile up along the line of sight)
        annotate_mpl(ax, level="light", fs=7, **ANN)
fig.suptitle(f"The arms from four directions (heights ×{ZX:.0f})", color=FG, fontsize=16, weight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "arms3d_views.png"), dpi=100, facecolor=BG, bbox_inches="tight"); plt.close(fig)

fig = plt.figure(figsize=(16, 10), facecolor=BG)
ax = fig.add_subplot(111, projection="3d", computed_zorder=False); style3d(ax)
draw_scene(ax, layer_alpha=.8, pts=False, envelope=True)
for key in ("outer_arm", "perseus"):
    rows = heights[key]
    if not rows:
        continue
    a = A[key]
    for r in [r for r in rows if r["good"]]:
        lrad = np.radians(r["l"])
        Xa, Ya = R0 - r["d"] * np.cos(lrad), r["d"] * np.sin(lrad)
        xa, ya = P(Xa, Ya)
        ax.plot([xa, xa], [ya, ya], [0, r["z_pc"] / 1e3 * ZX], color=ARMS[key][1], lw=1.5)
        ax.scatter([xa], [ya], [r["z_pc"] / 1e3 * ZX], color=ARMS[key][1], s=25, depthshade=False)
ax.view_init(elev=18, azim=-70)
if ANNOTATE:
    annotate_mpl(ax, level="full", info_xy=(0.0, 0.88), right_col=(0.83, 0.80, 0.36), left_col=(0.0, 0.62, 0.30), **ANN)
ax.text2D(0.5, 0.95, "The HI layer in 3D: the neural model's warped mid-plane and its flaring thickness",
          transform=ax.transAxes, ha="center", fontsize=15, weight="bold", color=FG)
_fl = L["flaring_laws"][0]
_fl_txt = (f"h ∝ (R/R0)^{_fl['params'][1]:.2f}" if _fl["name"] == "power law" else
           f"growing ×e every {_fl['params'][1]:.1f} kpc" if _fl["name"] == "exponential flare" else _fl["name"])
ax.text2D(0.5, 0.915, f"wire mesh = ± half-thickness ({L['HWHM_R0_pc']:.0f} pc at the Sun, {_fl_txt})  ·  "
          f"stalks = arm heights measured from latitude (orange Outer, red Perseus)  ·  heights ×{ZX:.0f}",
          transform=ax.transAxes, ha="center", fontsize=10, color=MUTED)
fig.savefig(os.path.join(FIG, "arms3d_gas_layer.png"), dpi=110, facecolor=BG, bbox_inches="tight"); plt.close(fig)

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
        zl = max(abs(r["z_pc"]) + r["z_err_pc"] for r in G) * 1.4
        ax.plot([r["l"] for r in Bd], np.clip([r["z_pc"] for r in Bd], -zl, zl), "o", mfc="none", mec="0.6",
                label="rejected (arm not sampled on both sides / width at limit)")
        ax.set_ylim(-zl, zl)
    ax.legend(fontsize=8, loc="upper right")
    ax.axhline(0, color="k", lw=.5); ax.grid(alpha=.3)
    s_ = summary[key]
    ax.set_title(f"mean height z = {s_['z_mean_pc']:+.0f} pc ({s_['n_good']} of {s_['n_all']} longitudes usable)\nthickness not resolved by the beam (< {s_['thickness_upper_limit_pc']:.0f} pc)", fontsize=10)
    ax.set_xlabel("Galactic longitude l [°]"); ax.set_ylabel("z above plane [pc]")
    if key == "perseus":
        ax.text(0.5, 0.06, f"tracks reach only |b| ≥ {perseus_bmin:.1f}° here:\nthe sign (south) is reliable, the size is not",
                transform=ax.transAxes, ha="center", fontsize=9, color="C3")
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
px, py = P(Xm, Ym)
tr.append(go.Surface(x=px, y=py, z=z0m * ZX, surfacecolor=np.log10(np.maximum(Sm, 0.3)), colorscale="Blues", reversescale=True,
                     opacity=0.55, showscale=False, name="HI mid-plane (model)", hoverinfo="skip"))
tr.append(go.Surface(x=px, y=py, z=(z0m + hm) * ZX, surfacecolor=0 * px, colorscale=[[0, "#5ec8ff"], [1, "#5ec8ff"]],
                      opacity=0.10, showscale=False, name="upper edge of HI layer", hoverinfo="skip", visible="legendonly", showlegend=True))
tr.append(go.Surface(x=px, y=py, z=(z0m - hm) * ZX, surfacecolor=0 * px, colorscale=[[0, "#5ec8ff"], [1, "#5ec8ff"]],
                      opacity=0.10, showscale=False, name="lower edge of HI layer", hoverinfo="skip", visible="legendonly", showlegend=True))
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
    s_ = summary[key]
    tr.append(go.Scatter3d(x=xx, y=yy, z=t["Z"] * ZX, mode="lines", line=dict(color=ARMS[key][1], width=14),
                           name=f"{ARMS[key][0]} – centre at measured height (mean {s_['z_mean_pc']:+.0f} pc)",
                           hovertext=[f"{ARMS[key][0]}<br>z = {z*1e3:+.0f} pc (measured)<br>model warp here {zm*1e3:+.0f} pc"
                                      for z, zm in zip(t["Z"], t["Zmodel"])], hoverinfo="text"))
    tr.append(go.Scatter3d(x=xx, y=yy, z=t["Zmodel"] * ZX, mode="lines", line=dict(color=ARMS[key][1], width=4, dash="dash"),
                           name=f"{ARMS[key][0]} – model mid-plane along the arm", hoverinfo="name", visible="legendonly"))
sx, sy = P(R0, 0)
u = np.linspace(0, 2 * np.pi, 24); w_ = np.linspace(0, np.pi, 12); hl = L["HWHM_R0_pc"] / 1e3
if ANNOTATE:   # arm names on the tubes
    for key, t in tubes.items():
        m_ = len(t["X"]) // 2; xx, yy = P(t["X"][m_], t["Y"][m_])
        tr.append(go.Scatter3d(x=[xx], y=[yy], z=[t["Z"][m_] * ZX + 1.0], mode="text", text=[ARMS[key][0]],
                               textfont=dict(color=ARMS[key][1], size=13), showlegend=False, hoverinfo="skip"))
tr.append(go.Surface(x=sx + 1.2 * np.outer(np.cos(u), np.sin(w_)), y=sy + 2.0 * np.outer(np.sin(u), np.sin(w_)),
                     z=hl * ZX * np.outer(np.ones_like(u), np.cos(w_)), colorscale=[[0, "#ffe680"], [1, "#ffe680"]],
                     opacity=.3, showscale=False, name="Local (Orion) arm gas", showlegend=True, hoverinfo="name"))
if ANNOTATE:     # Sun, Sgr A*, solar circle, rings, spokes, rotation/mass, warp, flaring (with hover text)
    tr += annotate_plotly(zfun=zfun12, rings=(5, 10, 15, 20))
else:
    tr.append(go.Scatter3d(x=[sx], y=[sy], z=[0], mode="markers+text", text=["Sun"], textposition="top center",
                           marker=dict(size=7, color="#ffe680", symbol="diamond"), name="Sun", textfont=dict(color="#ffe680")))
    tr.append(go.Scatter3d(x=[0], y=[0], z=[0], mode="markers+text", text=["Sgr A*"], textposition="top center",
                           marker=dict(size=5, color="#ffd9a0"), name="Galactic centre", textfont=dict(color="#ffd9a0")))
    th = np.linspace(0, 2 * np.pi, 200)
    tr.append(go.Scatter3d(x=R0 * np.cos(th), y=R0 * np.sin(th), z=0 * th, mode="lines", line=dict(color="#ffe680", dash="dot"),
                           name="solar circle", hoverinfo="name"))
fig = go.Figure(tr)
ax_ = dict(backgroundcolor=BG, gridcolor="#1d2740", color=MUTED, showspikes=False)
fig.update_layout(
    title=dict(text="The Milky Way's arms in 3D from Ptarmigan Array LRO-H1 spectra"
               f"<br><sup>drag to rotate · scroll to zoom · click legend items to hide/show · heights exaggerated ×{ZX:.0f} · "
               "view from the north Galactic pole has the Sun at the bottom</sup>", x=0.5, font=dict(color=FG)),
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
