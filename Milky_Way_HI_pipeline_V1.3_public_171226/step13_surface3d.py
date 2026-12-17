# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.3_171226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 13: 3D outline map of the Milky Way's HI disc - the surface of the gas layer.

The "surface" is the neural model's HI disc: its warped mid-plane z0(R, phi) plus the upper and lower
boundaries of the gas layer (z0 +- HWHM, HWHM = 0.8814 h(R) for the sech^2 profile, i.e. the flaring),
closed by an outer edge.  Two versions are drawn:

  * WITHOUT extrapolation - the surface only where the observed spectra place gas.  The coverage is
    built with the same kinematic placement as step12 (outer-disc far distances + inner-Galaxy tangent
    points from cache/pix.npz), histogrammed on an X-Y grid, smoothed, thresholded and limited to the
    data-supported radii R_supported of cache/laws.json.  Gaps are left where there is no data and
    the outline of the covered region is drawn.
  * WITH extrapolation - the model's surface over the whole disc out to R_EXT = 25 kpc, all azimuths.
    Extrapolated parts are grey and faint; data-supported parts keep the height colours.  The
    ensemble spread (std over galaxy_nn_seed*.pt) of the mid-plane height is shown as an inset map.

The mid-plane / thickness are the mean over the neural ensemble (cache/galaxy_nn_seed*.pt).

Outputs (figures/):
  galaxy_surface3d_data.png          - surface without extrapolation
  galaxy_surface3d_extrapolated.png  - surface with extrapolation (+ ensemble spread inset)
  galaxy_surface3d_compare.png       - both side by side from three viewing angles
  milky_way_surface_3d.html          - interactive plotly map, both versions as legend-toggle traces
                                       (also copied to report/)

Annotations (rotation velocity, enclosed mass, Sun, Sgr A*, arms, warp, flaring, distance rings,
longitude spokes, solar circle) use only numbers from cache/laws.json and the cached neural ensemble.
The helpers facts(), annotate_mpl() and annotate_plotly() are also used by step12_arms3d.py.

Usage: python step13_surface3d.py [--extrapolate both|on|off] [--no-annotate]
       env MW3D_ANNOTATE=0/1 sets the default of the module-level ANNOTATE flag.
"""
import os, sys, json, glob, argparse, shutil
import numpy as np

from galaxy_model import R0, V0_ADOPTED, HERE, BEAM_FWHM, gauge_fix


def _env_flag(name, default):
    s = os.environ.get(name)
    if s is None or not s.strip():
        return default
    return s.strip().lower() not in ("0", "false", "no", "off")


ANNOTATE = _env_flag("MW3D_ANNOTATE", True)     # module-level switch (GUI / env MW3D_ANNOTATE=0/1)

C = os.path.join(HERE, "cache"); FIG = os.path.join(HERE, "figures"); REP = os.path.join(HERE, "report")
ZX = 5.0                                     # vertical exaggeration (same as step12)
VIEW = (28, -112)                            # (elev, azim) of the main oblique view
BG, FG, MUTED = "#070b16", "#e8ecf4", "#9aa6bd"
G_KPC = 4.30091e-6                           # kpc (km/s)^2 / Msun (as step6)
HWHM_FAC = 0.8814                            # sech^2 HWHM / h (as step6/step12)
R_EXT = 25.0                                 # outer radius of the extrapolated surface
ARM_STYLE = {"outer_arm": ("Outer arm", "#ffb347"), "perseus": ("Perseus arm", "#ff5e7a"),
             "sagittarius": ("Sagittarius arm (tangent)", "#7dffb0"), "local": ("Local (Orion) arm", "#ffe680")}
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def P(Xa, Ya):
    """Plot frame (as step11/12): view from the NGP, GC at origin, Sun at the bottom."""
    return -np.asarray(Ya), -np.asarray(Xa)


def msun(M, err=None):
    e = int(np.floor(np.log10(M)))
    nd = 2 if (err is not None and err / 10 ** e < 0.1) else 1
    s = f"{M / 10 ** e:.{nd}f}"
    if err is not None:
        s = f"({s} ± {err / 10 ** e:.{nd}f})"
    return f"{s}×10{str(e).translate(SUP)} M☉"


def _wrap(f):
    """Make a 2D interpolator f(X, Y) broadcast and return arrays of the input shape (0-d for scalars)."""
    def g(X, Y):
        X, Y = np.broadcast_arrays(np.asarray(X, float), np.asarray(Y, float))
        return np.asarray(f(X.reshape(-1), Y.reshape(-1)), float).reshape(X.shape)
    return g


# ====================================================================== facts from the cache
_F = None


def facts():
    """All numbers that are printed on the maps, taken from cache/laws.json and the cached ensemble."""
    global _F
    if _F is not None:
        return _F
    from scipy.interpolate import RegularGridInterpolator
    L = json.load(open(os.path.join(C, "laws.json")))
    A = json.load(open(os.path.join(C, "arms.json")))
    runs = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(C, "galaxy_nn_seed*.npz")))]
    R = runs[0]["R"]
    V = gauge_fix(np.array([r["V"] for r in runs]), R)            # same gauge as step6
    Hw = np.array([r["h"] for r in runs]) * HWHM_FAC                # HWHM [kpc]
    Rlo, Rhi = (float(x) for x in L["R_supported"])
    n = len(runs)
    at = lambda arr, r: np.array([np.interp(r, R, a) for a in arr])
    sd = lambda a: float(np.std(a, ddof=1)) if len(a) > 1 else None
    rc = []
    for r in (4.0, R0, 12.0, 16.0, Rhi):
        v_ = at(V, r); M = v_ ** 2 * r / G_KPC
        e = dict(R=float(r), V=float(v_.mean()), Ve=sd(v_), M=float(M.mean()), Me=sd(M),
                 supported=bool(Rlo - 1e-6 <= r <= Rhi + 1e-6),
                 src="neural ensemble, V gauge-fixed to V0 (step6); M(<R) = V²R/G")
        if abs(r - R0) < 1e-6:
            e.update(V=L["V0_adopted"][0], Ve=L["V0_adopted"][1], M=L["M_enc_R0"][0], Me=L["M_enc_R0"][1],
                     src="laws.json: V0_adopted, M_enc_R0")
        elif abs(r - L["R_max_supported"]) < 0.05:
            e.update(M=L["M_enc_Rmax"][0], Me=L["M_enc_Rmax"][1], src="V: ensemble; M: laws.json M_enc_Rmax")
        rc.append(e)
    # warp: ensemble-mean mid-plane z0 (npz 'warp' = model z0 on the xs grid), extremes inside R_supported
    xs = runs[0]["xs"]; XX, YY = np.meshgrid(xs, xs, indexing="ij"); RR = np.hypot(XX, YY)
    wm = np.mean([r["warp"] for r in runs], 0)
    ins = RR <= Rhi
    imax = np.argmax(np.where(ins, wm, -np.inf)); imin = np.argmin(np.where(ins, wm, np.inf))
    wpt = lambda i: dict(z=float(wm.ravel()[i]), X=float(XX.ravel()[i]), Y=float(YY.ravel()[i]),
                         R=float(RR.ravel()[i]), phi=float(np.degrees(np.arctan2(YY.ravel()[i], XX.ravel()[i]))))
    interp = RegularGridInterpolator((xs, xs), wm, bounds_error=False, fill_value=None)
    zfun = _wrap(lambda X, Y: interp(np.stack([X, Y], -1)))
    he = at(Hw, Rhi); hx = at(Hw, R_EXT)
    fl = L["flaring_laws"][0]
    _F = dict(L=L, A=A, n=n, Rlo=Rlo, Rhi=Rhi, rc=rc, zfun=zfun,
              sun=dict(R0=R0, V0=L["V0_adopted"][0], V0e=L["V0_adopted"][1],
                       zsun=L["z_sun_pc"][0], zsune=L["z_sun_pc"][1]),
              warp=dict(max=wpt(imax), min=wpt(imin), law=L.get("warp_law")),
              flare=dict(sun_pc=L["HWHM_R0_pc"], edge_pc=float(he.mean() * 1e3), edge_e_pc=(sd(he) or 0) * 1e3,
                         ext_pc=float(hx.mean() * 1e3), ext_e_pc=(sd(hx) or 0) * 1e3, law=fl))
    return _F


def flare_law_text(fl):
    if fl["name"] == "power law":
        return f"best law: h ∝ (R/R0)^{fl['params'][1]:.2f}"
    if fl["name"] == "exponential flare":
        return f"best law: h grows ×e every {fl['params'][1]:.1f} kpc"
    if fl["name"] == "linear":
        return f"best law: h rises {fl['params'][1] * 1e3:.0f} pc per kpc"
    return f"best law: {fl['name']}"


def info_lines(ext=False):
    F = facts(); w = F["warp"]; f = F["flare"]
    out = [f"Rotation & enclosed mass: neural ensemble (N={F['n']}), ± = ensemble spread;",
           f"  * = outside the data-supported radii {F['Rlo']:.1f}–{F['Rhi']:.1f} kpc (model only)",
           f"Warp (ensemble mid-plane, R ≤ {F['Rhi']:.1f} kpc): max {w['max']['z'] * 1e3:+.0f} pc at R = {w['max']['R']:.1f} kpc, "
           f"φ = {w['max']['phi']:.0f}°;", f"  min {w['min']['z'] * 1e3:+.0f} pc at R = {w['min']['R']:.1f} kpc, φ = {w['min']['phi']:.0f}°"]
    if w["law"]:
        out.append(f"  sine-law fit: ±{w['law']['z_at_Rmax_max_pc']:.0f} pc at {F['Rhi']:.1f} kpc, "
                   f"line of nodes φ = {w['law']['phi_node_deg']:.0f}° (rms {w['law']['rms_fit_pc']:.0f} pc)")
    out.append(f"Flaring, layer half-thickness (HWHM): {f['sun_pc']:.0f} pc at the Sun → "
               f"{f['edge_pc'] / 1e3:.2f} ± {f['edge_e_pc'] / 1e3:.2f} kpc at R = {F['Rhi']:.1f} kpc")
    if ext:
        out.append(f"  extrapolated: {f['ext_pc'] / 1e3:.2f} ± {f['ext_e_pc'] / 1e3:.2f} kpc at R = {R_EXT:.0f} kpc*")
    out.append(f"  ({flare_law_text(f['law'])})")
    out.append("φ: Galactocentric azimuth from the Sun direction toward l = 90°")
    return out


def rc_label(e, short=False):
    star = "" if e["supported"] else "*"
    ve = f" ± {e['Ve']:.0f}" if e["Ve"] is not None else ""
    if short:
        return f"{e['R']:.1f} kpc{star}: {e['V']:.0f}{ve} km/s, {msun(e['M'])}"
    return f"R = {e['R']:.1f} kpc{star}\nV = {e['V']:.0f}{ve} km/s\nM(<R) = {msun(e['M'], e['Me'])}"


def sun_label(level="full"):
    s = facts()["sun"]
    if level != "full":
        return "Sun"
    return (f"Sun   R0 = {s['R0']:.1f} kpc\nV0 = {s['V0']:.0f} ± {s['V0e']:.0f} km/s\n"
            f"z☉ = {s['zsun']:+.0f} ± {s['zsune']:.0f} pc\nM(<R0) = {msun(*_rc_at(R0))}\n"
            f"HI half-thickness {facts()['flare']['sun_pc']:.0f} pc")


def _rc_at(r):
    e = [e for e in facts()["rc"] if abs(e["R"] - r) < 1e-6][0]
    return e["M"], e["Me"]


def _spoke(lon, r_out, n=120):
    lr = np.radians(lon)
    dmax = R0 * np.cos(lr) + np.sqrt(max(r_out ** 2 - (R0 * np.sin(lr)) ** 2, 0))
    d = np.linspace(0, dmax, n)
    return R0 - d * np.cos(lr), d * np.sin(lr), dmax


# ====================================================================== matplotlib annotations
def _proj(ax, x, y, z):
    """Projected 2D data coordinates of a 3D point (valid for the axis' current view)."""
    from mpl_toolkits.mplot3d import proj3d
    x2, y2, _ = proj3d.proj_transform(float(x), float(y), float(z), ax.get_proj())
    return x2, y2


def _callouts(ax, items, x_text, y_top, y_bot, ha, fs, box):
    """items: (x3, y3, z3, text, colour).  Labels in a column at axes-fraction x_text, ordered by their
    projected height so the leader lines do not cross; leader lines go from the label to the 3D point."""
    if not items:
        return
    pr = [_proj(ax, *it[:3]) for it in items]
    ys_ = ax.transData.transform(np.array(pr))[:, 1]
    order = np.argsort(-ys_)
    yy = np.linspace(y_top, y_bot, len(items)) if len(items) > 1 else [y_top]
    for k, i in enumerate(order):
        x3, y3, z3, s, colr = items[i]
        ax.annotate(s, xy=pr[i], xycoords="data", xytext=(x_text, yy[k]), textcoords="axes fraction", ha=ha,
                    va="center", fontsize=fs, color=colr, zorder=40, bbox=dict(box, ec=colr),
                    arrowprops=dict(arrowstyle="-", color=colr, lw=0.7, alpha=0.8, shrinkA=0, shrinkB=2))


def annotate_mpl(ax, zfun=None, level="full", rings=(5, 10, 15, 20), markers=False, info=True, ext=False,
                 zclip=None, fs=8, info_xy=(0.0, 0.86), rc_phi=(-150, -125, -100, -75), flare_phi=-35.0,
                 show_warp=True, show_flare=True, show_rc=True, ring_phi=-62.0,
                 right_col=(0.80, 0.80, 0.40), left_col=(0.02, 0.60, 0.22)):
    """Draw labelled callouts into a 3D matplotlib axis (plot frame of P(), heights × ZX).

    Call AFTER ax.view_init(): the callout labels sit in screen columns (right_col / left_col =
    (x, y_top, y_bottom) in axes fraction) with leader lines to their 3D points, so they never pile up.
    level 'full': rings, spokes, solar circle, Sun & Sgr A* (with numbers), rotation/mass callouts,
    warp extremes, flaring bars and an info box.  level 'light': rings, spokes, short Sun/Sgr A* labels.
    zfun(X, Y) -> mid-plane height [kpc] used to put callouts on the surface (default: ensemble mean).
    """
    F = facts(); zf = zfun or F["zfun"]
    r_out = max(rings)
    box = dict(boxstyle="round,pad=0.25", fc=(0.03, 0.05, 0.09, 0.82), ec=(0.35, 0.4, 0.5, 0.6), lw=0.5)

    def Z(X, Y):
        z = np.asarray(zf(X, Y), float) * ZX
        return np.clip(z, *zclip) if zclip else z

    def txt(X, Y, dz, s, c=FG, ha="center", size=fs, bx=True, w="normal"):
        ax.text(float(P(X, Y)[0]), float(P(X, Y)[1]), float(Z(X, Y)) + dz, s, color=c, ha=ha, va="bottom",
                fontsize=size, zorder=30, bbox=box if bx else None, weight=w)

    th = np.linspace(0, 2 * np.pi, 241)
    # distance rings (on the mid-plane) + labels
    for r in rings:
        X, Y = r * np.cos(th), r * np.sin(th); px, py = P(X, Y)
        ax.plot(px, py, Z(X, Y), color="#c9d3e6", lw=0.5, alpha=0.4, zorder=6)
        a = np.radians(ring_phi)
        txt(r * np.cos(a), r * np.sin(a), 0.15, f"{r:g} kpc", c=MUTED, size=fs - 1, bx=False)
    # solar circle
    X, Y = R0 * np.cos(th), R0 * np.sin(th)
    if markers:
        ax.plot(*P(X, Y), Z(X, Y), color="#ffe680", lw=0.8, ls=":", alpha=0.8, zorder=7)
    a = np.radians(-135)
    txt(R0 * np.cos(a), R0 * np.sin(a), 0.2, f"solar circle\nR0 = {R0:.1f} kpc", c="#ffe680", size=fs - 1, bx=False)
    # Galactic-longitude spokes from the Sun
    for lon in (0, 90, 180, 270):
        X, Y, dmax = _spoke(lon, r_out)
        ax.plot(*P(X, Y), Z(X, Y), color="#ffe680", lw=0.6, ls=(0, (3, 3)), alpha=0.45, zorder=6)
        Xe, Ye, _ = _spoke(lon, r_out * 1.06, 2)
        txt(Xe[-1], Ye[-1], 0.1, f"l = {lon}°", c="#ffe680", size=fs - 1, bx=False)
    # Sun and Sgr A*
    s = F["sun"]; zs = s["zsun"] / 1e3 * ZX
    if markers:
        ax.scatter(*P(R0, 0), [zs], marker="*", s=260, c="#ffe680", edgecolors="k", depthshade=False, zorder=25)
        ax.scatter([0], [0], [float(Z(0, 0))], marker="o", s=60, c="#ffd9a0", depthshade=False, zorder=25)
    txt(0, 0, 0.6, "Sgr A*" + ("\n(Galactic centre)" if level == "full" else ""), c="#ffd9a0", size=fs,
        bx=level == "full")
    if level != "full":
        sx, sy = P(R0, 0)
        ax.text(float(sx), float(sy), zs - 0.8, "Sun", color="#ffe680", fontsize=fs, ha="center", va="top", zorder=30)
        return
    right, left = [], []
    sx, sy = P(R0, 0)
    left.append((sx, sy, zs, sun_label("full"), "#ffe680"))
    # rotation velocity + enclosed mass at several radii (one azimuth per radius)
    if show_rc:
        for k, e in enumerate([e for e in F["rc"] if abs(e["R"] - R0) > 1e-6]):
            a = np.radians(rc_phi[k % len(rc_phi)])
            X, Y = e["R"] * np.cos(a), e["R"] * np.sin(a)
            z0 = float(Z(X, Y)); px, py = P(X, Y)
            ax.scatter([px], [py], [z0], s=22, c="#7fd4ff", edgecolors="k", depthshade=False, zorder=26)
            right.append((px, py, z0, rc_label(e), "#bfe8ff"))
    # warp extremes
    if show_warp:
        for key, col in (("max", "#ff9f7a"), ("min", "#9fb4ff")):
            w = F["warp"][key]; px, py = P(w["X"], w["Y"]); zw = w["z"] * ZX
            if zclip:
                zw = float(np.clip(zw, *zclip))
            ax.plot([px, px], [py, py], [0, zw], color=col, lw=1.6, zorder=27)
            ax.scatter([px], [py], [zw], s=30, c=col, marker="^" if key == "max" else "v", depthshade=False, zorder=27)
            left.append((px, py, zw, f"warp {key}: z0 = {w['z'] * 1e3:+.0f} pc\nat R = {w['R']:.1f} kpc, φ = {w['phi']:.0f}°", col))
    # flaring: vertical bars = +-HWHM at the Sun and at the edge of the supported disc (and R_EXT)
    if show_flare:
        f = F["flare"]
        a = np.radians(flare_phi)
        bars = [(R0, 0.0, f["sun_pc"], None)]
        bars.append((F["Rhi"] * np.cos(a), F["Rhi"] * np.sin(a), f["edge_pc"],
                     f"flaring: HI half-thickness\n{f['edge_pc'] / 1e3:.2f} ± {f['edge_e_pc'] / 1e3:.2f} kpc at R = {F['Rhi']:.1f} kpc\n"
                     f"(vs {f['sun_pc']:.0f} pc at the Sun)"))
        if ext:
            bars.append((R_EXT * np.cos(a), R_EXT * np.sin(a), f["ext_pc"],
                         f"flaring (extrapolated*):\nHWHM {f['ext_pc'] / 1e3:.2f} kpc at R = {R_EXT:.0f} kpc"))
        for k, (X, Y, hw, lab_) in enumerate(bars):
            px, py = P(X, Y); zc = float(Z(X, Y)); lo, hi = zc - hw / 1e3 * ZX, zc + hw / 1e3 * ZX
            clipped = False
            if zclip:
                lo2, hi2 = max(lo, zclip[0]), min(hi, zclip[1]); clipped = (lo2 != lo) or (hi2 != hi); lo, hi = lo2, hi2
            if k == 0:
                px = px - 0.9           # beside the Sun's star
            ax.plot([px, px], [py, py], [lo, hi], color="#5ec8ff", lw=2.2, zorder=28, solid_capstyle="butt")
            for zz in (lo, hi):
                ax.plot([px - 0.5, px + 0.5], [py, py], [zz, zz], color="#5ec8ff", lw=1.2, zorder=28)
            if lab_:
                right.append((px, py, hi, lab_ + ("\n(bar clipped at the plot edge)" if clipped else ""), "#9fe0ff"))
    # each callout goes to the screen column on its own side (the Sun stays left)
    pool = right + left[1:]; left = left[:1]; right = []
    cx = ax.transAxes.transform((0.5, 0.5))[0]
    for it in pool:
        xs_ = ax.transData.transform(_proj(ax, *it[:3]))[0]
        (right if xs_ > cx else left).append(it)
    _callouts(ax, right, right_col[0], right_col[1], right_col[2], "left", fs - 0.5, box)
    _callouts(ax, left, left_col[0], left_col[1], left_col[2], "left", fs - 0.5, box)
    if info:
        ax.text2D(info_xy[0], info_xy[1], "\n".join(info_lines(ext)), transform=ax.transAxes, ha="left", va="top",
                  fontsize=fs - 0.5, color=MUTED, zorder=40,
                  bbox=dict(boxstyle="round,pad=0.4", fc=(0.05, 0.08, 0.15, 0.85), ec="#3a4560", lw=0.6))


# ====================================================================== plotly annotations
def annotate_plotly(zfun=None, rings=(5, 10, 15, 20), markers=True, ext=False, rc_phi=(-150, -125, -100, -75),
                    flare_phi=-35.0):
    """Plotly Scatter3d traces with labelled callouts + hover text.  Grouped so each set toggles in the legend."""
    import plotly.graph_objects as go
    F = facts(); zf = zfun or F["zfun"]
    Z = lambda X, Y: np.asarray(zf(X, Y), float) * ZX
    tr = []
    th = np.linspace(0, 2 * np.pi, 241)
    g = "rings"
    for k, r in enumerate(rings):
        X, Y = r * np.cos(th), r * np.sin(th); px, py = P(X, Y)
        tr.append(go.Scatter3d(x=px, y=py, z=Z(X, Y), mode="lines", line=dict(color="#8d97ab", width=2),
                               legendgroup=g, name="distance rings & longitude spokes", showlegend=k == 0,
                               hoverinfo="text", hovertext=f"R = {r:g} kpc from the Galactic centre"))
    a = np.radians(-62)
    rx, ry = np.array(rings) * np.cos(a), np.array(rings) * np.sin(a)
    tr.append(go.Scatter3d(x=P(rx, ry)[0], y=P(rx, ry)[1], z=Z(rx, ry) + 0.3, mode="text",
                           text=[f"{r:g} kpc" for r in rings], textfont=dict(color=MUTED, size=11), legendgroup=g,
                           showlegend=False, hoverinfo="skip"))
    for lon in (0, 90, 180, 270):
        X, Y, _ = _spoke(lon, max(rings))
        tr.append(go.Scatter3d(x=P(X, Y)[0], y=P(X, Y)[1], z=Z(X, Y), mode="lines",
                               line=dict(color="#ffe680", width=2, dash="dash"), legendgroup=g, showlegend=False,
                               hoverinfo="text", hovertext=f"Galactic longitude l = {lon}° (line of sight from the Sun)"))
        Xe, Ye, _ = _spoke(lon, max(rings) * 1.07, 2)
        tr.append(go.Scatter3d(x=[P(Xe[-1], Ye[-1])[0]], y=[P(Xe[-1], Ye[-1])[1]], z=[float(Z(Xe[-1], Ye[-1])) + 0.3],
                               mode="text", text=[f"l = {lon}°"], textfont=dict(color="#ffe680", size=12),
                               legendgroup=g, showlegend=False, hoverinfo="skip"))
    # Sun, GC, solar circle
    s = F["sun"]; g = "sun"
    sun_hover = (f"<b>Sun</b><br>R0 = {s['R0']:.1f} kpc<br>V0 = {s['V0']:.1f} ± {s['V0e']:.0f} km/s"
                 f"<br>z☉ = {s['zsun']:+.0f} ± {s['zsune']:.0f} pc<br>M(<R0) = {msun(*_rc_at(R0))}"
                 f"<br>HI half-thickness here: {F['flare']['sun_pc']:.0f} pc")
    X, Y = R0 * np.cos(th), R0 * np.sin(th)
    if markers:
        tr.append(go.Scatter3d(x=P(X, Y)[0], y=P(X, Y)[1], z=Z(X, Y), mode="lines",
                               line=dict(color="#ffe680", dash="dot", width=3), name="solar circle", legendgroup=g,
                               hoverinfo="text", hovertext=f"solar circle R0 = {R0:.1f} kpc"))
    tr.append(go.Scatter3d(x=[P(R0, 0)[0]], y=[P(R0, 0)[1]], z=[s["zsun"] / 1e3 * ZX], mode="markers+text",
                           text=[f"Sun (R0 = {R0:.1f} kpc, V0 = {s['V0']:.0f} km/s, z☉ = {s['zsun']:+.0f} pc)"],
                           textposition="bottom center", marker=dict(size=7, color="#ffe680", symbol="diamond"),
                           textfont=dict(color="#ffe680", size=12), name="Sun", legendgroup=g,
                           hoverinfo="text", hovertext=sun_hover))
    tr.append(go.Scatter3d(x=[0], y=[0], z=[float(Z(0, 0))], mode="markers+text", text=["Sgr A* (Galactic centre)"],
                           textposition="top center", marker=dict(size=5, color="#ffd9a0"),
                           textfont=dict(color="#ffd9a0", size=12), name="Galactic centre (Sgr A*)", legendgroup=g,
                           hoverinfo="text", hovertext="Sgr A* – Galactic centre (R = 0)"))
    # rotation velocity / enclosed mass
    g = "rc"
    E = [e for e in F["rc"] if abs(e["R"] - R0) > 1e-6]
    a = np.radians([rc_phi[k % len(rc_phi)] for k in range(len(E))])
    X = np.array([e["R"] for e in E]) * np.cos(a); Y = np.array([e["R"] for e in E]) * np.sin(a)
    tr.append(go.Scatter3d(x=P(X, Y)[0], y=P(X, Y)[1], z=Z(X, Y) + 0.8, mode="markers+text",
                           text=[rc_label(e, short=True) for e in E], textposition="middle right",
                           textfont=dict(color="#bfe8ff", size=11), marker=dict(size=4, color="#7fd4ff"),
                           name="rotation velocity & enclosed mass", legendgroup=g, hoverinfo="text",
                           hovertext=[rc_label(e).replace("\n", "<br>") + f"<br><i>{e['src']}</i>" for e in E]))
    # warp extremes
    g = "warp"
    for k, (key, col) in enumerate((("max", "#ff9f7a"), ("min", "#9fb4ff"))):
        w = F["warp"][key]; px, py = P(w["X"], w["Y"])
        lab_ = f"warp {key} {w['z'] * 1e3:+.0f} pc (R = {w['R']:.1f} kpc, φ = {w['phi']:.0f}°)"
        tr.append(go.Scatter3d(x=[px, px], y=[py, py], z=[0, w["z"] * ZX], mode="lines+markers+text",
                               text=["", lab_], textposition="top center" if key == "max" else "bottom center",
                               line=dict(color=col, width=5), marker=dict(size=[0, 5], color=col),
                               textfont=dict(color=col, size=11), legendgroup=g, showlegend=k == 0,
                               name="warp extremes & flaring (layer half-thickness)", hoverinfo="text",
                               hovertext=lab_ + "<br>ensemble-mean model mid-plane"))
    # flaring bars
    f = F["flare"]; a = np.radians(flare_phi)
    bars = [(R0, 0.0, f["sun_pc"], f"HWHM {f['sun_pc']:.0f} pc at the Sun"),
            (F["Rhi"] * np.cos(a), F["Rhi"] * np.sin(a), f["edge_pc"],
             f"HWHM {f['edge_pc'] / 1e3:.2f} ± {f['edge_e_pc'] / 1e3:.2f} kpc at R = {F['Rhi']:.1f} kpc")]
    if ext:
        bars.append((R_EXT * np.cos(a), R_EXT * np.sin(a), f["ext_pc"],
                     f"HWHM {f['ext_pc'] / 1e3:.2f} kpc at R = {R_EXT:.0f} kpc (extrapolated)"))
    for k, (X, Y, hw, lab_) in enumerate(bars):
        px, py = P(X, Y); zc = float(Z(X, Y))
        if k == 0:
            px = px - 0.9
        tr.append(go.Scatter3d(x=[px, px], y=[py, py], z=[zc - hw / 1e3 * ZX, zc + hw / 1e3 * ZX],
                               mode="lines+text", text=["", lab_ if k else ""], textposition="top center",
                               line=dict(color="#5ec8ff", width=7), textfont=dict(color="#9fe0ff", size=11),
                               legendgroup=g, showlegend=False, hoverinfo="text",
                               hovertext=lab_ + "<br>" + flare_law_text(f["law"])))
    return tr


# ====================================================================== the surface (step13 proper)
def placed_points():
    """HI placed in 3D exactly as in step12 (outer-disc far distances + inner tangent points)."""
    V0 = V0_ADOPTED
    p = np.load(os.path.join(C, "pix.npz"))
    v, T, l, b, noise = p["v"], p["T"], p["l"], p["b"], p["noise"]
    lr = np.radians(l)[:, None]; br = np.radians(b)[:, None]; VV = v[None, :]
    sl = np.sin(lr) * np.cos(br)
    with np.errstate(divide="ignore", invalid="ignore"):
        Rg = R0 / (1 + VV / (V0 * sl))
        disc = Rg ** 2 - (R0 * np.sin(lr)) ** 2
        dp = R0 * np.cos(lr) + np.sqrt(disc)
    outer_ok = (Rg > R0 + 0.3) & (Rg < 24) & np.isfinite(dp) & (dp > 0.3) & (np.abs(np.sin(lr)) > 0.25) & (np.abs(VV) >= 10)
    vt = V0 * (1 - np.sin(lr)) * np.cos(br)
    tan_ok = (np.degrees(lr) < 88) & (np.abs(VV - vt) < 8) & (VV > 10)
    d = np.where(tan_ok, R0 * np.cos(lr), dp)
    ok = (outer_ok | tan_ok) & (T > 3 * noise[:, None]) & (np.abs(b)[:, None] < 40)
    ii, jj = np.where(ok); dd = d[ii, jj]
    X = R0 - dd * np.cos(np.radians(l[ii])); Y = dd * np.sin(np.radians(l[ii]))
    Z = dd * np.tan(np.radians(b[ii]))
    keep = (np.abs(b[ii]) < BEAM_FWHM) & (np.abs(Z) < 1.2) & ~(tan_ok[ii, jj] & (np.abs(b[ii]) > 5))
    return X[keep], Y[keep]


def coverage(X, Y, Rlo, Rhi, cell=0.25, sig_kpc=0.75, min_pts=6):
    """Smoothed count of placed samples on an X-Y grid -> boolean mask inside R_supported."""
    from scipy.ndimage import gaussian_filter, label
    e = np.arange(-R_EXT - 1, R_EXT + 1 + 1e-9, cell); c = 0.5 * (e[1:] + e[:-1])
    H, _, _ = np.histogram2d(X, Y, [e, e])
    S = gaussian_filter(H, sig_kpc / cell)
    thr = min_pts / (2 * np.pi * (sig_kpc / cell) ** 2)        # ~min_pts samples inside one smoothing kernel
    XX, YY = np.meshgrid(c, c, indexing="ij"); RR = np.hypot(XX, YY)
    M = (S > thr) & (RR >= Rlo) & (RR <= Rhi)
    lab_, n = label(M)                                          # drop specks smaller than ~1 kpc^2
    for k in range(1, n + 1):
        if (lab_ == k).sum() * cell ** 2 < 1.0:
            M[lab_ == k] = False
    return c, S, thr, M


def ensemble_surface(rr, ph):
    import torch
    from galaxy_model import load_model
    models = [load_model(f) for f in sorted(glob.glob(os.path.join(C, "galaxy_nn_seed*.pt")))]
    RR, PP = np.meshgrid(rr, ph, indexing="ij")
    Xg, Yg = RR * np.cos(PP), RR * np.sin(PP)
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    with torch.no_grad():
        z = np.array([m.z0(t(RR), t(Xg), t(Yg)).numpy() for m in models])
        h = np.array([m.h(t(RR)).numpy() for m in models]) * HWHM_FAC
    return Xg, Yg, RR, PP, z.mean(0), (z.std(0, ddof=1) if len(models) > 1 else 0 * z[0]), h.mean(0), len(models)


def main(argv=None):
    global ANNOTATE
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--extrapolate", choices=("both", "on", "off"), default="both")
    ap.add_argument("--no-annotate", action="store_true", help="draw the maps without labelled callouts")
    a = ap.parse_args(argv)
    if a.no_annotate:
        ANNOTATE = False
    do_data = a.extrapolate in ("both", "off"); do_ext = a.extrapolate in ("both", "on")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    from scipy.interpolate import RegularGridInterpolator
    import contourpy

    F = facts(); L, A = F["L"], F["A"]; Rlo, Rhi = F["Rlo"], F["Rhi"]
    Xp, Yp = placed_points()
    c, S, thr, Mxy = coverage(Xp, Yp, Rlo, Rhi)
    print(f"placed HI samples: {len(Xp):,}; covered area {Mxy.sum() * 0.25 ** 2:.0f} kpc² "
          f"({100 * Mxy.sum() * 0.0625 / (np.pi * (Rhi ** 2 - Rlo ** 2)):.0f}% of the {Rlo:.1f}–{Rhi:.1f} kpc annulus)")

    # surface on a polar grid
    rr = np.linspace(0.3, R_EXT, 100); ph = np.linspace(-np.pi, np.pi, 181)
    Xg, Yg, RR, PP, z0, z0s, hw, nmod = ensemble_surface(rr, ph)
    up, lo = z0 + hw, z0 - hw
    hw_r = hw[:, 0].copy()                                      # HWHM(R) (axisymmetric)
    cov_i = RegularGridInterpolator((c, c), Mxy.astype(float), bounds_error=False, fill_value=0)
    cov = cov_i(np.stack([Xg, Yg], -1)) > 0.5
    cov &= (RR >= Rlo) & (RR <= Rhi)
    zf_ens = RegularGridInterpolator((rr, ph), z0, bounds_error=False, fill_value=None)
    zfun = _wrap(lambda X, Y: zf_ens(np.stack([np.hypot(X, Y), np.arctan2(Y, X)], -1)))

    # outline of the covered region (X-Y contour of the mask), lifted onto the surfaces
    cg = contourpy.contour_generator(c, c, Mxy.T.astype(float))
    outline = [np.asarray(s_) for s_ in cg.lines(0.5) if len(s_) > 8]     # columns: X, Y

    zmax = float(np.max(np.abs(np.concatenate([up.ravel(), lo.ravel()])))) * ZX
    zlim = np.ceil(zmax + 1)
    vmax = 1.3                                                  # kpc, colour scale of mid-plane height
    cmap_h = plt.get_cmap("coolwarm"); cmap_x = plt.get_cmap("Greys_r")
    norm = lambda z: np.clip(0.5 + z / (2 * vmax), 0, 1)
    plt.rcParams.update({"text.color": FG, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})

    def style3d(ax, lim=26, zoom=1.0):
        ax.set_facecolor(BG)
        for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
            a_.set_pane_color((0.03, 0.05, 0.09, 1)); a_._axinfo["grid"]["color"] = (1, 1, 1, 0.07)
        ax.set_xlabel("kpc", fontsize=8); ax.set_ylabel("kpc", fontsize=8); ax.set_zlabel(f"z ×{ZX:.0f} [kpc]", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-zlim, zlim)
        ax.set_box_aspect((1, 1, zlim / lim), zoom=zoom)

    def lift(seg, which="mid"):
        X, Y = seg[:, 0], seg[:, 1]
        z = np.asarray(zfun(X, Y), float)
        if which != "mid":
            h_ = np.interp(np.hypot(X, Y), rr, hw_r)
            z = z + h_ if which == "up" else z - h_
        return P(X, Y) + (z * ZX,)

    def draw_surface(ax, mode, light=False):
        """mode 'data' (no extrapolation) or 'ext' (whole disc, extrapolated parts faint/grey)."""
        px, py = P(Xg, Yg)
        st = 2 if light else 1
        col = cmap_h(norm(z0)); col[..., 3] = 0.92
        if mode == "data":
            col[..., 3] = np.where(cov, 0.92, 0.0)
        else:
            gx = cmap_x(0.25 + 0.5 * norm(z0)); gx[..., 3] = 0.22
            col = np.where(cov[..., None], col, gx)
        # upper / lower boundaries of the gas layer (HWHM)
        for zz in (lo, up):
            cl = np.zeros(z0.shape + (4,)); cl[..., :3] = matplotlib.colors.to_rgb("#5ec8ff")
            cl[..., 3] = np.where(cov, 0.13, 0.0 if mode == "data" else 0.04)
            if mode == "ext":
                cl[..., :3] = np.where(cov[..., None], cl[..., :3], matplotlib.colors.to_rgb("#9aa0b0"))
            ax.plot_surface(px, py, zz * ZX, facecolors=cl, rstride=st, cstride=st, lw=0, antialiased=False,
                            shade=False, zorder=1)
        ax.plot_surface(px, py, z0 * ZX, facecolors=col, rstride=st, cstride=st, lw=0, antialiased=False, shade=False,
                        zorder=2)
        # iso-radius contour lines on the boundaries (outline-map look); NaN gaps where not covered
        for r in np.arange(2.5, R_EXT + 0.1, 2.5):
            i = int(np.argmin(np.abs(rr - r)))
            for zz, a_ in ((up, 0.55), (lo, 0.35)):
                zl = zz[i] * ZX
                m = cov[i] if mode == "data" else np.ones_like(cov[i])
                zl = np.where(m, zl, np.nan)
                ax.plot(px[i], py[i], zl, color="#5ec8ff", lw=0.4, alpha=a_ if mode == "data" else a_ * 0.6, zorder=3)
        # coverage outline (mid-plane, upper, lower) with vertical connectors
        for seg in outline:
            ls_ = "-" if mode == "data" else (0, (4, 2))
            for which, lw_, colr in (("mid", 1.6, "#ffffff"), ("up", 0.9, "#7fe3ff"), ("lo", 0.9, "#7fe3ff")):
                ax.plot(*lift(seg, which), color=colr, lw=lw_, ls=ls_, alpha=0.9, zorder=9)
            k_ = np.linspace(0, len(seg) - 1, max(4, len(seg) // 25)).astype(int)
            for k in k_:
                pu, pl = lift(seg[k:k + 1], "up"), lift(seg[k:k + 1], "lo")
                ax.plot([pu[0][0]] * 2, [pu[1][0]] * 2, [pl[2][0], pu[2][0]], color="#7fe3ff", lw=0.5, alpha=0.5, zorder=8)
        if mode == "ext":
            # outer rim of the extrapolated disc at R_EXT
            i = -1
            ax.plot(px[i], py[i], up[i] * ZX, color="#c0c6d4", lw=0.9, alpha=0.6, zorder=8)
            ax.plot(px[i], py[i], lo[i] * ZX, color="#c0c6d4", lw=0.9, alpha=0.6, zorder=8)
            ax.plot(px[i], py[i], z0[i] * ZX, color="#c0c6d4", lw=0.6, alpha=0.5, ls=":", zorder=8)
            for j in range(0, len(ph), 15):
                ax.plot([px[i, j]] * 2, [py[i, j]] * 2, [lo[i, j] * ZX, up[i, j] * ZX], color="#c0c6d4", lw=0.4,
                        alpha=0.4, zorder=8)
        if not ANNOTATE:     # Sun / GC markers even without annotation
            ax.scatter(*P(R0, 0), [F["sun"]["zsun"] / 1e3 * ZX], marker="*", s=200, c="#ffe680", edgecolors="k",
                       depthshade=False, zorder=25)
            ax.scatter([0], [0], [0], marker="o", s=50, c="#ffd9a0", depthshade=False, zorder=25)
            th = np.linspace(0, 2 * np.pi, 200)
            ax.plot(*P(R0 * np.cos(th), R0 * np.sin(th)), zfun(R0 * np.cos(th), R0 * np.sin(th)) * ZX,
                    color="#ffe680", lw=.6, ls=":", alpha=.6, zorder=7)

    def arm_lines(ax, labels=True, fs=9):
        """Arm ridges from step11 (arms.json) lifted onto the mid-plane, with names."""
        out = []
        for key in ("outer_arm", "perseus"):
            if key not in A:
                continue
            a_ = A[key]; lr_ = np.radians(np.array(a_["l"]))
            if "d_flat" in a_:
                dk = np.array(a_["d_flat"])
            else:
                Rr = np.array(a_["R_flat"]); dk = R0 * np.cos(lr_) + np.sqrt(Rr ** 2 - (R0 * np.sin(lr_)) ** 2)
            X, Y = R0 - dk * np.cos(lr_), dk * np.sin(lr_)
            out.append((key, X, Y))
        if "sagittarius_tangent_l" in A:
            l1, l2 = np.radians(A["sagittarius_tangent_l"]); ll = np.linspace(l1, l2, 12)
            dk = R0 * np.cos(ll); out.append(("sagittarius", R0 - dk * np.cos(ll), dk * np.sin(ll)))
        for key, X, Y in out:
            nm, colr = ARM_STYLE[key]
            ax.plot(*P(X, Y), zfun(X, Y) * ZX + 0.15, color=colr, lw=2.4, alpha=0.95, zorder=12)
            if labels:
                m_ = len(X) // 2
                ax.text(float(P(X[m_], Y[m_])[0]), float(P(X[m_], Y[m_])[1]), float(zfun(X[m_], Y[m_])) * ZX + 1.2,
                        nm, color=colr, fontsize=fs, weight="bold", ha="center", zorder=30,
                        bbox=dict(boxstyle="round,pad=0.15", fc=(0.03, 0.05, 0.09, 0.6), ec="none"))
        if labels:
            sx, sy = P(R0, 0)
            ax.text(float(sx) + 5.5, float(sy) - 3.0, 1.0, ARM_STYLE["local"][0] + "\n(around the Sun)",
                    color=ARM_STYLE["local"][1], fontsize=fs - 1, ha="center", zorder=30,
                    bbox=dict(boxstyle="round,pad=0.15", fc=(0.03, 0.05, 0.09, 0.6), ec="none"))
        return out

    def legend(ax, mode, loc="lower left", fs=9):
        h_ = [Patch(fc=cmap_h(0.85), ec="none", label="mid-plane, data-supported (colour = height z0)"),
              Patch(fc="#5ec8ff", alpha=0.4, ec="none", label="upper / lower boundary of the HI layer (z0 ± HWHM)"),
              Line2D([], [], color="white", lw=1.6, ls="-" if mode == "data" else "--",
                     label="edge of the data coverage" if mode == "data" else "limit of the data-supported region")]
        if mode == "ext":
            h_.insert(1, Patch(fc="#8c8c96", alpha=0.6, ec="none", label="EXTRAPOLATED model surface (grey, faint)"))
            h_.append(Line2D([], [], color="#c0c6d4", lw=0.9, label=f"outer edge of the extrapolated disc (R = {R_EXT:.0f} kpc)"))
        else:
            h_.append(Patch(fc=BG, ec="#3a4560", label="gaps = no data placed there (not extrapolated)"))
        ax.legend(handles=h_, loc=loc, fontsize=fs, facecolor="#0e1526", edgecolor="#3a4560", labelcolor=FG)

    def colorbar(fig, rect):
        cax = fig.add_axes(rect)
        sm = plt.cm.ScalarMappable(cmap=cmap_h, norm=matplotlib.colors.Normalize(-vmax * 1e3, vmax * 1e3))
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal"); cb.set_label("mid-plane height z0 [pc]", color=MUTED, fontsize=8)
        cb.ax.tick_params(labelsize=7, colors=MUTED)

    sub_common = (f"surface = ensemble-mean neural model (N={nmod}): warped mid-plane z0 and gas-layer boundaries z0 ± HWHM (flaring)"
                  f"  ·  heights ×{ZX:.0f}  ·  view from the Sun's side, GC at the origin")
    ann_kw = dict(zfun=zfun, markers=True, rings=(5, 10, 15, 20, 25))

    def single(mode, fname, title, sub):
        fig = plt.figure(figsize=(17, 12), facecolor=BG)
        ax = fig.add_subplot(111, projection="3d", computed_zorder=False); style3d(ax, zoom=1.25)
        draw_surface(ax, mode)
        arm_lines(ax, labels=ANNOTATE)
        ax.view_init(elev=VIEW[0], azim=VIEW[1])
        if ANNOTATE:
            annotate_mpl(ax, level="full", ext=(mode == "ext"), info_xy=(0.0, 0.84),
                         right_col=(0.80, 0.82, 0.40) if mode == "data" else (0.80, 0.86, 0.42), **ann_kw)
        fig.text(0.5, 0.975, title, ha="center", va="top", fontsize=17, weight="bold", color=FG)
        fig.text(0.5, 0.94, sub, ha="center", va="top", fontsize=10, color=MUTED)
        legend(ax, mode)
        colorbar(fig, [0.42, 0.035, 0.20, 0.010])
        if mode == "ext":
            # inset: ensemble spread of the mid-plane height (uncertainty), top view
            ia = fig.add_axes([0.76, 0.06, 0.17, 0.24], facecolor=BG)
            ipx, ipy = P(Xg, Yg)
            pm = ia.pcolormesh(ipx, ipy, z0s * 1e3, cmap="magma", shading="gouraud", vmin=0, vmax=np.percentile(z0s * 1e3, 99))
            for seg in outline:
                ia.plot(*P(seg[:, 0], seg[:, 1]), color="w", lw=0.8)
            ia.plot(*P(R0, 0), "*", color="#ffe680", ms=9, mec="k")
            ia.set_aspect(1); ia.set_xticks([]); ia.set_yticks([])
            for s_ in ia.spines.values():
                s_.set_color("#3a4560")
            ia.set_title(f"uncertainty: ensemble spread (std, N={nmod})\nof the mid-plane height z0 [pc]  ·  white = data edge",
                         fontsize=8, color=FG)
            cb = fig.colorbar(pm, ax=ia, fraction=0.045, pad=0.02); cb.ax.tick_params(labelsize=7, colors=MUTED)
        fig.savefig(os.path.join(FIG, fname), dpi=105, facecolor=BG, bbox_inches="tight"); plt.close(fig)
        print("saved", os.path.join(FIG, fname))

    if do_data:
        single("data", "galaxy_surface3d_data.png",
               "The Milky Way's HI disc in 3D – surface where your spectra place gas (no extrapolation)",
               f"coverage = smoothed density of HI samples placed kinematically (as step12), limited to R = {Rlo:.1f}–{Rhi:.1f} kpc"
               f" (R_supported)  ·  gaps = no data\n" + sub_common)
    if do_ext:
        single("ext", "galaxy_surface3d_extrapolated.png",
               f"The Milky Way's HI disc in 3D – the model's whole surface, extrapolated to R = {R_EXT:.0f} kpc",
               "coloured = data-supported  ·  GREY & FAINT = extrapolated by the model beyond the data  ·  "
               "dashed white = limit of the data\n" + sub_common)

    # comparison: side by side, three viewing angles
    modes = [m for m, on in (("data", do_data), ("ext", do_ext)) if on]
    views = [("oblique", VIEW[0], VIEW[1]), ("edge-on from the Sun's side", 2, -90), ("from above (north Galactic pole)", 89, -90)]
    fig = plt.figure(figsize=(9 * len(modes), 22), facecolor=BG)
    for r_, (vn, el, az) in enumerate(views):
        for c_, mode in enumerate(modes):
            ax = fig.add_subplot(len(views), len(modes), r_ * len(modes) + c_ + 1, projection="3d", computed_zorder=False)
            style3d(ax, zoom=1.35)
            draw_surface(ax, mode, light=True)
            arm_lines(ax, labels=ANNOTATE and r_ != 1, fs=8)
            ax.view_init(elev=el, azim=az)
            if ANNOTATE:
                annotate_mpl(ax, level="light", fs=7, **ann_kw)
            hd = "WITHOUT extrapolation (data only)" if mode == "data" else f"WITH extrapolation (to {R_EXT:.0f} kpc, grey = model only)"
            ax.set_title(f"{hd}\n{vn}", color=FG, fontsize=12)
            if r_ == 0:
                legend(ax, mode, fs=7)
    fig.suptitle(f"HI disc surface with and without extrapolation  (heights ×{ZX:.0f})", color=FG, fontsize=17, weight="bold")
    fig.subplots_adjust(left=0.0, right=1.0, top=0.95, bottom=0.01, wspace=0.0, hspace=0.12)
    fig.savefig(os.path.join(FIG, "galaxy_surface3d_compare.png"), dpi=85, facecolor=BG, bbox_inches="tight"); plt.close(fig)
    print("saved", os.path.join(FIG, "galaxy_surface3d_compare.png"))

    # ------------------------------------------------------------------ plotly
    import plotly.graph_objects as go
    tr = []
    # half-resolution grid keeps the HTML small (outer ring and phi = +-180 kept)
    ir = np.unique(np.r_[np.arange(0, len(rr), 2), len(rr) - 1]); ip = np.unique(np.r_[np.arange(0, len(ph), 2), len(ph) - 1])
    sub = lambda a_: a_[np.ix_(ir, ip)]
    Xg, Yg, RR, PP, z0, z0s, hw, up, lo, cov = map(sub, (Xg, Yg, RR, PP, z0, z0s, hw, up, lo, cov))
    px, py = P(Xg, Yg)
    hov = np.dstack([RR, np.degrees(PP), z0 * 1e3, hw * 1e3, z0s * 1e3])
    htmpl = ("R = %{customdata[0]:.1f} kpc, φ = %{customdata[1]:.0f}°<br>mid-plane z0 = %{customdata[2]:+.0f} pc"
             " (ensemble spread %{customdata[4]:.0f} pc)<br>half-thickness HWHM = %{customdata[3]:.0f} pc<extra>%s</extra>")
    if do_data:
        nanm = np.where(cov, 1.0, np.nan)
        tr.append(go.Surface(x=px, y=py, z=z0 * ZX * nanm, surfacecolor=z0 * 1e3, colorscale="RdBu", reversescale=True,
                             cmin=-vmax * 1e3, cmax=vmax * 1e3, opacity=0.95, name="mid-plane – data-supported only",
                             showlegend=True, legendgroup="data", customdata=hov, hovertemplate=htmpl.replace("%s", "data"),
                             colorbar=dict(title="z0 [pc]", x=0.98, len=0.5, tickfont=dict(color=MUTED))))
        for zz, nm in ((up, "upper"), (lo, "lower")):
            tr.append(go.Surface(x=px, y=py, z=zz * ZX * nanm, surfacecolor=0 * px, colorscale=[[0, "#5ec8ff"], [1, "#5ec8ff"]],
                                 opacity=0.18, showscale=False, name=f"{nm} boundary of the HI layer – data only",
                                 showlegend=True, legendgroup="data", hoverinfo="skip"))
        for k, seg in enumerate(outline):
            for which, w_ in (("mid", 5), ("up", 2), ("lo", 2)):
                x_, y_, z_ = lift(seg, which)
                tr.append(go.Scatter3d(x=x_, y=y_, z=z_, mode="lines", line=dict(color="white" if which == "mid" else "#7fe3ff", width=w_),
                                       name="edge of the data coverage", legendgroup="data", showlegend=(k == 0 and which == "mid"),
                                       hoverinfo="name"))
    if do_ext:
        nanx = np.where(cov, np.nan, 1.0)
        # extrapolated part: grey, faint (keep one ring of overlap so there is no seam)
        tr.append(go.Surface(x=px, y=py, z=z0 * ZX * nanx, surfacecolor=z0 * 1e3, colorscale="Greys", cmin=-vmax * 1e3,
                             cmax=vmax * 1e3, opacity=0.35, showscale=False,
                             name=f"mid-plane – EXTRAPOLATED by the model (to {R_EXT:.0f} kpc)", showlegend=True,
                             legendgroup="ext", customdata=hov, hovertemplate=htmpl.replace("%s", "extrapolated")))
        for zz, nm in ((up, "upper"), (lo, "lower")):
            tr.append(go.Surface(x=px, y=py, z=zz * ZX * nanx, surfacecolor=0 * px, colorscale=[[0, "#9aa0b0"], [1, "#9aa0b0"]],
                                 opacity=0.08, showscale=False, name=f"{nm} boundary – EXTRAPOLATED", showlegend=True,
                                 legendgroup="ext", hoverinfo="skip", visible="legendonly"))
        if not do_data:   # the supported part must still be drawn in the extrapolated-only map
            nanm = np.where(cov, 1.0, np.nan)
            tr.append(go.Surface(x=px, y=py, z=z0 * ZX * nanm, surfacecolor=z0 * 1e3, colorscale="RdBu", reversescale=True,
                                 cmin=-vmax * 1e3, cmax=vmax * 1e3, opacity=0.95, name="mid-plane – data-supported",
                                 showlegend=True, legendgroup="ext", customdata=hov, hovertemplate=htmpl.replace("%s", "data"),
                                 colorbar=dict(title="z0 [pc]", x=0.98, len=0.5, tickfont=dict(color=MUTED))))
        tr.append(go.Surface(x=px, y=py, z=z0 * ZX, surfacecolor=z0s * 1e3, colorscale="Magma", opacity=0.9,
                             name=f"uncertainty: ensemble spread of z0 (N={nmod}), whole disc", showlegend=True,
                             legendgroup="unc", visible="legendonly", customdata=hov, hovertemplate=htmpl.replace("%s", "spread"),
                             colorbar=dict(title="spread [pc]", x=1.06, len=0.5, tickfont=dict(color=MUTED))))
        i = -1
        tr.append(go.Scatter3d(x=np.r_[px[i], np.nan, px[i]], y=np.r_[py[i], np.nan, py[i]],
                               z=np.r_[up[i] * ZX, np.nan, lo[i] * ZX], mode="lines", line=dict(color="#c0c6d4", width=3),
                               name=f"outer edge of the extrapolated disc (R = {R_EXT:.0f} kpc)", legendgroup="ext",
                               hoverinfo="name"))
    for key, X, Y in arm_lines(plt.figure().add_subplot(111, projection="3d"), labels=False):
        nm, colr = ARM_STYLE[key]
        tr.append(go.Scatter3d(x=P(X, Y)[0], y=P(X, Y)[1], z=zfun(X, Y) * ZX + 0.15, mode="lines+text" if ANNOTATE else "lines",
                               text=[nm if k == len(X) // 2 else "" for k in range(len(X))], textfont=dict(color=colr, size=13),
                               line=dict(color=colr, width=8), name=nm, hoverinfo="name"))
    plt.close("all")
    if ANNOTATE:
        tr += annotate_plotly(zfun=zfun, rings=(5, 10, 15, 20, 25), ext=do_ext)
    else:
        tr.append(go.Scatter3d(x=[P(R0, 0)[0]], y=[P(R0, 0)[1]], z=[0], mode="markers", name="Sun",
                               marker=dict(size=7, color="#ffe680", symbol="diamond")))
        tr.append(go.Scatter3d(x=[0], y=[0], z=[0], mode="markers", name="Galactic centre", marker=dict(size=5, color="#ffd9a0")))
    fig = go.Figure(tr)
    ax_ = dict(backgroundcolor=BG, gridcolor="#1d2740", color=MUTED, showspikes=False)
    what = {"both": "with and without extrapolation (toggle in the legend)", "on": "with extrapolation",
            "off": "without extrapolation"}[a.extrapolate]
    fig.update_layout(
        title=dict(text=f"The Milky Way's HI disc surface in 3D – {what}"
                   f"<br><sup>warped mid-plane + gas-layer boundaries (± half-thickness) from the neural ensemble · coloured = "
                   f"data-supported, grey = extrapolated · heights ×{ZX:.0f} · drag to rotate, click legend items</sup>",
                   x=0.5, font=dict(color=FG)),
        paper_bgcolor=BG, font=dict(color=FG),
        scene=dict(xaxis=dict(title="kpc", range=[-27, 27], **ax_), yaxis=dict(title="kpc", range=[-27, 27], **ax_),
                   zaxis=dict(title=f"z ×{ZX:.0f} [kpc]", range=[-zlim, zlim], **ax_), aspectmode="manual",
                   aspectratio=dict(x=1, y=1, z=zlim / 27), camera=dict(eye=dict(x=0.6, y=-1.5, z=0.8))),
        legend=dict(bgcolor="rgba(14,21,38,0.8)", bordercolor="#3a4560", borderwidth=1, itemsizing="constant",
                    font=dict(size=10), x=0.0, y=0.0, xanchor="left", yanchor="bottom", groupclick="toggleitem"),
        margin=dict(l=0, r=0, t=70, b=0))
    html_path = os.path.join(FIG, "milky_way_surface_3d.html")
    fig.write_html(html_path, include_plotlyjs=True, full_html=True)
    from stacked_spectra import add_stack_link      # V1.3: link to the stacked-spectra 3D view (figures/stacked/, report/stacked/)
    add_stack_link(html_path, "stacked/stacked_l_3d.html")
    if os.path.isdir(REP):
        shutil.copyfile(html_path, os.path.join(REP, "milky_way_surface_3d.html"))
    print("saved", html_path, f"{os.path.getsize(html_path) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
