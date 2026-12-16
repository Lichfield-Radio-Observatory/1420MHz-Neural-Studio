# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.2_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 6: turn the neural Galaxy fields into explicit laws (symbolic regression + physics).

For each learned field (ensemble of bootstrap fits) we search a library of
candidate closed-form expressions, fit their constants, and rank them by BIC
(fit quality penalised by number of constants): a small "AI Feynman"-style
symbolic regression.  Then derived physics: enclosed mass, dark-matter test,
Oort constants, HI mass, flaring law, vertical-equilibrium (dynamical) density,
warp law, spiral pitch angle.
"""
import os, glob, json
import numpy as np
from scipy.optimize import curve_fit, least_squares
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from galaxy_model import gauge_fix, V0_ADOPTED, OMEGA_SUN, V_SUN_PEC
from laws_lib import (rc_cands, sd_cands, fl_cands, v_hern, v_expdisc, v_nfw, BULGE, RD,
                      model_bary, model_full)

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
G_kpc = 4.30091e-6          # kpc (km/s)^2 / Msun
G_pc = 4.30091e-3           # pc (km/s)^2 / Msun
runs = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(HERE, "cache", "galaxy_nn_seed*.npz")))]
print("ensemble members:", len(runs))
R = runs[0]["R"]; R0 = float(runs[0]["R0"])
stack = lambda k: np.array([r[k] for r in runs])
V_raw, S_all, h_all = stack("V"), stack("Sigma"), stack("h")
# Gauge: HI fixes only Omega(R)-Omega0.  Set the absolute scale from Sgr A* (V0 = Omega_sun*R0 - V_sun,pec).
V_all = gauge_fix(V_raw, R)
dOm = V_raw / R[None] - (np.array([np.interp(R0, R, v) for v in V_raw]) / R0)[:, None]   # Omega - Omega0 (measured)
A_all = np.array([r["A"] for r in runs])
sig_all = stack("sig"); frac_all = np.array([r["frac"] for r in runs]); zsun_all = np.array([r["zsun"] for r in runs])
supp = runs[0]["support"]; supp_s = np.convolve(supp, np.ones(9) / 9, "same")
ok = supp_s > 0.02 * supp_s.max()
Rlo, Rhi = R[ok].min(), R[ok].max()
# kinematic constraint for rotation curve: inner part only from tangent points (R >= R0 sin(l_min))
print(f"data-supported radii {Rlo:.1f}-{Rhi:.1f} kpc")
out = dict(R_supported=[float(Rlo), float(Rhi)], n_runs=len(runs))
# V0 systematic: Omega_sun 30.32+-0.27 and R0 8.2+-0.1 kpc  ->  +-~3.6 km/s; use 5 km/s
V0_SYS = 5.0
out["V0_adopted"] = [float(V0_ADOPTED), V0_SYS]
out["V0_raw_ensemble"] = [float(np.interp(R0, R, V_raw.mean(0))), float(np.std([np.interp(R0, R, v) for v in V_raw], ddof=1)) if len(runs) > 1 else None]
# V0 that makes the curve flattest over the supported range (classic 'flat rotation' assumption)
mfl = (R > 5) & (R < 16)
grid = np.arange(60, 330, 0.5)
spread = [np.mean([np.var(gauge_fix(v, R, V0=g)[mfl]) for v in V_raw]) for g in grid]
out["V0_if_flat"] = float(grid[int(np.argmin(spread))])

def ms(a):
    return a.mean(0), (a.std(0, ddof=1) if len(a) > 1 else 0.05 * np.abs(a.mean(0)))

Vm, Ve = ms(V_all); Sm, Se = ms(np.log(S_all)); hm, he = ms(h_all)
Ve = np.sqrt(Ve ** 2 + 3.0 ** 2 + (R / R0 * 5.0) ** 2)   # + LSR floor + V0 scale systematic (5 km/s at R0)


# ------------------------------------------------------------------ symbolic regression engine
def bic_rank(x, y, ey, cands):
    res = []
    for name, f, p0, latex in cands:
        try:
            p, cov = curve_fit(f, x, y, p0=p0, sigma=ey, absolute_sigma=True, maxfev=20000)
            chi2 = np.sum(((f(x, *p) - y) / ey) ** 2)
            n_eff = max(len(x) / 10, len(p) + 2)      # samples on a fine grid are strongly correlated
            bic = chi2 / 10 + len(p) * np.log(n_eff)
            res.append(dict(name=name, latex=latex, params=p.tolist(),
                            perr=np.sqrt(np.clip(np.diag(cov), 0, None)).tolist(), chi2=float(chi2), bic=float(bic), k=len(p)))
        except Exception as e:
            pass
    res.sort(key=lambda d: d["bic"])
    return res


x = R[ok]
# ---- rotation curve candidates

rc_rank = bic_rank(x, Vm[ok], Ve[ok], rc_cands)
out["rotation_curve_laws"] = rc_rank
print("Rotation curve law ranking:")
for d in rc_rank: print(f"  {d['name']:16s} BIC {d['bic']:8.1f} params {np.round(d['params'],3)}")

# ---- physical mass model: Hernquist bulge + exponential stellar disc + HI + NFW halo


pb, cb = curve_fit(model_bary, x, Vm[ok], p0=[5e10], sigma=Ve[ok], absolute_sigma=True, maxfev=20000)
chi_b = np.sum(((model_bary(x, *pb) - Vm[ok]) / Ve[ok]) ** 2)
pf, cf = curve_fit(model_full, x, Vm[ok], p0=[4e10, 7.0, 15.0], sigma=Ve[ok], absolute_sigma=True,
                   bounds=([5e9, 5, 2], [1.5e11, 9.5, 60]), maxfev=40000)
chi_f = np.sum(((model_full(x, *pf) - Vm[ok]) / Ve[ok]) ** 2)
out["mass_model"] = dict(bulge_fixed=BULGE, disc_scale_length_fixed=RD,
                         baryons_only=dict(Mdisc=float(pb[0]), chi2=float(chi_b)),
                         baryons_plus_NFW=dict(Mdisc=float(pf[0]), rho_s=float(10 ** pf[1]), rs=float(pf[2]), chi2=float(chi_f)))

# ---- enclosed mass, Oort constants
M_enc = V_all ** 2 * R[None] / G_kpc
Mm, Me = ms(M_enc)
Me = np.sqrt(Me ** 2 + (2 * Vm * (R / R0 * 5.0) * R / G_kpc) ** 2)        # include V0 systematic
iR0 = np.argmin(np.abs(R - R0)); iMax = np.where(ok)[0].max()
dVdR = np.gradient(V_all, R, axis=1)[:, iR0]
V0s = V_all[:, iR0]
A_o = 0.5 * (V0s / R0 - dVdR); B_o = -0.5 * (V0s / R0 + dVdR)
out["V0"] = [float(V0s.mean()), float(V0s.std(ddof=1)) if len(runs) > 1 else None]
out["Oort_A"] = [float(A_o.mean()), float(A_o.std(ddof=1)) if len(runs) > 1 else None]
out["Oort_B"] = [float(B_o.mean()), float(B_o.std(ddof=1)) if len(runs) > 1 else None]
out["dVdR_R0"] = [float(dVdR.mean()), float(dVdR.std(ddof=1)) if len(runs) > 1 else None]
out["M_enc_R0"] = [float(Mm[iR0]), float(Me[iR0])]
out["R_max_supported"] = float(R[iMax]); out["M_enc_Rmax"] = [float(Mm[iMax]), float(Me[iMax])]
# dark matter fraction inside Rmax from full model
Mb_Rmax = model_bary(R[iMax], pf[0]) ** 2 * R[iMax] / G_kpc
out["DM_fraction_within_Rmax"] = float(1 - Mb_Rmax / Mm[iMax])
# local angular velocity & rotation period
out["solar_orbit_period_Myr"] = float(2 * np.pi * R0 * 3.086e16 / V0s.mean() / 3.156e13)

# ---- HI calibration (self-consistent with model): N_perp(R0) = 2 x 3e20 cm^-2 (Dickey & Lockman 1990)
# model:  N(cm^-2) = 1.823e18 * A * Tsys * Sigma
Tsys_model = 6.0e20 / (1.823e18 * A_all * S_all[:, iR0])
out["Tsys_from_model_K"] = [float(Tsys_model.mean()), float(Tsys_model.std(ddof=1)) if len(runs) > 1 else None]
N_perp = 1.823e18 * (A_all * Tsys_model)[:, None] * S_all           # cm^-2, face-on column
SigHI = N_perp / 1.25e20                                             # Msun/pc^2
# HI mass including non-axisymmetric modulation (face map) within the supported radius
masses = []
for r in runs:
    xs = r["xs"]; dx = (xs[1] - xs[0]) * 1e3   # pc
    XX, YY = np.meshgrid(xs, xs, indexing="ij"); RR = np.hypot(XX, YY)
    Tsk = 6.0e20 / (1.823e18 * r["A"] * np.interp(R0, r["R"], r["Sigma"]))
    sig_face = 1.823e18 * r["A"] * Tsk * r["face"] / 1.25e20
    masses.append(np.sum(sig_face[RR <= Rhi]) * dx * dx * 1.36)    # x1.36 for helium -> total atomic gas
out["M_atomic_gas_within_Rmax_incl_He"] = [float(np.mean(masses)), float(np.std(masses, ddof=1)) if len(runs) > 1 else None]
out["Sigma_HI_R0_Msun_pc2"] = float(SigHI[:, iR0].mean())

# ---- HI surface density law

mS = ok & (R > 4)
sd_rank = bic_rank(R[mS], Sm[mS], np.sqrt(Se[mS] ** 2 + 0.05 ** 2), sd_cands)
out["surface_density_laws"] = sd_rank

# ---- flaring law h(R)

fl_rank = bic_rank(R[ok], hm[ok], np.sqrt(he[ok] ** 2 + (0.05 * hm[ok]) ** 2), fl_cands)
out["flaring_laws"] = fl_rank
out["HWHM_R0_pc"] = float(0.8814 * hm[iR0] * 1e3)

# ---- vertical equilibrium:  gas tracer, Gaussian-equivalent width h_g = 0.7486 h  =>  rho0 = sigma^2/(4 pi G h_g^2)
sig_eff = np.sqrt((1 - frac_all) * sig_all[:, 0] ** 2 + frac_all * sig_all[:, 1] ** 2)
hg_pc = 0.7486 * h_all * 1e3
rho0 = sig_eff[:, None] ** 2 / (4 * np.pi * G_pc * hg_pc ** 2)       # Msun/pc^3
rm, re = ms(rho0)
out["sigma_eff_kms"] = [float(sig_eff.mean()), float(sig_eff.std(ddof=1)) if len(runs) > 1 else None]
out["sigma_narrow_broad_frac"] = [sig_all[:, 0].mean().round(2).item(), sig_all[:, 1].mean().round(2).item(), float(frac_all.mean())]
out["rho0_dyn_R0_Msun_pc3"] = [float(rm[iR0]), float(re[iR0])]
out["z_sun_pc"] = [float(zsun_all.mean() * 1e3), float(zsun_all.std(ddof=1) * 1e3) if len(runs) > 1 else None]
rho_cands = [("exponential", lambda R, a, Rr: a - (R - R0) / Rr, [np.log(0.1), 3], "rho0 = rho(R0) exp(-(R-R0)/R_rho)"),
             ("power law", lambda R, a, k: a - k * np.log(R / R0), [np.log(0.1), 2], "rho0 ∝ R^-k")]
lr_m, lr_e = ms(np.log(rho0))
out["rho0_laws"] = bic_rank(R[ok & (R > 6)], lr_m[ok & (R > 6)], np.sqrt(lr_e[ok & (R > 6)] ** 2 + 0.05 ** 2), rho_cands)

# ---- warp law  z0 = a (R-Rw)^2 sin(phi - phi_n)
wr = runs[0]; xs = wr["xs"]; XX, YY = np.meshgrid(xs, xs, indexing="ij"); RR = np.hypot(XX, YY); PH = np.arctan2(YY, XX)
warp_m = np.mean([r["warp"] for r in runs], 0)
mw = (RR > 9) & (RR < Rhi)
def wl(pp):
    a, Rw, phn = pp
    return (a * np.clip(RR[mw] - Rw, 0, None) ** 2 * np.sin(PH[mw] - phn) - warp_m[mw])
lsq = least_squares(wl, [0.01, 9.0, 0.0], bounds=([-1, 5, -np.pi], [1, 14, np.pi]))
a, Rw, phn = lsq.x
if a < 0:
    a, phn = -a, (phn + np.pi + np.pi) % (2 * np.pi) - np.pi
out["warp_law"] = dict(a_kpc_inv=float(a), R_w=float(Rw), phi_node_deg=float(np.degrees(phn)),
                       z_at_15kpc_max_pc=float(a * max(15 - Rw, 0) ** 2 * 1e3),
                       z_at_Rmax_max_pc=float(a * max(Rhi - Rw, 0) ** 2 * 1e3),
                       rms_fit_pc=float(np.sqrt(np.mean(lsq.fun ** 2)) * 1e3))

# ---- spiral structure: ridge of modulation m(x,y) between R=9..16 kpc vs galactocentric azimuth
face_m = np.mean([np.log(r["face"] / np.interp(np.hypot(XX, YY), r["R"], r["Sigma"])) for r in runs], 0)
ridge = []
for ph in np.radians(np.arange(-60, 61, 5)):
    rr = np.linspace(9, min(16, Rhi), 60)
    xx_, yy_ = rr * np.cos(ph), rr * np.sin(ph)
    ii = np.clip(np.round((xx_ - xs[0]) / (xs[1] - xs[0])).astype(int), 0, len(xs) - 1)
    jj = np.clip(np.round((yy_ - xs[0]) / (xs[1] - xs[0])).astype(int), 0, len(xs) - 1)
    prof = face_m[ii, jj]
    j = int(np.argmax(prof))
    if 2 <= j <= len(rr) - 3 and prof.max() - np.median(prof) > 0.05:   # interior maximum only
        ridge.append((np.degrees(ph), rr[j], prof.max()))
ridge = np.array(ridge)
if len(ridge) >= 5:
    # log spiral: ln R = c - phi tan(psi)   (phi in radians, increasing in direction of +Y)
    k_, c_ = np.polyfit(np.radians(ridge[:, 0]), np.log(ridge[:, 1]), 1)
    out["spiral_ridge"] = dict(points=ridge.tolist(), pitch_deg=float(np.degrees(np.arctan(abs(k_)))),
                               sense="R decreases toward +phi" if k_ < 0 else "R increases toward +phi")
json.dump(out, open(os.path.join(HERE, "cache", "laws.json"), "w"), indent=1, default=float)

# ================================================================== figures
fig, ax = plt.subplots(2, 3, figsize=(19, 11))
a0 = ax[0, 0]
for r in runs: a0.plot(R, r["V"], color="0.75", lw=0.8)
a0.fill_between(R, Vm - Ve, Vm + Ve, color="C0", alpha=.3, label="neural V(R) ± ensemble σ")
a0.plot(R, Vm, "C0", lw=2)
cl = json.load(open(os.path.join(HERE, "cache", "classic.json")))
a0.plot(cl["raw_tangent"]["R"], cl["raw_tangent"]["V"], "k.", ms=3, alpha=.4, label="raw tangent points (beam-biased)")
best = rc_rank[0]; fbest = [c for c in rc_cands if c[0] == best["name"]][0][1]
a0.plot(R, fbest(R, *best["params"]), "r--", label=f"best law: {best['name']}")
a0.plot(R, model_bary(R, *pb), "g:", lw=2, label="baryons only (bulge+disc)")
a0.plot(R, model_full(R, *pf), "m-.", label="baryons + NFW dark halo")
a0.axvspan(0, Rlo, color="0.9"); a0.axvspan(Rhi, 30, color="0.9")
a0.set_xlim(0, 30); a0.set_ylim(0, 330); a0.set_xlabel("R [kpc]"); a0.set_ylabel("V_circ [km/s]")
a0.set_title("Rotation curve discovered by the neural Galaxy model"); a0.legend(fontsize=8)
a1 = ax[0, 1]
a1.fill_between(R, (Mm - Me) / 1e10, (Mm + Me) / 1e10, alpha=.3); a1.plot(R, Mm / 1e10, lw=2, label="M(<R) = V²R/G")
a1.plot(R, model_bary(R, pf[0]) ** 2 * R / G_kpc / 1e10, "g:", label="baryonic part (fit)")
a1.axvspan(Rhi, 30, color="0.9"); a1.set_xlim(0, 30)
a1.set_xlabel("R [kpc]"); a1.set_ylabel("M(<R) [10^10 Msun]"); a1.set_title("Enclosed mass"); a1.legend(fontsize=8)
a2 = ax[0, 2]
a2.fill_between(R, np.exp(Sm - Se) * 0 + SigHI.mean(0) - SigHI.std(0), SigHI.mean(0) + SigHI.std(0), alpha=.3)
a2.semilogy(R, SigHI.mean(0), lw=2, label="Σ_HI(R) neural")
fs = [c for c in sd_cands if c[0] == sd_rank[0]["name"]][0][1]
scale = SigHI.mean(0)[iR0] / np.exp(Sm[iR0])
a2.semilogy(R, np.exp(fs(R, *sd_rank[0]["params"])) * scale, "r--", label=f"law: {sd_rank[0]['name']}")
a2.axvspan(Rhi, 30, color="0.9"); a2.set_xlim(0, 30); a2.set_ylim(0.05, 50)
a2.set_xlabel("R [kpc]"); a2.set_ylabel("Σ_HI [Msun/pc²]"); a2.set_title("HI surface density"); a2.legend(fontsize=8)
a3 = ax[1, 0]
a3.fill_between(R, (hm - he) * 1e3 * 0.8814, (hm + he) * 1e3 * 0.8814, alpha=.3)
a3.plot(R, hm * 1e3 * 0.8814, lw=2, label="HI half-thickness (HWHM)")
ff = [c for c in fl_cands if c[0] == fl_rank[0]["name"]][0][1]
a3.plot(R, ff(R, *fl_rank[0]["params"]) * 1e3 * 0.8814, "r--", label=f"law: {fl_rank[0]['name']}")
a3.axvspan(Rhi, 30, color="0.9"); a3.set_xlim(0, 30); a3.set_yscale("log")
a3.set_xlabel("R [kpc]"); a3.set_ylabel("HWHM [pc]"); a3.set_title("Flaring of the HI disc"); a3.legend(fontsize=8)
a4 = ax[1, 1]
a4.fill_between(R, np.exp(lr_m - lr_e), np.exp(lr_m + lr_e), alpha=.3)
a4.semilogy(R, np.exp(lr_m), lw=2, label="ρ0(R) = σ²/(4πG h_g²)")
a4.axhline(0.1, color="k", ls=":", label="Oort limit ~0.1 Msun/pc³")
a4.axvspan(Rhi, 30, color="0.9"); a4.set_xlim(4, 30)
a4.set_xlabel("R [kpc]"); a4.set_ylabel("ρ_dyn midplane [Msun/pc³]"); a4.set_title("Vertical-equilibrium dynamical density"); a4.legend(fontsize=8)
a5 = ax[1, 2]
im = a5.imshow(face_m.T, origin="lower", extent=[xs[0], xs[-1], xs[0], xs[-1]], cmap="RdBu_r", vmin=-1, vmax=1)
a5.contour(xs, xs, warp_m.T * 1e3, levels=[-1500, -1000, -500, 500, 1000, 1500], colors="k", linewidths=.6)
a5.plot(R0, 0, "y*", ms=14); a5.plot(0, 0, "k+", ms=12)
th = np.linspace(0, 2 * np.pi, 200)
for rr in [R0, Rhi]: a5.plot(rr * np.cos(th), rr * np.sin(th), "k:", lw=.5)
if len(ridge): a5.plot(ridge[:, 1] * np.cos(np.radians(ridge[:, 0])), ridge[:, 1] * np.sin(np.radians(ridge[:, 0])), "g.-", label="ridge")
a5.set_xlim(-22, 22); a5.set_ylim(-22, 22); a5.set_aspect("equal")
a5.set_xlabel("x [kpc] (Sun at +8.2)"); a5.set_ylabel("y [kpc] (l=90° → +y)")
a5.set_title("Face-on HI arm modulation (colour) + warp contours (pc)")
plt.colorbar(im, ax=a5, label="ln(Σ/Σ_axisym)")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "galaxy_laws.png"), dpi=95)
print(json.dumps({k: v for k, v in out.items() if "laws" not in k and k != "spiral_ridge"}, indent=1, default=float))
if "spiral_ridge" in out: print("spiral pitch", out["spiral_ridge"]["pitch_deg"], "n points", len(out["spiral_ridge"]["points"]))
for key in ["surface_density_laws", "flaring_laws", "rho0_laws"]:
    print(key, [(d["name"], round(d["bic"], 1), np.round(d["params"], 3).tolist()) for d in out[key]])
