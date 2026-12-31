# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.6_301226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 6: what the fits of step 5 tell, and what they do not.

Writes cache/results.json and figures/fits_compared.png.  The picture lays all the fits on top of each other: the free
ones and, if held_values.py has been run, those with one quantity held.  They match the same spectra about equally
well, so where they differ nothing is measured.

New in V1.4.  Versions up to V1.3 fitted formulas ("laws") to the rotation curve, the thickness, the gas density and the
warp, and worked out masses from them (cache/laws.json).  Those are withdrawn: see not_measured.py.
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from galaxy_model import HERE, HALF, METHOD, R0, V0_ADOPTED, best_run, gauge_fix, load_runs
from held_values import held_runs
from not_measured import NOT_MEASURED, FROM_ADOPTED, RULE, WHY_OLD
from version import VERSION_RELEASE

G_KPC = 4.30091e-6                 # kpc (km/s)^2 / Msun
V0_ERR = 5.0                       # km/s: Omega_sun 30.32 +- 0.27 and R0 8.2 +- 0.1 kpc give 3.6; rounded up

runs = load_runs()
if not runs:
    raise SystemExit("No fits of the Galaxy model yet: run step5_galaxy_nn.py first.")
best, best_pt = best_run()
sound = [r for r in runs if bool(r["sound"])]
held = held_runs()
R = best["R"]
sup = np.convolve(best["support"], np.ones(9) / 9, "same")
ok = sup > 0.02 * sup.max()
Rlo, Rhi = float(R[ok].min()), float(R[ok].max())
M0 = V0_ADOPTED ** 2 * R0 / G_KPC
# The brightness scale: the published amount of hydrogen near the Sun, 2 x 3e20 per cm2 (Dickey & Lockman 1990)
Tsys = [6.0e20 / (1.823e18 * float(r["A"]) * np.interp(R0, r["R"], r["Sigma"])) for r in sound]

# "About equally well": the misfit is within 10 % of the lowest one (free fits from different starts differ by more than that)
sh = [r for r in held if bool(r["sound"])]
low = min(float(r["misfit"]) for r in sound + sh)
near = lambda r: bool(r["sound"]) and float(r["misfit"]) <= 1.1 * low
one = lambda r: dict(name=str(r["name"]), misfit=float(r["misfit"]), misfit_held_back=float(r["misfit_held"]),
                     misfit_change_on_finer_grid=float(r["gap"]), sound=bool(r["sound"]), settled=bool(r["settled"]),
                     matches_about_equally_well=near(r), steps=int(r["steps"]))
out = dict(
    pipeline=VERSION_RELEASE, method=METHOD,
    adopted=dict(R0_kpc=R0, V0_kms=[float(V0_ADOPTED), V0_ERR], note=FROM_ADOPTED,
                 mass_inside_R0_Msun=[M0, M0 * 2 * V0_ERR / V0_ADOPTED],
                 solar_orbit_Myr=2 * np.pi * R0 * 3.0857e16 / V0_ADOPTED / 3.156e13),
    not_measured=dict(rule=RULE, quantities=[dict(quantity=a, why=b) for a, b in NOT_MEASURED], earlier_versions=WHY_OLD),
    R_supported=[Rlo, Rhi], Tsys_from_model_K=[float(np.mean(Tsys)), float(np.std(Tsys, ddof=1)) if len(Tsys) > 1 else None],
    best_fit=str(best["name"]), n_runs=len(runs), fits=[one(r) for r in runs],
    held_values=[dict(one(r), half_thickness_pc=None if np.isnan(r["h0"]) else float(r["h0"]),
                      outer_slope_kms_per_kpc=None if np.isnan(r["outer_slope"]) else float(r["outer_slope"]),
                      total_above_best=float(r["total"]) - float(best["total"])) for r in held])
# Up to five Galaxies that match about equally well, from the thinnest layer to the thickest, for the picture in the Studio's film: not measurements
like = sorted((r for r in sound + sh if near(r)), key=lambda r: float(r["half"]))
like = [like[i] for i in sorted(set(np.linspace(0, len(like) - 1, 5).round().astype(int)))]
Rp = np.linspace(max(Rlo, 4), min(Rhi, 18), 29)
out["profile_R_kpc"] = [round(float(x), 2) for x in Rp]
out["profiles"] = [dict(name=str(r["name"]), note="not a measurement", half_thickness_pc=[round(HALF * float(np.interp(x, r["R"], r["h"]))) for x in Rp]) for r in like]
json.dump(out, open(os.path.join(HERE, "cache", "results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

print(f"{len(runs)} free fits, {len(sound)} sound; the best is {best['name']} (misfit {float(best['misfit']):.5f})")
for r in runs + held:
    k = one(r)
    print(f"  {k['name']:22s} misfit {k['misfit']:.5f}  held back {k['misfit_held_back']:.5f}  finer grid {k['misfit_change_on_finer_grid']:+.5f}"
          f"  {'sound' if k['sound'] else 'NOT SOUND'}, {'settled' if k['settled'] else 'NOT SETTLED'}")
print(f"adopted: V0 = {V0_ADOPTED:.0f} +- {V0_ERR:.0f} km/s; mass inside the Sun's orbit from it: {M0 / 1e11:.2f} x 10^11 Msun")

# ---------------------------------------------------------------- one sky, many Galaxies
fig, ax = plt.subplots(2, 3, figsize=(19, 11.5))
every = [(r, "C0", 1.8, "-" if near(r) else ":") for r in sound] + [(r, "0.45", 1.1, "-" if near(r) else ":") for r in sh]
far = sum(not near(r) for r in sound + sh)


def curves(a, f, log=False):
    for r, c, w, ls in every:
        a.plot(r["R"], f(r), color=c, lw=w, ls=ls, alpha=.9)
    a.axvspan(0, Rlo, color="0.93", zorder=0); a.axvspan(Rhi, 25, color="0.93", zorder=0); a.axvline(R0, color="k", lw=.6, ls=":")
    a.set_xlim(2, 20); a.set_xlabel("R [kpc]  (grey: little or no gas recorded; dotted: the Sun)")
    if log:
        a.set_yscale("log")


a = ax[0, 0]; curves(a, lambda r: gauge_fix(r["V"], r["R"]))
a.set_ylim(100, 400); a.set_ylabel("rotation speed [km/s]"); a.set_title("Rotation curve")
a.plot([], [], color="C0", lw=1.8, label=f"{len(sound)} free fits")
if sh:
    a.plot([], [], color="0.45", label=f"{len(sh)} fits with one quantity held")
if far:
    a.plot([], [], color="k", lw=1, ls=":", label=f"dotted: match{'es' if far == 1 else ''} worse ({far})")
a.legend(loc="upper left")
a = ax[0, 1]; curves(a, lambda r: HALF * r["h"], log=True)
a.set_ylabel("half-thickness [pc]"); a.set_title("Thickness of the hydrogen layer")
a = ax[0, 2]; curves(a, lambda r: r["Sigma"] / np.interp(R0, r["R"], r["Sigma"]), log=True)
a.set_ylim(.02, 30); a.set_ylabel("gas per area, 1 at the Sun"); a.set_title("How the gas thins outwards")
ph = np.radians(np.arange(-180, 181, 3)); a = ax[1, 0]
for r, c, w, ls in every:
    xs = r["xs"]; j = lambda x: np.clip(np.round((x - xs[0]) / (xs[1] - xs[0])).astype(int), 0, len(xs) - 1)
    a.plot(np.degrees(ph), 1e3 * r["warp"][j(11 * np.cos(ph)), j(11 * np.sin(ph))], color=c, lw=w, ls=ls, alpha=.9)
a.axhline(0, color="k", lw=.6); a.set_xlabel("angle around the Galactic centre [deg] (0 = towards the Sun)")
a.set_ylabel("height of the mid-plane [pc]"); a.set_title("Warp, 11 kpc from the centre")
a = ax[1, 1]
h = sorted((float(r["h0"]), float(r["total"]) - float(best["total"])) for r in sh if np.isfinite(r["h0"]))
h = [q for q in h if np.isfinite(q[1])]           # a fit that was stopped in its first stage has no total yet
if h:
    a.plot(*zip(*h), "ko-"); a.set_xscale("log"); a.set_xticks([x for x, _ in h]); a.set_xticklabels([f"{x:.0f}" for x, _ in h])
    a.minorticks_off(); a.axhline(0, color="C0", lw=1); a.set_ylim(min(0, min(y for _, y in h)) - 4e-4, max(max(y for _, y in h) * 1.2, .002))
    a.set_xlabel("half-thickness near the Sun held at [pc]"); a.set_ylabel("misfit above the best free fit")
    a.set_title(f"Held thickness (the misfit itself is {float(best['misfit']):.3f})")
else:
    a.axis("off"); a.text(.5, .5, "Fits that agree with each other are still\nno measurement. Tick \"also fit with held values\"\n(or run python held_values.py) to see how little\nthe match changes with a layer of 75 to 450 pc,\nor with an outer curve that has to fall.", ha="center", va="center", fontsize=13)
a = ax[1, 2]; xs = best["xs"]; XX, YY = np.meshgrid(xs, xs, indexing="ij")
arm = np.log(best["face"] / np.interp(np.hypot(XX, YY), best["R"], best["Sigma"]))
im = a.imshow(arm.T, origin="lower", extent=[xs[0], xs[-1]] * 2, cmap="RdBu_r", vmin=-1.5, vmax=1.5)
a.plot(R0, 0, "y*", ms=14, mec="k"); a.plot(0, 0, "k+", ms=10); a.set_xlim(-20, 20); a.set_ylim(-20, 20)
a.set_xlabel("x [kpc]"); a.set_ylabel("y [kpc]"); a.set_title("Extra gas (red) in the best fit only")
plt.colorbar(im, ax=a, label="ln(density / smooth disc)")
fig.suptitle("NOT MEASUREMENTS: " + ("the Galaxies with solid lines" if far else "these Galaxies") + " all match the same recordings about equally well", fontsize=17, weight="bold", color="#b00020")
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figures", "fits_compared.png"), dpi=95); plt.close(fig)
