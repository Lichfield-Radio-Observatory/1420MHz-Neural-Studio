# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.6_301226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""One-command pipeline: LRO-H1 ezCol drift scans -> calibrated spectra -> neural Galaxy model
-> plot gallery -> HTML and Word report.

Usage (PowerShell, from this folder):
    python run_all.py                         # run everything, reuse cached steps that are up to date
    python run_all.py --data "D:\\other\\data" # a different folder of ezCol .txt files
    python run_all.py --plots-only            # just redo results, validation, plot gallery and report
    python run_all.py --retrain --seeds 4     # fit the Galaxy model again
    python run_all.py --held                  # also hold the thickness and the outer curve at set values, to see what
                                              # your recordings can tell (adds some hours)
    python run_all.py --force                 # redo every step from the raw files

Outputs: figures/gallery/*.png (+ index.json), figures/*.png, figures/stacked/ (stacked spectra: PNG/SVG/CSV,
3D HTML, animation), cache/*.json, report/index.html

New in V1.6: no observing site is built in. The Sun is taken as seen from the centre of the Earth. Results made by V1.5 stay in use.

New in V1.5: every channel lies at the frequency at which ezCol tuned it. Before, the speeds were too low, for LRO-H1 by 1.0 km/s
near zero and 1.6 km/s at -70 km/s. A project made by an older version is worked out again from the raw files, with new fits.

New in V1.4: each fit follows the beam with a fine grid of directions and goes on until it settles, so that it takes about
an hour instead of ten minutes. Results made by V1.3 or earlier are put aside in old_results_V1.3/ and not used, because
their thickness, rotation and masses are wrong.
"""
import argparse, glob, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(HERE, "cache")


def newer(target, *sources):
    t = os.path.join(C, target)
    if not os.path.exists(t):
        return False
    return all(os.path.getmtime(t) >= os.path.getmtime(s) for s in sources if os.path.exists(s))


def run(script, *args, env=None, log=None):
    t0 = time.time()
    e = dict(os.environ, PYTHONUTF8="1", **(env or {}))
    print(f"--> {script} {' '.join(args)}", flush=True)
    if log:
        with open(log, "w", encoding="utf-8") as fh:
            r = subprocess.run([sys.executable, os.path.join(HERE, script), *args], cwd=HERE, env=e, stdout=fh, stderr=subprocess.STDOUT)
    else:
        r = subprocess.run([sys.executable, os.path.join(HERE, script), *args], cwd=HERE, env=e)
    if r.returncode != 0:
        sys.exit(f"!! {script} failed (exit {r.returncode})" + (f", see {log}" if log else ""))
    print(f"    done in {time.time() - t0:.0f}s", flush=True)


def put_aside_old_results():
    """Fits by V1.3 or earlier, and everything worked out from them, go to old_results_V1.3/ (nothing is deleted)."""
    from galaxy_model import OldFit, fit_files
    try:
        fit_files(); old = False
    except OldFit:
        old = True
    if not (old or os.path.exists(os.path.join(C, "laws.json"))):
        return
    to = os.path.join(HERE, "old_results_V1.3")
    k = 0
    while os.path.exists(to):
        k += 1; to = os.path.join(HERE, f"old_results_V1.3_{k}")
    os.makedirs(to)
    names = [os.path.join("cache", os.path.basename(f)) for f in glob.glob(os.path.join(C, "galaxy_nn_seed*")) + glob.glob(os.path.join(C, "old_galaxy_nn_seed*"))]
    names += [os.path.join("cache", n) for n in ("laws.json", "relationship_slopes.json", "validation.json", "arms.json", "arms3d.json", "pred_all_seed0.npy")]
    names += ["report", os.path.join("figures", "gallery"), os.path.join("figures", "stacked")]
    names += [os.path.join("figures", n) for n in ("galaxy_laws.png", "model_vs_data.png", "milky_way_disc.png", "arm_ridges_lv.png", "milky_way_arms_3d.html",
                                                   "milky_way_surface_3d.html", "arms3d_oblique.png", "arms3d_views.png", "arms3d_gas_layer.png", "arms3d_heights.png",
                                                   "galaxy_surface3d_data.png", "galaxy_surface3d_extrapolated.png", "galaxy_surface3d_compare.png")]
    names += [n for n in ("step6_laws.py", "step13_surface3d.py", "laws_lib.py", "diag_profile.py") if os.path.exists(os.path.join(HERE, n))]
    for n in names:
        if os.path.exists(os.path.join(HERE, n)):
            os.makedirs(os.path.dirname(os.path.join(to, n)), exist_ok=True)
            os.replace(os.path.join(HERE, n), os.path.join(to, n))
    from not_measured import WHY_OLD
    with open(os.path.join(to, "READ_ME_FIRST.txt"), "w", encoding="utf-8") as fh:
        fh.write("Results made by version V1.3 or earlier. Do not use their thickness, outer rotation curve, Oort's constants, masses, "
                 "densities or warp.\n" + WHY_OLD + "\n")
    print(f"Results of an earlier version put aside in {os.path.basename(to)} (nothing deleted): their Galaxy model is wrong.", flush=True)


def old_speeds():
    """Was cache/raw.npz made by V1.4 or earlier, which put the channels half a channel too high in frequency?"""
    f = os.path.join(C, "raw.npz")
    if not os.path.exists(f):
        return False
    import numpy as np
    with np.load(f) as z:
        return "speeds" not in z.files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="folder containing ezCol .txt files (default: D:/LRO-H1-test-data/data)")
    ap.add_argument("--force", action="store_true", help="redo all steps from the raw files")
    ap.add_argument("--retrain", action="store_true", help="retrain the neural Galaxy model even if fits exist")
    ap.add_argument("--plots-only", action="store_true", help="only results, validation, plot gallery and report")
    ap.add_argument("--seeds", type=int, default=4, help="number of fits from different starting points (default 4)")
    ap.add_argument("--most", type=int, default=20000, help="a fit stops when it has settled, or after this many steps (default 20000)")
    ap.add_argument("--put-aside", action="store_true", help="only move results made by V1.3 or earlier to old_results_V1.3/")
    ap.add_argument("--held", action="store_true", help="also make the fits with held values (held_values.py)")
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args()
    env = {"LRO_DATA": a.data} if a.data else {}
    for d in ("logs", "cache", "figures"):              # a new project folder has none of them
        os.makedirs(os.path.join(HERE, d), exist_ok=True)
    from version import VERSION_RELEASE, tag
    from not_measured import RULE
    print(f"Milky Way HI pipeline {VERSION_RELEASE} - outputs tagged {tag()}", flush=True)
    print("EXPERIMENTAL machine-learning analysis: the networks learn from limited data (one small telescope), and\n"
          "the Galaxy model and maps are approximations that can be wrong. See DISCLAIMER.txt.\n", flush=True)
    T0 = time.time()
    put_aside_old_results()
    if a.put_aside:
        return

    old = old_speeds()
    if old:
        print("The results in this folder were made by V1.4 or earlier: their speeds are too low by 1.0 to 1.6 km/s (half a channel).\n" + (
              "The plots keep these speeds. For the right ones run the whole analysis again (without --plots-only)." if a.plots_only else
              "Everything is worked out again from the raw files, with new fits of the Galaxy model.") + "\n", flush=True)
    if not a.plots_only:
        # 1. parse + pointing (az 163 -> 173 correction inside step1)
        if a.force or old or not os.path.exists(os.path.join(C, "raw.npz")):
            run("step1_parse.py", env=env)
        # beam from the Sun, combined Sun figure, RFI characterisation + mask
        raw = os.path.join(C, "raw.npz")
        if a.force or not newer("beam.json", raw):
            run("step0_beam.py")
        run("fig_sun.py")
        if a.force or not newer("rfi_mask_classical.npz", raw):
            run("rfi_analysis.py")          # classical characterisation + statistics for the report
        if a.force or not newer("rfi_mask.npz", raw, os.path.join(HERE, "hi_rfi_clean", "rfi_unet_weights.npz")):
            run("rfi_nn_mask.py", log=os.path.join(HERE, "logs", "rfi_nn_mask.log"))   # neural-network mask used for calibration
        # 2-4. calibration, stacking, classic analyses, HVC search
        if a.force or not newer("cal.npz", raw, os.path.join(C, "rfi_mask.npz")):
            run("step2_calibrate.py")
        if a.force or not newer("pix.npz", os.path.join(C, "cal.npz")):
            run("step3_grid.py")
        run("step4_classic.py")
        run("step4b_hvc.py")
        # 5. fits of the neural Galaxy model (in parallel, on about half of the processor)
        pix = os.path.join(C, "pix.npz")
        todo = [s for s in range(a.seeds)
                if a.force or a.retrain or not newer(f"galaxy_nn_seed{s}.pt", pix)]
        if todo:
            ncpu = os.cpu_count() or 4
            par = max(1, min(len(todo), ncpu // 2))
            thr = str(max(1, (ncpu // 2) // par))
            print(f"--> {len(todo)} fit(s) of the neural Galaxy model, {par} at a time, each until it settles or for {a.most} steps "
                  f"(this takes some hours; progress in logs/nn_seed*.log) ...", flush=True)
            with ThreadPoolExecutor(par) as ex:
                list(ex.map(lambda s: run("step5_galaxy_nn.py", str(s), "--most", str(a.most), env={"NTHREADS": thr},
                                          log=os.path.join(HERE, "logs", f"nn_seed{s}.log")), todo))
        # fits beyond --seeds are put aside
        for f in os.listdir(C):
            if f.startswith("galaxy_nn_seed") and int(f[14:].split(".")[0]) >= a.seeds:
                os.replace(os.path.join(C, f), os.path.join(C, "old_" + f))
        if todo:                                # fits with held values start from the best free fit: made again only with --held
            for f in glob.glob(os.path.join(C, "held_*")):
                os.replace(f, os.path.join(C, "old_" + os.path.basename(f)))
        if a.held:
            run("held_values.py", "--most", str(a.most))

    # 6-12. results, validation, plot gallery, maps, report
    run("step6_results.py")
    run("step7_validate.py")
    run("step11_disc_diagram.py")   # finds the arms, which the gallery's stacked spectra then name
    run("step12_arms3d.py")
    run("step9_plots.py")
    if not a.no_report:
        run("step8_report.py")
        run("step10_docx.py")
        if os.path.exists(os.path.join(HERE, "save_release.py")):      # not in the Neural Studio
            run("save_release.py")      # copies to Documents/Milky Way HI Neural Network (versioned names)
    print(f"\nAll done in {(time.time() - T0) / 60:.1f} min.\n  Gallery: figures/gallery/  ({len(os.listdir(os.path.join(HERE, 'figures', 'gallery')))} files)"
          f"\n  Report:  report/Milky_Way_HI_report_{tag()}.docx and .html\n  Results: cache/results.json\n\n" + RULE + " See 'What is not measured' in the report.")


if __name__ == "__main__":
    main()
