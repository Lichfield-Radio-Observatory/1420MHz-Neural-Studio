# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.2_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""One-command pipeline: LRO-H1 ezCol drift scans -> calibrated spectra -> neural Galaxy model
-> laws -> wide plot gallery -> HTML report.

Usage (PowerShell, from this folder):
    python run_all.py                         # run everything, reuse cached steps that are up to date
    python run_all.py --data "D:\\other\\data" # a different folder of ezCol .txt files
    python run_all.py --plots-only            # just redo laws, validation, plot gallery and report
    python run_all.py --retrain --seeds 4 --steps 3000
    python run_all.py --force                 # redo every step from the raw files

Outputs: figures/gallery/*.png (+ index.json), figures/*.png, cache/*.json, report/index.html
"""
import argparse, os, subprocess, sys, time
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


def main():
    print("EXPERIMENTAL machine-learning analysis: the networks learn from limited data (one small telescope), and\n"
          "the Galaxy model, laws and maps are approximations that can be wrong. See DISCLAIMER.txt.\n", flush=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="folder containing ezCol .txt files (default: D:/LRO-H1-test-data/data)")
    ap.add_argument("--force", action="store_true", help="redo all steps from the raw files")
    ap.add_argument("--retrain", action="store_true", help="retrain the neural Galaxy model even if fits exist")
    ap.add_argument("--plots-only", action="store_true", help="only laws, validation, plot gallery and report")
    ap.add_argument("--seeds", type=int, default=4, help="ensemble size: seed 0 = all data, others = bootstrap (default 4)")
    ap.add_argument("--steps", type=int, default=3000, help="training steps per fit (default 3000)")
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args()
    env = {"LRO_DATA": a.data} if a.data else {}
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    from version import VERSION_RELEASE, tag
    print(f"Milky Way HI pipeline {VERSION_RELEASE} - outputs tagged {tag()}", flush=True)
    T0 = time.time()

    if not a.plots_only:
        # 1. parse + pointing (az 163 -> 173 correction inside step1)
        if a.force or not os.path.exists(os.path.join(C, "raw.npz")):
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
        # 5. neural Galaxy ensemble (parallel; one CPU thread per fit)
        pix = os.path.join(C, "pix.npz")
        todo = [s for s in range(a.seeds)
                if a.force or a.retrain or not newer(f"galaxy_nn_seed{s}.pt", pix)]
        if todo:
            ncpu = os.cpu_count() or 4
            par = max(1, min(len(todo), ncpu // 2))
            thr = str(max(1, (ncpu // 2) // par))
            print(f"--> training {len(todo)} neural Galaxy fit(s), {par} in parallel, {a.steps} steps each "
                  f"(logs/nn_seed*.log) ...", flush=True)
            with ThreadPoolExecutor(par) as ex:
                list(ex.map(lambda s: run("step5_galaxy_nn.py", str(s), str(a.steps), env={"NTHREADS": thr},
                                          log=os.path.join(HERE, "logs", f"nn_seed{s}.log")), todo))
        # drop stale ensemble members beyond --seeds
        for f in os.listdir(C):
            if f.startswith("galaxy_nn_seed") and int(f[14:].split(".")[0]) >= a.seeds:
                os.replace(os.path.join(C, f), os.path.join(C, "old_" + f))

    # 6-9. laws, validation, plot gallery, report
    run("step6_laws.py", log=os.path.join(HERE, "logs", "step6_laws.log"))
    run("step7_validate.py")
    run("step9_plots.py")
    run("step11_disc_diagram.py")
    run("step12_arms3d.py")
    run("step13_surface3d.py")
    if not a.no_report:
        run("step8_report.py")
        run("step10_docx.py")
        run("save_release.py")          # copies to Documents/Milky Way HI Neural Network (versioned names)
    print(f"\nAll done in {(time.time() - T0) / 60:.1f} min.\n  Gallery: figures/gallery/  ({len(os.listdir(os.path.join(HERE, 'figures', 'gallery')))} files)"
          f"\n  Report:  report/Milky_Way_HI_report_{tag()}.docx and .html\n  Laws:    cache/laws.json")


if __name__ == "__main__":
    main()
