# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.6_301226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Fits with one quantity held at a set value and everything else free, to see what the recordings can tell.

If the misfit hardly rises when a quantity is held at a wrong value, the recordings do not measure it.  Each fit starts
from the best free fit, takes a short walk with the held value, and then settles as in step 5.

Usage: python held_values.py [--jobs 3] [--half 75 134 230 350 450] [--slope -1.7]
           half-thicknesses near the Sun in pc, and slopes of the rotation curve outside the Sun's orbit in km/s per kpc
           (-1.7 is the published slope of Eilers et al. 2019)
Takes some hours.  Then run python run_all.py --plots-only to put the result in the report.
"""
import argparse, glob, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from galaxy_model import HERE, METHOD, best_run

C = os.path.join(HERE, "cache")


def held_runs(folder=None):
    """The fits made by this program with the present method, by name."""
    out = []
    for f in sorted(glob.glob(os.path.join(folder or C, "held_*.npz"))):
        z = dict(np.load(f))
        if str(z.get("method")) == METHOD:
            out.append(z)
    return out


def one(job):
    name, *opt = job
    print("-->", name, flush=True)
    with open(os.path.join(HERE, "logs", name + ".log"), "w", encoding="utf-8") as fh:
        r = subprocess.run([sys.executable, os.path.join(HERE, "step5_galaxy_nn.py"), "--name", name, *opt], cwd=HERE,
                           env=dict(os.environ, NTHREADS="1", OMP_NUM_THREADS="1", PYTHONUTF8="1"), stdout=fh, stderr=subprocess.STDOUT)
    print("    done" if r.returncode == 0 else f"!!  failed, see logs/{name}.log", name, flush=True)
    return r.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 2 - 1), help="fits at a time (default: a little under half the processor)")
    ap.add_argument("--half", type=float, nargs="*", default=[75, 134, 230, 350, 450])
    ap.add_argument("--slope", type=float, nargs="*", default=[-1.7])
    ap.add_argument("--most", type=int, default=20000)
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    start = best_run()[1]
    jobs = [(f"held_h{h:g}", "--start", start, "--h0", f"{h:g}", "--most", str(a.most)) for h in a.half]
    jobs += [(f"held_s{s:g}", "--start", start, f"--outer-slope={s:g}", "--most", str(a.most)) for s in a.slope]
    print(f"{len(jobs)} fits from {os.path.basename(start)}, {a.jobs} at a time", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        bad = sum(r != 0 for r in ex.map(one, jobs))
    sys.exit(bad)


if __name__ == "__main__":
    main()
