# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.6_301226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 5: physics-informed neural Galaxy model fitted to every LRO-H1 spectrum.

The Milky Way is described by small neural networks ("neural fields", see galaxy_model.py):
    V(R)            circular rotation speed                  (MLP, softplus > 0)
    Sigma(R)        HI surface density (arbitrary units)      (MLP, exp)
    h(R)            HI layer half-thickness (sech^2 profile)  (MLP; its value at the Sun is a number of its own)
    z0(R, phi)      warp / mid-plane displacement             (MLP, penalised)
    m(x, y)         non-axisymmetric (spiral-arm) modulation  (Fourier-feature MLP, penalised)
plus scalars: z_sun, two velocity dispersions + mixing fraction, saturation A = Ts/Tsys.

Forward model for each stacked pixel: a fine grid of directions inside the measured 14.7 deg Gaussian beam (sky.py:
about 300 for a typical pixel, more close to the plane), up to 140 points along each line of sight, LOS velocity
from circular rotation, Gaussian line broadening, radiative transfer T = A (1 - exp(-tau)), beam-weighted sum.

New in V1.4: the fine beam, and fits that settle.  Adam makes the first 2400 steps; then an exact search (L-BFGS)
goes on until the misfit falls by less than 0.0001 in 1000 steps.  Then the finished fit is looked at through a finer,
shifted grid that it was never fitted on: if the misfit is larger there, the fit has used gaps between the directions
and is marked NOT SOUND.  Versions up to V1.3 used 13 directions and stopped
after 3000 steps on 96 pixels at a time; their thickness, rotation and mass were wrong.

A GOOD MATCH IS NOT A MEASUREMENT.  See not_measured.py for what these fits do not tell, and run
python held_values.py to see it in your own data.

Note: V(R) is only determined up to added solid-body rotation (HI measures Omega - Omega0);
the absolute scale is adopted, from the motion of Sgr A* (galaxy_model.gauge_fix).

Usage: python step5_galaxy_nn.py SEED [--most 20000]
           SEED 0, 2, 4 ... start from random numbers; 1, 3, 5 ... from the published rotation curve and thickness
           (Eilers et al. 2019; Kalberla & Kerp 2009). All fits use the same pixels: they differ in their start.
       python step5_galaxy_nn.py --name held_h200 --start cache/galaxy_nn_seed0.pt --h0 200
           one quantity held, everything else free: --h0 half-thickness near the Sun (pc), or
           --outer-slope change of speed outside the Sun's orbit (km/s per kpc)
"""
import argparse, os, time
import numpy as np
import torch

import sky
from galaxy_model import (Galaxy, R0, VDAT, HERE, HALF, METHOD, V0_ADOPTED, gauge_fix, load_model, save_model)

CACHE = os.path.join(HERE, "cache")
FIRST = 2400                  # steps of Adam from a fresh start
SOUND = 1e-3                  # on the finer grid the misfit may differ by this much
SETTLED, OVER = 1e-4, 1000    # settled: the misfit falls by less than this over so many steps


def pixels():
    """The recordings: every second pixel within 50 degrees of the plane is fitted (the beam is 14.7 degrees wide),
    and a third of the others are held back to test the fit."""
    p = np.load(os.path.join(CACHE, "pix.npz"))
    assert np.allclose(p["v"], VDAT)
    sel = np.where((np.abs(p["b"]) < 50) & (p["n"] >= 3))[0]
    M = np.isfinite(p["T"]) & (np.abs(VDAT) <= 196)[None, :]
    if "valid" in p.files:                     # channels bridged in step 3 (no data) are not fitted
        M &= p["valid"]
    return dict(l=p["l"], b=p["b"], T=np.nan_to_num(p["T"]).astype(np.float32), M=M, use=sel[::2], held=sel[1::6])


# Kinematic information lives in the line wings; local gas near 0 km/s is dominated by small-scale structure a
# smooth disc cannot represent.  |V| > 25 km/s counts 3x.
CH_W = 1.0 + 2.0 * (np.abs(VDAT) > 25)


def score(T, M, pred, ix):
    """Misfit of each pixel (Huber loss, 1% of Tsys as the unit)."""
    e = np.abs(pred - T[ix]) / 0.01
    e = np.where(e < 3, 0.5 * e ** 2, 3 * e - 4.5)
    w = M[ix] * CH_W
    return (e * w).sum(1) / w.sum(1)


def smoothness(m):
    r, Rg_ = torch.tensor(0.0), torch.linspace(3, 30, 60)
    for f in (lambda R: m.V(R) / 200, lambda R: torch.log(m.Sigma(R)), lambda R: torch.log(m.h(R))):
        y = f(Rg_)
        r = r + 0.1 * ((y[2:] - 2 * y[1:-1] + y[:-2]) ** 2).sum()
    if m.use_xy:
        xs = torch.linspace(-25, 25, 40)
        a = m.mxy(*torch.meshgrid(xs, xs, indexing="ij"))
        r = r + 0.1 * (a ** 2).mean() + 0.4 * ((a[1:] - a[:-1]) ** 2).mean() + 0.4 * ((a[:, 1:] - a[:, :-1]) ** 2).mean()
    if m.use_warp:
        RR, PP = torch.meshgrid(torch.linspace(6, 30, 20), torch.linspace(-np.pi, np.pi, 24), indexing="ij")
        r = r + 1e-3 * (m.z0(RR, RR * torch.cos(PP), RR * torch.sin(PP)) ** 2).mean()
    return r


def teach_published(m):
    """Starting point for the odd seeds: a curve that falls by 1.7 km/s per kpc and a half-thickness of 150 pc at
    8.5 kpc that grows outwards with a scale length of 9.8 kpc. Only a start: the fit is free to leave it."""
    R = torch.linspace(0.3, 36, 140)
    V = V0_ADOPTED - 1.7 * (R - R0)
    lnh = torch.log(0.15e3 / HALF * torch.exp((torch.clamp(R, max=30.0) - 8.5) / 9.8))
    par = [*m.fV.parameters(), *m.fh.parameters(), m.lh]
    cost = lambda: ((m.V(R) - V) ** 2 / 25).mean() + ((torch.log(m.h(R)) - lnh) ** 2 / 0.0025).mean()
    opt = torch.optim.Adam(par, lr=4e-3)
    for i in range(2500):
        for g in opt.param_groups:
            g["lr"] = 4e-3 * 0.5 * (1 + np.cos(np.pi * i / 2500)) + 1e-5
        opt.zero_grad(); cost().backward(); opt.step()


def fit(name, seed=0, start=None, h0=None, outer_slope=None, most=20000, first=FIRST):
    torch.set_num_threads(int(os.environ.get("NTHREADS", "1")))
    torch.manual_seed(seed)
    d, t0 = pixels(), time.time()
    idx = d["use"]
    Y, W = torch.tensor(d["T"][idx]), torch.tensor(d["M"][idx] * CH_W, dtype=torch.float32)
    fine, coarse = sky.Sky(d["l"][idx], d["b"][idx]), sky.Sky(d["l"][idx], d["b"][idx], q=1.7)
    print(f"{name}: {len(idx)} pixels, {fine.n} directions on the grid", flush=True)

    if start:
        m = load_model(start); m.train()
        m.lh.requires_grad_(True)
    else:
        m = Galaxy()
        if seed % 2:
            teach_published(m)
    m.outer_slope = outer_slope
    if h0:
        m.hold_thickness(h0)
    par = [q for q in m.parameters() if q.requires_grad]
    n, best, hist = [0], [np.inf, None], []

    def goal(s):
        e = ((s(m) - Y) / 0.01).abs()
        misfit = (torch.where(e < 3, 0.5 * e ** 2, 3 * e - 4.5) * W).double().sum() / W.double().sum()
        return misfit + smoothness(m), misfit

    def oort_A():
        e = 0.05; v = m.V(torch.tensor([R0 - e, R0, R0 + e]))
        return float(0.5 * (v[1] / R0 - (v[2] - v[0]) / (2 * e)))

    def say(what, misfit):
        with torch.no_grad():
            half = HALF * float(m.h(torch.tensor([R0]))[0])
        print(f"step {n[0]} misfit {misfit:.5f} {what} | half-thickness {half:.0f} pc, Oort A {oort_A():.1f} "
              f"(neither is a measurement)  t {time.time() - t0:.0f}s", flush=True)

    def back():
        with torch.no_grad():
            for q, b in zip(par, best[1]):
                q.copy_(b)

    def walk(N, s, lr):
        """Steps of Adam, to get going after a jump of a held value or whenever the exact search is stuck."""
        opt = torch.optim.Adam(par, lr=lr)
        for i in range(N):
            for g in opt.param_groups:
                g["lr"] = lr * min(1, (i + 1) / 20) * 0.5 * (1 + np.cos(np.pi * i / N)) + 1e-5
            try:
                opt.zero_grad(); goal(s)[0].backward()
                good = bool(torch.isfinite(torch.nn.utils.clip_grad_norm_(par, 5.0)))
            except FloatingPointError:
                good = False
            if good:
                opt.step(); continue
            if best[1] is None:
                raise FloatingPointError("the fit ran away before its first exact search: try another seed")
            back()                              # a number ran away: go on from the best so far, half as fast
            lr *= 0.5; opt = torch.optim.Adam(par, lr=lr)
        n[0] += N

    # ---------------------------------------------------------------- a first fit
    if start:
        m.use_warp = m.use_xy = True
        walk(150, coarse, 1.5e-3)
    else:
        opt = torch.optim.Adam(par, lr=4e-3)
        for i in range(first):
            if i == int(0.35 * first):
                m.use_warp = True
            if i == int(0.5 * first):
                m.use_xy = True
                opt = torch.optim.Adam(par, lr=2e-3)
            for g in opt.param_groups:
                g["lr"] = max((4e-3 if i < 0.5 * first else 2e-3) * 0.5 * (1 + np.cos(np.pi * i / first)), 1e-4)
            total, misfit = goal(coarse if i < 0.8 * first else fine)
            opt.zero_grad(); total.backward()
            torch.nn.utils.clip_grad_norm_(par, 5.0)
            opt.step()
            if i % 200 == 0:
                n[0] = i; hist.append((i, float(misfit.detach()))); say("(first fit)", hist[-1][1])
        n[0] = first

    # ---------------------------------------------------------------- the exact search, until the fit has settled
    m.use_warp = m.use_xy = True
    track, stuck, settled = [], 0, False
    while n[0] < most:
        op = torch.optim.LBFGS(par, lr=1.0, max_iter=500, max_eval=500, history_size=60, line_search_fn="strong_wolfe",
                               tolerance_change=1e-12, tolerance_grad=1e-10)
        begin = n[0]

        def closure():
            op.zero_grad()
            total, _ = goal(fine)
            total.backward(); n[0] += 1
            if float(total.detach()) < best[0]:
                best[0], best[1] = float(total.detach()), [q.detach().clone() for q in par]
            return total
        try:
            op.step(closure)
        except FloatingPointError:
            n[0] += 1                           # a step went too far: the best so far comes back below
            if best[1] is None:
                raise
        back()
        with torch.no_grad():
            misfit = float(goal(fine)[1])
        track.append((n[0], best[0])); hist.append((n[0], misfit)); say("(settling)", misfit)
        old = [b for a, b in track if a <= n[0] - OVER]
        if old and old[-1] - best[0] < SETTLED:
            settled = True
            break
        if n[0] - begin < 450:
            stuck += 1
            walk(300, fine, 1e-3 * (0.5 if stuck % 2 else 1.0))

    # ---------------------------------------------------------------- export
    with torch.no_grad():
        Rg_ = torch.linspace(0.5, 30, 296)
        R = Rg_.numpy()
        pred = fine(m).numpy()
        both = np.r_[idx[::3], d["held"]]                 # the check: a finer grid that the fit has never seen
        pc = sky.Sky(d["l"][both], d["b"][both], check=True)(m).numpy()
        xs = torch.linspace(-25, 25, 101)
        XX, YY = torch.meshgrid(xs, xs, indexing="ij")
        RR = torch.sqrt(XX ** 2 + YY ** 2)
        out = dict(R=R, V=m.V(Rg_).numpy(), Sigma=m.Sigma(Rg_).numpy(), h=m.h(Rg_).numpy(), support=fine.support(m, R),
                   xs=xs.numpy(), face=(m.Sigma(RR) * torch.exp(m.mxy(XX, YY))).numpy(), warp=m.z0(RR, XX, YY).numpy(),
                   zsun=float(m.zsun), sig=m.sigmas().numpy(), frac=float(torch.sigmoid(m.lfrac)), A=float(torch.exp(m.lA)),
                   pred=pred, idx=idx, held=d["held"], loss=np.array(hist), R0=R0)
    sf, sc = score(d["T"], d["M"], pred, idx), score(d["T"], d["M"], pc, both)
    k = len(idx[::3])
    gap, sh = float(sc[:k].mean() - sf[::3].mean()), sc[k:]
    sound = abs(gap) < SOUND
    i0 = int(np.argmin(np.abs(R - R0)))
    Vg = gauge_fix(out["V"], R)
    out.update(method=METHOD, name=name, seed=seed, settled=settled, steps=n[0], total=best[0], misfit=sf.mean(), misfit_held=sh.mean(), gap=gap, sound=sound,
               h0=np.nan if h0 is None else h0, outer_slope=np.nan if outer_slope is None else outer_slope,
               half=HALF * out["h"][i0], oort_A=0.5 * (V0_ADOPTED / R0 - np.gradient(Vg, R)[i0]), V12=np.interp(12, R, Vg))
    save_model(m, os.path.join(CACHE, name + ".pt"))
    np.savez_compressed(os.path.join(CACHE, name + ".npz"), **out)
    print(f"done {name}: misfit {sf.mean():.5f}, on the {len(sh)} held-back pixels {sh.mean():.5f}, {n[0]} steps, "
          f"on a finer grid {gap:+.5f} ({'sound' if sound else 'NOT SOUND: the fit uses gaps between the directions'}), "
          f"{'settled' if settled else 'NOT SETTLED (more steps: --most)'}, {time.time() - t0:.0f} s", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seed", nargs="?", type=int, default=0)
    ap.add_argument("--name"); ap.add_argument("--start"); ap.add_argument("--h0", type=float)
    ap.add_argument("--outer-slope", type=float); ap.add_argument("--most", type=int, default=20000)
    a = ap.parse_args()
    fit(a.name or f"galaxy_nn_seed{a.seed}", a.seed, a.start, a.h0, a.outer_slope, a.most)
