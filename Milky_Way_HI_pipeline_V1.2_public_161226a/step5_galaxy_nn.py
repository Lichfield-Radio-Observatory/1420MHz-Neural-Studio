# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.2_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 5: physics-informed neural Galaxy model fitted to every LRO-H1 spectrum.

The Milky Way is described by small neural networks ("neural fields", see galaxy_model.py):
    V(R)            circular rotation speed                  (MLP, softplus > 0)
    Sigma(R)        HI surface density (arbitrary units)      (MLP, exp)
    h(R)            HI layer half-thickness (sech^2 profile)  (MLP, softplus)
    z0(R, phi)      warp / mid-plane displacement             (MLP, penalised)
    m(x, y)         non-axisymmetric (spiral-arm) modulation  (Fourier-feature MLP, penalised)
plus scalars: z_sun, two velocity dispersions + mixing fraction, saturation A = Ts/Tsys.

Forward model for each stacked pixel: 21 directions inside the measured 14.7 deg Gaussian beam,
140 points along each line of sight, LOS velocity from circular rotation, Gaussian line
broadening, radiative transfer T = A (1 - exp(-tau)), beam-weighted sum.  Fitted with Adam.

Note: V(R) is only determined up to added solid-body rotation (HI measures Omega - Omega0);
the absolute scale is fixed afterwards in step6_laws.py (galaxy_model.gauge_fix).

Usage: python step5_galaxy_nn.py SEED [STEPS]   (SEED>0 bootstraps the pixel set)
"""
import os, sys, time
import numpy as np
import torch

from galaxy_model import (Galaxy, build_geometry, R0, VDAT, HERE)

torch.set_num_threads(int(os.environ.get("NTHREADS", "4")))
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
torch.manual_seed(SEED); rng = np.random.default_rng(SEED)

# ------------------------------------------------------------------ data
p = np.load(os.path.join(HERE, "cache", "pix.npz"))
vdat = p["v"]
assert np.allclose(vdat, VDAT)
sel = (np.abs(p["b"]) < 50) & (p["n"] >= 3)
idx = np.where(sel)[0][::2]                # 2 deg spacing (beam is 14.7 deg)
if SEED > 0:                               # bootstrap resample of pixels
    idx = rng.choice(idx, len(idx), replace=True)
L, B = np.radians(p["l"][idx]), np.radians(p["b"][idx])
Y = p["T"][idx].astype(np.float32)
M = np.isfinite(Y) & (np.abs(vdat) <= 196)[None, :]
if "valid" in p.files:                     # channels bridged in step 3 (no data) are not fitted
    M &= p["valid"][idx]
Y = np.nan_to_num(Y)
P = len(idx)
print(f"seed {SEED}: {P} pixels", flush=True)
geo = build_geometry(L, B)
data_Y, data_M = torch.tensor(Y), torch.tensor(M)
# v2: kinematic information lives in the line wings; local gas near 0 km/s is dominated by
# small-scale structure a smooth disc cannot represent.  Up-weight |V|>25 km/s by 3x.
CH_W = torch.tensor(1.0 + 2.0 * (np.abs(vdat) > 25), dtype=torch.float32)
model = Galaxy()


def regulariser():
    r = torch.tensor(0.0)
    Rg_ = torch.linspace(3, 30, 60)
    for f in [lambda R: model.V(R) / 200, lambda R: torch.log(model.Sigma(R)), lambda R: torch.log(model.h(R))]:
        y = f(Rg_)
        r = r + 1e-1 * ((y[2:] - 2 * y[1:-1] + y[:-2]) ** 2).sum()
    if model.use_xy:
        xs = torch.linspace(-25, 25, 40)
        XX, YY = torch.meshgrid(xs, xs, indexing="ij")
        m = model.mxy(XX, YY)
        r = r + 1e-3 * (m ** 2).mean() * 100                                   # v2: 3x lighter than v1
        r = r + 1e-3 * ((m[1:] - m[:-1]) ** 2).mean() * 400 + 1e-3 * ((m[:, 1:] - m[:, :-1]) ** 2).mean() * 400
    if model.use_warp:
        ph = torch.linspace(-np.pi, np.pi, 24)
        RR, PP = torch.meshgrid(torch.linspace(6, 30, 20), ph, indexing="ij")
        z = model.z0(RR, RR * torch.cos(PP), RR * torch.sin(PP))
        r = r + 1e-3 * (z ** 2).mean()
    return r


def loss_fn(ix):
    pred = model.spectra(geo, ix)
    res = (pred - data_Y[ix]) / 0.01
    hub = torch.where(res.abs() < 3, 0.5 * res ** 2, 3 * res.abs() - 4.5)
    w = data_M[ix] * CH_W
    return (hub * w).sum() / w.sum()


opt = torch.optim.Adam(model.parameters(), lr=4e-3)
BS = 96
t0 = time.time()
hist_loss = []
for step in range(STEPS):
    if step == int(0.35 * STEPS):
        model.use_warp = True
    if step == int(0.5 * STEPS):
        model.use_xy = True
        opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    lr_scale = 0.5 * (1 + np.cos(np.pi * min(1.0, step / STEPS)))
    for g_ in opt.param_groups:
        g_["lr"] = g_["lr"] if step < 50 else max((4e-3 if step < 0.5 * STEPS else 2e-3) * lr_scale, 1e-4)
    ix = torch.tensor(rng.choice(P, BS, replace=False))
    L_ = loss_fn(ix); Rz = regulariser()
    opt.zero_grad(); (L_ + Rz).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    opt.step()
    hist_loss.append(float(L_.detach()))
    if step % 100 == 0 or step == STEPS - 1:
        with torch.no_grad():
            V0 = float(model.V(torch.tensor([R0]))[0])
        print(f"step {step} loss {np.mean(hist_loss[-100:]):.3f} reg {float(Rz):.3f} V0(raw) {V0:.1f} "
              f"sig {model.sigmas().detach().numpy().round(1)} f {float(torch.sigmoid(model.lfrac)):.2f} "
              f"A {float(torch.exp(model.lA)):.2f} zsun {float(model.zsun)*1000:.0f}pc  t {time.time()-t0:.0f}s", flush=True)

# ------------------------------------------------------------------ export
with torch.no_grad():
    Rg_ = torch.linspace(0.5, 30, 296)
    pred_all = torch.cat([model.spectra(geo, torch.arange(i, min(i + 128, P))) for i in range(0, P, 128)]).numpy()
    supp = np.zeros(len(Rg_))      # data support: emission weight per R bin, weighted by velocity leverage |sin l|
    for i in range(0, P, 128):
        ix = torch.arange(i, min(i + 128, P))
        g = {k_: v_[ix] for k_, v_ in geo.items() if k_ != "wts"}
        n = model.density(g["X"], g["Y"], g["Z"], g["R"]) * g["ds"] * geo["wts"].view(1, -1, 1)
        wv = n * g["slcb"].abs()
        supp += np.histogram(g["R"].numpy().ravel(), bins=np.r_[Rg_.numpy() - 0.05, 30.05], weights=wv.numpy().ravel())[0]
    xs = torch.linspace(-25, 25, 101)
    XX, YY = torch.meshgrid(xs, xs, indexing="ij")
    RR = torch.sqrt(XX ** 2 + YY ** 2)
    face = (model.Sigma(RR) * torch.exp(model.mxy(XX, YY))).numpy()
    warp = model.z0(RR, XX, YY).numpy()
    out = dict(R=Rg_.numpy(), V=model.V(Rg_).numpy(), Sigma=model.Sigma(Rg_).numpy(), h=model.h(Rg_).numpy(),
               support=supp, xs=xs.numpy(), face=face, warp=warp, zsun=float(model.zsun),
               sig=model.sigmas().numpy(), frac=float(torch.sigmoid(model.lfrac)), A=float(torch.exp(model.lA)),
               pred=pred_all, idx=idx, loss=np.array(hist_loss), R0=R0)
np.savez_compressed(os.path.join(HERE, "cache", f"galaxy_nn_seed{SEED}.npz"), **out)
torch.save(model.state_dict(), os.path.join(HERE, "cache", f"galaxy_nn_seed{SEED}.pt"))
print("done", time.time() - t0)
