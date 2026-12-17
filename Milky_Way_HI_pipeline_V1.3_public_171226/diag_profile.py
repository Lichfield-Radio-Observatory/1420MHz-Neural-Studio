"""Diagnostic: profile likelihood of the rotation curve.
Start from a trained model, hold V(R) fixed to an alternative curve (or leave it free = control),
refit every other component for N steps, then compare full-data loss overall and by region.
Usage: python diag_profile.py VARIANT [STEPS] [START_PT]
  VARIANT: free | flat | lit | rising   (lit = 229 - 1.7 (R-8.12), Eilers+2019-like)
"""
import os, sys, json, time
import numpy as np, torch
from galaxy_model import load_model, build_geometry, R0, VDAT, HERE, gauge_fix, V0_ADOPTED

torch.set_num_threads(int(os.environ.get("NTHREADS", "1")))
VAR = sys.argv[1]; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 600
START = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "cache", "galaxy_nn_seed0.pt")
torch.manual_seed(1); rng = np.random.default_rng(1)
p = np.load(os.path.join(HERE, "cache", "pix.npz"))
sel = (np.abs(p["b"]) < 50) & (p["n"] >= 3)
idx = np.where(sel)[0][::2]
L, B = np.radians(p["l"][idx]), np.radians(p["b"][idx]); lg, bg = p["l"][idx], p["b"][idx]
Y = p["T"][idx].astype(np.float32); M = np.isfinite(Y) & (np.abs(VDAT) <= 196)[None]
Y = np.nan_to_num(Y); P = len(idx)
geo = build_geometry(L, B)
dY, dM = torch.tensor(Y), torch.tensor(M)
CH_W = torch.tensor(1.0 + 2.0 * (np.abs(VDAT) > 25), dtype=torch.float32)
model = load_model(START); model.train()
if os.environ.get("NOSUN"): model.dsun.requires_grad_(False)

if VAR != "free":
    Rk = np.linspace(0.1, 60, 600)
    if VAR == "flat":   Vk = np.full_like(Rk, 236.0)
    elif VAR == "lit":  Vk = 229.0 - 1.7 * (Rk - 8.12)
    elif VAR == "rising": Vk = 236.0 + 12.0 * (Rk - R0)
    Vk = np.where(Rk < 3, Vk[np.argmin(np.abs(Rk - 3))] * np.minimum(Rk / 1.0, 1.0), Vk)   # inner: untested anyway
    Rk_t, Vk_t = torch.tensor(Rk, dtype=torch.float32), torch.tensor(Vk, dtype=torch.float32)
    def Vfix(R):
        Rc = torch.clamp(R, Rk[0], Rk[-1])
        i = torch.clamp(torch.searchsorted(Rk_t, Rc.contiguous()), 1, len(Rk) - 1)
        w = (Rc - Rk_t[i - 1]) / (Rk_t[i] - Rk_t[i - 1])
        return Vk_t[i - 1] * (1 - w) + Vk_t[i] * w
    model.V = Vfix
    for q in model.fV.parameters(): q.requires_grad_(False)

def lossmat(pred, ix):
    res = (pred - dY[ix]) / 0.01
    return torch.where(res.abs() < 3, 0.5 * res ** 2, 3 * res.abs() - 4.5) * dM[ix] * CH_W

def full_eval():
    with torch.no_grad():
        Lm = torch.cat([lossmat(model.spectra(geo, torch.arange(i, min(i + 128, P))), torch.arange(i, min(i + 128, P))) for i in range(0, P, 128)]).numpy()
    W = (M * CH_W.numpy()[None])
    v = VDAT[None, :]; l_ = lg[:, None]; b_ = np.abs(bg)[:, None]
    regions = {
        "all": np.ones_like(Lm, bool),
        "inner_terminal (l20-90,|b|<15,v>+20)": (l_ > 20) & (l_ < 90) & (b_ < 15) & (v > 20),
        "inner_forbidden (l20-90,|b|<15,v<-20)": (l_ > 20) & (l_ < 90) & (b_ < 15) & (v < -20),
        "outer (l90-215,|b|<15,v<-20)": (l_ > 90) & (l_ < 215) & (b_ < 15) & (v < -20),
        "local |v|<=20": np.abs(v) <= 20 + 0 * l_,
        "highlat |b|>20": (b_ > 20) & (np.abs(v) < 200),
    }
    return {k: float((Lm * r).sum() / max((W * r).sum(), 1)) for k, r in regions.items()}

e0 = full_eval(); print(VAR, "start", json.dumps({k: round(v, 3) for k, v in e0.items()}), flush=True)
opt = torch.optim.Adam([q for q in model.parameters() if q.requires_grad], lr=1.5e-3)
t0 = time.time()
for step in range(STEPS):
    for g_ in opt.param_groups: g_["lr"] = 1.5e-3 * 0.5 * (1 + np.cos(np.pi * step / STEPS)) + 1e-4
    ix = torch.tensor(rng.choice(P, 96, replace=False))
    l_ = (lossmat(model.spectra(geo, ix), ix).sum() / (dM[ix] * CH_W).sum())
    # same smoothness/size penalties on arms & warp as training
    xs = torch.linspace(-25, 25, 40); XX, YY = torch.meshgrid(xs, xs, indexing="ij"); m = model.mxy(XX, YY)
    AP = float(os.environ.get("ARMPEN", "1.0"))
    r = AP * (1e-3 * (m ** 2).mean() * 100 + 1e-3 * ((m[1:] - m[:-1]) ** 2).mean() * 400 + 1e-3 * ((m[:, 1:] - m[:, :-1]) ** 2).mean() * 400)
    opt.zero_grad(); (l_ + r).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
    if step % 100 == 0: print(VAR, step, round(float(l_), 4), f"{time.time()-t0:.0f}s", flush=True)
e1 = full_eval()
with torch.no_grad():
    Rg = torch.linspace(3, 20, 18); Vr = model.V(Rg).numpy()
out = dict(variant=VAR, start=e0, end=e1, R=Rg.numpy().tolist(), V_gauge=gauge_fix(Vr, Rg.numpy()).tolist(),
           sig=model.sigmas().detach().numpy().tolist(), dsun=(10 * model.dsun.detach().numpy()).tolist(), frac=float(torch.sigmoid(model.lfrac)))
TAG = os.environ.get("TAG", VAR)
json.dump(out, open(os.path.join(HERE, "diag", f"profile_{TAG}.json"), "w"), indent=1)
torch.save({k: v for k, v in model.state_dict().items()}, os.path.join(HERE, "diag", f"profile_{TAG}.pt"))
print(VAR, "end", json.dumps({k: round(v, 3) for k, v in e1.items()}), flush=True)
