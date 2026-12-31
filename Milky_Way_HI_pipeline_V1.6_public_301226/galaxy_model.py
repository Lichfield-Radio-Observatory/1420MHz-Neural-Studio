# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.6_301226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Shared definition of the physics-informed neural Galaxy model.

Used by step5_galaxy_nn.py (fitting) and the plotting steps.  V1.4: the beam is followed by sky.py, on a fine grid of
directions.  Versions up to V1.3 followed 13 directions across the beam and stopped their fits too early; fits made
by them are refused by load_model and load_runs, because their thickness, rotation and mass are wrong.
"""
import glob, json, os
import numpy as np
import torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
R0 = 8.2                     # kpc, Sun-GC distance (fixed; GRAVITY 2019 = 8.18)
BEAM_FWHM = 14.69            # deg, from the solar transit (fig_sun.py)
NS, ZMAX, SMAX = 140, 4.0, 40.0
METHOD = "V1.4 fine beam"    # written into every fit; fits without it are not used
HALF = 881.4                 # half-thickness (HWHM, pc) of a sech^2 layer of scale 1 kpc
ARM_MAX = 8.0                # an arm is at most this many times denser than the smooth disc (or thinner)
H_FLOOR = 0.055              # kpc: the layer is nowhere thinner than 48 pc (half-thickness), because the beam grid
                             # (0.25 degree at best) cannot follow a thinner one far away
DV = 2.0
VEXT = np.arange(-300, 300.01, DV)
NV = len(VEXT)
VDAT = np.arange(-200.0, 200.01, 2.0)    # data grid (step2_calibrate.VGRID)
IV0 = int(np.argmin(np.abs(VEXT - VDAT[0])))

# Absolute rotation scale.  HI velocities only measure R*(Omega(R) - Omega0): adding solid-body
# rotation to V(R) changes no spectrum.  The scale is fixed afterwards from the reflex proper motion
# of Sgr A* (Reid & Brunthaler 2020): Omega_sun = 30.32 km/s/kpc, minus V_sun,pec = 12.24 km/s.
OMEGA_SUN = 30.32
V_SUN_PEC = 12.24
V0_ADOPTED = OMEGA_SUN * R0 - V_SUN_PEC       # ~236 km/s


def gauge_fix(V, R, V0=V0_ADOPTED):
    """Return V'(R) = V(R) + (R/R0)(V0 - V(R0)): same Omega(R)-Omega0 (what HI measures), set V(R0)=V0."""
    V = np.asarray(V, float)
    VR0 = np.array([np.interp(R0, R, v) for v in np.atleast_2d(V)])
    out = np.atleast_2d(V) + (np.asarray(R)[None, :] / R0) * (V0 - VR0)[:, None]
    return out if V.ndim == 2 else out[0]


def sub_dirs(l0, b0, nodes):
    """Directions at the offsets nodes (radians) from l0, b0."""
    e = np.stack([np.cos(b0) * np.cos(l0), np.cos(b0) * np.sin(l0), np.sin(b0)], -1)
    el = np.stack([-np.sin(l0), np.cos(l0), 0 * l0], -1)
    eb = np.stack([-np.sin(b0) * np.cos(l0), -np.sin(b0) * np.sin(l0), np.cos(b0)], -1)
    out_l, out_b = [], []
    for dx, dy in nodes:
        r = np.hypot(dx, dy)
        u = e if r == 0 else e * np.cos(r) + (dx * el + dy * eb) / r * np.sin(r)
        out_l.append(np.arctan2(u[:, 1], u[:, 0])); out_b.append(np.arcsin(np.clip(u[:, 2], -1, 1)))
    return np.stack(out_l, 1), np.stack(out_b, 1)


def build_geometry(L, B, nodes=None, wts=None):
    """L, B in radians (arrays).  One infinitely narrow line of sight each, or one for each of the offsets nodes
    (sky.exact uses 420).  The spectra that are compared with the recordings come from sky.Sky."""
    if nodes is not None:
        ls, bs = sub_dirs(L, B, nodes)
    else:
        ls, bs = L[:, None], B[:, None]
    smax = np.minimum(SMAX, ZMAX / np.maximum(np.abs(np.sin(bs)), 1e-3))
    k = (np.arange(1, NS + 1) - 0.5) / NS
    s = smax[..., None] * k ** 2
    ds = smax[..., None] * 2 * k / NS
    cb, sb_, cl, sl = np.cos(bs)[..., None], np.sin(bs)[..., None], np.cos(ls)[..., None], np.sin(ls)[..., None]
    X = R0 - s * cb * cl
    Yg = s * cb * sl
    Z = s * sb_
    Rg = np.sqrt(X ** 2 + Yg ** 2)
    g = {k_: torch.tensor(v_, dtype=torch.float32) for k_, v_ in
         dict(X=X, Y=Yg, Z=Z, R=Rg, ds=ds, slcb=(sl * cb), s=s).items()}
    g["wts"] = torch.tensor(np.ones(1) if wts is None else wts, dtype=torch.float32)
    return g


def mlp(i, o, h=32, d=2):
    layers, n = [], i
    for _ in range(d):
        layers += [nn.Linear(n, h), nn.SiLU()]; n = h
    layers += [nn.Linear(n, o)]
    return nn.Sequential(*layers)


class Galaxy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fV, self.fS, self.fh = mlp(1, 1), mlp(1, 1), mlp(1, 1)
        self.fw = mlp(3, 1, 24)
        self.B = nn.Parameter(torch.randn(2, 24) * 0.25, requires_grad=False)
        self.fxy = mlp(48, 1, 48)
        self.zsun = nn.Parameter(torch.tensor(0.0))
        self.lsig = nn.Parameter(torch.tensor([np.log(4.0), np.log(12.0)], dtype=torch.float32))
        self.lfrac = nn.Parameter(torch.tensor(0.0))
        self.lA = nn.Parameter(torch.tensor(np.log(0.6), dtype=torch.float32))
        # v2: velocity dispersions bounded to physical ranges (cold 2-8, warm 6-15 km/s).
        # v1 state_dicts lack this buffer and load with bounded=0 (unbounded exp parameterisation).
        self.register_buffer("bounded", torch.tensor(1.0))
        # v3: correction to the Sun's peculiar motion relative to the LSR (dU, dV, dW in km/s; U to the
        # Galactic centre, V along rotation, W to the NGP).  The classic 20 km/s solar motion used in
        # step1 is only good to a few km/s, and a residual V-component looks to a rotation-curve fit
        # like a kink in Omega(R) at R0, i.e. a biased Oort A.  Fitted jointly with the Galaxy.
        self.dsun = nn.Parameter(torch.zeros(3))
        self.lh = nn.Parameter(torch.tensor(np.log(0.2), dtype=torch.float32))   # the layer's thickness at the Sun, free or held
        self.outer_slope = None        # a number (km/s per kpc) holds the curve outside the Sun's orbit to a straight line
        with torch.no_grad():
            self.fV[-1].bias.fill_(2.08)
            self.fS[-1].bias.fill_(0.0)
            self.fh[-1].bias.fill_(-1.5)
        self.use_warp = False; self.use_xy = False

    def sigmas(self):
        if float(self.bounded) > 0.5:
            return torch.stack([2.0 + 6.0 * torch.sigmoid(self.lsig[0]), 6.0 + 9.0 * torch.sigmoid(self.lsig[1])])
        return torch.exp(self.lsig)

    def _V(self, R):
        return 100.0 * nn.functional.softplus(self.fV((R / 10).unsqueeze(-1)).squeeze(-1))

    def V(self, R):
        if self.outer_slope is None:
            return self._V(R)
        v0 = self._V(torch.tensor([R0]))[0]                   # free inside, a straight line of the held slope outside
        return self._V(torch.clamp(R, max=R0)) + torch.clamp(R - R0, min=0) * (v0 / R0 + self.outer_slope - V0_ADOPTED / R0)

    def Sigma(self, R):                                       # the gas fades out beyond 25 kpc: trial fits put razor-thin sheets of it at 40 kpc
        return torch.exp(self.fS((R / 10).unsqueeze(-1)).squeeze(-1)) * torch.exp(-(torch.clamp(R - 25, min=0) / 4) ** 2)

    def _sp(self, R):
        return torch.log(nn.functional.softplus(self.fh((R / 10).unsqueeze(-1)).squeeze(-1)) + 1e-30)

    def h(self, R):
        """sech^2 scale of the layer (kpc). lh is its value at the Sun; the network gives how it changes with R."""
        return H_FLOOR + torch.exp(torch.clamp(self.lh + self._sp(R) - self._sp(torch.tensor([R0]))[0], max=1.609))

    def hold_thickness(self, half_pc):
        """Hold the half-thickness (HWHM, pc) near the Sun at this value."""
        with torch.no_grad():
            self.lh.copy_(torch.log(torch.tensor(float(half_pc) / HALF - H_FLOOR)))
        self.lh.requires_grad_(False)

    def z0(self, R, X, Y):
        if not self.use_warp:
            return torch.zeros_like(R)
        ph = torch.atan2(Y, X)
        inp = torch.stack([R / 10, torch.cos(ph), torch.sin(ph)], -1)
        return self.fw(inp).squeeze(-1) * torch.clamp((R - 6.0) / 10, min=0) ** 2

    def mxy(self, X, Y):
        """ln of the arm modulation: at most a factor of ARM_MAX either way, and fading out beyond 18 kpc.  Without
        these limits long fits hid gas thousands of times too dense in the outer disc, between the beam's directions."""
        if not self.use_xy:
            return torch.zeros_like(X)
        f = torch.stack([X, Y], -1) @ self.B
        a = self.fxy(torch.cat([torch.sin(f), torch.cos(f)], -1)).squeeze(-1)
        c = float(np.log(ARM_MAX))
        return c * torch.tanh(a / c) * torch.exp(-(torch.clamp(torch.hypot(X, Y) - 18.0, min=0) / 5.0) ** 2)

    def density(self, X, Y, Z, R):
        h = self.h(R)
        zz = (Z + self.zsun - self.z0(R, X, Y)) / h
        return self.Sigma(R) / (2 * h) / torch.cosh(zz) ** 2 * torch.exp(self.mxy(X, Y))

    def spectra(self, g, ix=None):
        """T/Tsys spectra on VDAT for the lines of sight of build_geometry (optionally a subset ix)."""
        if ix is not None:
            g = {k_: (v_[ix] if k_ != "wts" else v_) for k_, v_ in g.items()}
        n = self.density(g["X"], g["Y"], g["Z"], g["R"])
        V = self.V(g["R"]); V0 = self.V(torch.tensor([R0]))[0]
        vlos = (V * R0 / g["R"] - V0) * g["slcb"]
        # observer peculiar-motion residual: v_obs gets -(dU cos l cos b + dV sin l cos b + dW sin b)
        clcb = (R0 - g["X"]) / g["s"]; sbb = g["Z"] / g["s"]
        d = 10.0 * self.dsun                      # parameter in units of 10 km/s (Adam step-size)
        vlos = vlos - (d[0] * clcb + d[1] * g["slcb"] + d[2] * sbb)
        wgt = n * g["ds"]
        bsz, nb, ns = wgt.shape
        pos = (vlos - VEXT[0]) / DV
        i0 = torch.clamp(pos.floor(), 0, NV - 2)
        fr = torch.clamp(pos - i0, 0, 1)
        i0 = i0.long()
        hist = torch.zeros(bsz * nb, NV)
        hist.scatter_add_(1, i0.reshape(bsz * nb, ns), (wgt * (1 - fr)).reshape(bsz * nb, ns))
        hist.scatter_add_(1, (i0 + 1).reshape(bsz * nb, ns), (wgt * fr).reshape(bsz * nb, ns))
        sig = self.sigmas(); fr2 = torch.sigmoid(self.lfrac)
        u = torch.arange(-30, 31, dtype=torch.float32) * DV
        k1 = torch.exp(-0.5 * (u / sig[0]) ** 2); k1 = k1 / k1.sum()
        k2 = torch.exp(-0.5 * (u / sig[1]) ** 2); k2 = k2 / k2.sum()
        ker = ((1 - fr2) * k1 + fr2 * k2) / DV
        tau = nn.functional.conv1d(hist.unsqueeze(1), ker.flip(0).view(1, 1, -1), padding=30).squeeze(1)
        T = torch.exp(self.lA) * (1 - torch.exp(-tau))
        T = (T.view(bsz, nb, NV) * g["wts"].view(1, nb, 1)).sum(1)
        return T[:, IV0:IV0 + len(VDAT)]


class OldFit(RuntimeError):
    """A fit made by pipeline V1.3 or earlier."""


OLD_FIT = ("was made by version V1.3 or earlier of this analysis. Its beam was too coarse (13 directions) and it was "
           "stopped too early, so its thickness, rotation and mass are wrong. Fit the Galaxy model again: "
           "python run_all.py --retrain")


def load_model(path):
    f = torch.load(path, map_location="cpu")
    if not (isinstance(f, dict) and f.get("method") == METHOD):
        raise OldFit("%s %s" % (os.path.basename(path), OLD_FIT))
    m = Galaxy()
    m.load_state_dict(f["state"])
    m.outer_slope = f["outer_slope"]
    m.use_warp = True; m.use_xy = True
    m.eval()
    return m


def save_model(m, path):
    torch.save(dict(method=METHOD, state=m.state_dict(), outer_slope=m.outer_slope), path)


def fit_files(folder=None, ext="npz"):
    """The free fits of the Galaxy model in folder (default: cache), all made by the present method."""
    fs = sorted(glob.glob(os.path.join(folder or os.path.join(HERE, "cache"), "galaxy_nn_seed*." + ext)))
    for f in fs if ext == "npz" else []:
        with np.load(f) as z:
            if "method" not in z.files or str(z["method"]) != METHOD:
                raise OldFit("%s %s" % (os.path.basename(f), OLD_FIT))
    return fs


def load_runs(folder=None):
    """Everything saved about the free fits, one dict per fit."""
    return [dict(np.load(f)) for f in fit_files(folder)]


def best_run(folder=None):
    """The sound free fit with the lowest misfit: its .npz as a dict, and the path of its model (.pt)."""
    runs = [(f, r) for f, r in zip(fit_files(folder), load_runs(folder)) if bool(r["sound"])]
    if not runs:
        raise RuntimeError("no sound fit of the Galaxy model: run python run_all.py --retrain, with more --seeds")
    f, r = min(runs, key=lambda fr: float(fr[1]["total"]))
    return r, f[:-4] + ".pt"


def best_prediction(p):
    """The best fit's spectra (T/Tsys) for every pixel of the map p, kept in cache/pred_all.npz; and the path of its model."""
    f, pt = os.path.join(HERE, "cache", "pred_all.npz"), best_run()[1]
    stamp = f"{os.path.basename(pt)} {os.path.getmtime(pt):.0f}"
    if os.path.exists(f):
        with np.load(f) as z:
            if str(z["fit"]) == stamp and len(z["T"]) == len(p["l"]):
                return z["T"], pt
    print("predicting all pixels ...", flush=True)
    T = predict(load_model(pt), np.radians(p["l"]), np.radians(p["b"]))
    np.savez_compressed(f, T=T, fit=stamp)
    return T, pt


def predict(model, L, B, beam=True, chunk=1600):
    """Model spectra (T/Tsys on VDAT) for directions L, B (radians), through the beam (sky.py) or with an infinitely
    narrow one."""
    out = []
    with torch.no_grad():
        for i in range(0, len(L), chunk if beam else 128):
            if beam:
                import sky
                out.append(sky.Sky(np.degrees(L[i:i + chunk]), np.degrees(B[i:i + chunk]))(model).numpy())
            else:
                out.append(model.spectra(build_geometry(L[i:i + 128], B[i:i + 128])).numpy())
    return np.concatenate(out) if out else np.zeros((0, len(VDAT)))
