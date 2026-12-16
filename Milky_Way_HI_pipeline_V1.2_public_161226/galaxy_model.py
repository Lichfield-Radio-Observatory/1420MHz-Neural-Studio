# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.2_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Shared definition of the physics-informed neural Galaxy model.

Used by step5_galaxy_nn.py (training) and step9_plots.py (evaluation / plots).
Attribute names match the saved state_dicts (cache/galaxy_nn_seed*.pt).
"""
import os, json
import numpy as np
import torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
R0 = 8.2                     # kpc, Sun-GC distance (fixed; GRAVITY 2019 = 8.18)
BEAM_FWHM = 14.69            # deg, from the solar transit (fig_sun.py)
BEAM_SIG = np.radians(BEAM_FWHM / 2.3548)
NS, ZMAX, SMAX = 140, 4.0, 40.0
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


def beam_nodes():
    t, w = np.polynomial.hermite.hermgauss(5)
    nodes, wts = [], []
    for i in range(5):
        for j in range(5):
            ww = w[i] * w[j] / np.pi
            if ww > 0.004:
                nodes.append((np.sqrt(2) * BEAM_SIG * t[i], np.sqrt(2) * BEAM_SIG * t[j])); wts.append(ww)
    return np.array(nodes), np.array(wts) / np.sum(wts)


NODES, WTS = beam_nodes()
NB = len(WTS)


def sub_dirs(l0, b0, nodes=NODES):
    e = np.stack([np.cos(b0) * np.cos(l0), np.cos(b0) * np.sin(l0), np.sin(b0)], -1)
    el = np.stack([-np.sin(l0), np.cos(l0), 0 * l0], -1)
    eb = np.stack([-np.sin(b0) * np.cos(l0), -np.sin(b0) * np.sin(l0), np.cos(b0)], -1)
    out_l, out_b = [], []
    for dx, dy in nodes:
        r = np.hypot(dx, dy)
        u = e if r == 0 else e * np.cos(r) + (dx * el + dy * eb) / r * np.sin(r)
        out_l.append(np.arctan2(u[:, 1], u[:, 0])); out_b.append(np.arcsin(np.clip(u[:, 2], -1, 1)))
    return np.stack(out_l, 1), np.stack(out_b, 1)


def build_geometry(L, B, beam=True):
    """L, B in radians (arrays).  beam=False gives a pencil beam (infinitely narrow)."""
    if beam:
        ls, bs = sub_dirs(L, B)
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
    g["wts"] = torch.tensor(WTS if beam else np.ones(1), dtype=torch.float32)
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
        with torch.no_grad():
            self.fV[-1].bias.fill_(2.08)
            self.fS[-1].bias.fill_(0.0)
            self.fh[-1].bias.fill_(-1.5)
        self.use_warp = False; self.use_xy = False

    def sigmas(self):
        if float(self.bounded) > 0.5:
            return torch.stack([2.0 + 6.0 * torch.sigmoid(self.lsig[0]), 6.0 + 9.0 * torch.sigmoid(self.lsig[1])])
        return torch.exp(self.lsig)

    def V(self, R):
        return 100.0 * nn.functional.softplus(self.fV((R / 10).unsqueeze(-1)).squeeze(-1))

    def Sigma(self, R):
        return torch.exp(self.fS((R / 10).unsqueeze(-1)).squeeze(-1))

    def h(self, R):
        return 0.03 + nn.functional.softplus(self.fh((R / 10).unsqueeze(-1)).squeeze(-1))

    def z0(self, R, X, Y):
        if not self.use_warp:
            return torch.zeros_like(R)
        ph = torch.atan2(Y, X)
        inp = torch.stack([R / 10, torch.cos(ph), torch.sin(ph)], -1)
        return self.fw(inp).squeeze(-1) * torch.clamp((R - 6.0) / 10, min=0) ** 2

    def mxy(self, X, Y):
        if not self.use_xy:
            return torch.zeros_like(X)
        f = torch.stack([X, Y], -1) @ self.B
        return self.fxy(torch.cat([torch.sin(f), torch.cos(f)], -1)).squeeze(-1)

    def density(self, X, Y, Z, R):
        h = self.h(R)
        zz = (Z + self.zsun - self.z0(R, X, Y)) / h
        return self.Sigma(R) / (2 * h) / torch.cosh(zz) ** 2 * torch.exp(self.mxy(X, Y))

    def spectra(self, g, ix=None):
        """Beam-averaged T/Tsys spectra on VDAT for geometry dict g (optionally a subset ix)."""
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


def load_model(path):
    m = Galaxy()
    sd = torch.load(path, map_location="cpu")
    if "bounded" not in sd:
        sd["bounded"] = torch.tensor(0.0)        # v1 model
    if "dsun" not in sd:
        sd["dsun"] = torch.zeros(3)              # v1/v2 model (no solar-motion term)
    m.load_state_dict(sd)
    m.use_warp = True; m.use_xy = True
    m.eval()
    return m


def predict(model, L, B, beam=True, chunk=128):
    """Model spectra (T/Tsys on VDAT) for directions L,B (radians)."""
    out = []
    with torch.no_grad():
        for i in range(0, len(L), chunk):
            g = build_geometry(L[i:i + chunk], B[i:i + chunk], beam=beam)
            out.append(model.spectra(g).numpy())
    return np.concatenate(out) if out else np.zeros((0, len(VDAT)))
