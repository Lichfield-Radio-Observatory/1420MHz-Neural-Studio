# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.6_301226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""The sky of a model Galaxy, seen through the telescope's wide beam (new in V1.4).

Versions up to V1.3 followed only 13 directions across the 14.7 degree beam. The gaps between them (about 8 degrees)
are wider than the distant gas layer looks from here, so the fits came out wrong. Here the sky is worked out once on
a fine grid of directions (2 degrees in longitude, and 0.25 to 0.5 degree in latitude close to the Galactic plane), and every
pointing takes its beam's average of that grid. At one longitude the model's fields depend only on the distance along
the plane, so all latitudes share them, and a step over the whole map takes a fraction of a second.

A fit that goes on for thousands of steps finds every gap in the grid: with longitudes 5.9 degrees apart, a trial
version hid dense gas between them, and its good match was worth nothing. So the longitudes are close together, the
arms are limited (galaxy_model.mxy), and step 5 looks at every finished fit through a grid that it was not fitted on.
"""
import warnings

import numpy as np
import torch

import galaxy_model as G
from galaxy_model import R0, VEXT, DV, NV, IV0, VDAT

warnings.filterwarnings("ignore", message=".*[Ss]parse.*")
torch.set_flush_denormal(True)
RS, NR = 0.05, 1000                       # table of the radial functions: step (kpc) and length
RG = torch.arange(NR) * RS
TH = 0.5                                  # step in latitude (degrees) close to the plane; half of it closest in
BANDS = ((0, 12, 140), (12, 24.01, 100), (24.01, 90, 70))   # |b| from, to, points along each line of sight


def nodes(sig, bmax, q=1.0, check=False):
    """Longitudes and latitudes of the grid (degrees) for a beam of this sigma; q > 1 makes it coarser. check: the grid
    for testing a finished fit, twice as fine both ways and shifted, so that it looks between the directions of the fit."""
    dl = min(2.0, 0.95 * sig) * q
    dl = 360 / np.ceil(360 / dl)
    f, o, b = min(1.0, 0.4 * sig) * q, min(4.0, 0.95 * sig) * q, [0.0]
    while b[-1] < bmax:
        step = (min(f, TH / 2) if b[-1] < 4 * TH - 1e-6 else min(f, TH) if b[-1] < 8 * TH - 1e-6 else
                f if b[-1] < 11.9 else min(2.0 * q, o) if b[-1] < 24 else o)
        b.append(b[-1] + step)
    b = np.array(b)
    L, B = np.arange(0, 360 - 1e-6, dl), np.r_[-b[:0:-1], b]
    if check:
        L, B = np.arange(dl / 4, 360, dl / 2), np.sort(np.r_[B, (B[1:] + B[:-1]) / 2])
    return L, B


def _t(a):
    return torch.tensor(np.asarray(a), dtype=torch.float32)


class _Mix(torch.autograd.Function):
    """The beam's average (a sparse matrix), with its exact gradient."""
    @staticmethod
    def forward(ctx, T, s):
        ctx.s = s
        return s.W @ T

    @staticmethod
    def backward(ctx, g):
        return ctx.s.WT @ g, None


class Sky:
    """Pointings l, b (degrees) of a telescope with a Gaussian beam of this sigma (degrees). Sky(...)(model) gives
    the beam-averaged spectra T/Tsys on VDAT, one row per pointing."""

    def __init__(self, l, b, sig=None, cut=3.0, q=1.0, check=False):
        l, b = np.asarray(l, float), np.asarray(b, float)
        sig = G.BEAM_FWHM / 2.3548 if sig is None else sig
        L, B = nodes(sig, min(88.0, np.abs(b).max() + cut * sig), q, check)
        hb = np.gradient(B)
        self.P = len(l)
        lr, br, bg = np.radians(l)[:, None], np.radians(b)[:, None], np.radians(B)
        I, J, W = [], [], []
        for k in range(0, self.P, 200):                                   # which grid directions each beam sees
            s_ = slice(k, k + 200)
            c = (np.sin(br[s_])[..., None] * np.sin(bg) +
                 np.cos(br[s_])[..., None] * np.cos(bg) * np.cos(lr[s_] - np.radians(L)[None])[..., None])
            r = np.degrees(np.arccos(np.clip(c, -1, 1)))
            w = np.where(r < cut * sig, np.exp(-0.5 * (r / sig) ** 2), 0) * hb * np.cos(bg)
            w /= w.sum((1, 2), keepdims=True)
            i, x, y = np.nonzero(w)
            I.append(i + k); J.append(x * len(B) + y); W.append(w[i, x, y])
        I, J, W = map(np.concatenate, (I, J, W))
        need = np.zeros((len(L), len(B)), bool)
        need.reshape(-1)[J] = True
        pos, n0, self.bands = np.full(need.size, -1), 0, []
        for lo, hi, ns in BANDS:                     # near the plane 40 kpc deep; higher up the line of sight leaves the layer sooner
            jb = np.flatnonzero((np.abs(B) >= lo - 1e-9) & (np.abs(B) < hi - 1e-9))
            il = np.flatnonzero(need[:, jb].any(1))
            if not len(jb) or not len(il):
                continue
            ns = int(round(ns / min(q, 2.0)))
            dm = G.SMAX if lo == 0 else min(G.SMAX, G.ZMAX / np.tan(np.radians(lo)))
            k = (np.arange(1, ns + 1) - 0.5) / ns
            d, dd, l_ = dm * k ** 2, dm * 2 * k / ns, np.radians(L[il])      # d: distance along the plane
            X, Y = R0 - d[None] * np.cos(l_)[:, None], d[None] * np.sin(l_)[:, None]
            R = np.hypot(X, Y)
            cb, sb, tb = np.cos(bg[jb]), np.sin(bg[jb]), np.tan(bg[jb])
            m = len(il) * len(jb)
            rp = np.clip(R.ravel() / RS, 0, NR - 1.001)
            z = tb[:, None] * d[None]
            self.bands.append(dict(
                ri=torch.tensor(rp.astype(np.int64)), rf=_t(rp - np.floor(rp)), R0R=_t(R0 / R), X=_t(X), Y=_t(Y), R=_t(R),
                sl=_t(np.sin(l_))[:, None], cl=_t(np.cos(l_))[:, None], z=_t(z)[None], cb=_t(cb)[None, :, None],
                sb=_t(sb)[None, :, None], ds=_t(dd[None] / cb[:, None] * (np.abs(z) <= G.ZMAX))[None],
                row=(torch.arange(m) * NV).view(len(il), len(jb), 1), m=m))
            pos[(il[:, None] * len(B) + jb[None]).ravel()] = n0 + np.arange(m)
            n0 += m
        self.n = n0                                  # directions on the grid
        val = torch.tensor(W, dtype=torch.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.W = torch.sparse_coo_tensor(torch.tensor(np.stack([I, pos[J]])), val, (self.P, n0)).coalesce().to_sparse_csr()
            self.WT = torch.sparse_coo_tensor(torch.tensor(np.stack([pos[J], I])), val, (n0, self.P)).coalesce().to_sparse_csr()

    @staticmethod
    def _bins(w, D, z0, ih, zs, d2, g):
        """The gas along every line of sight, put into its speed bins. Each piece of gas is spread over three bins
        with smooth weights (a quadratic spline): two bins left sharp grooves in the misfit, and fits got stuck there."""
        nl, nb = w.shape[0], g["ds"].shape[1]
        a = torch.exp(-2 * ((g["z"] + zs - z0[:, None]) * ih[:, None]).abs())
        n = 4 * a / (1 + a) ** 2 * D[:, None] * g["ds"]                    # sech^2 layer
        p = (w[:, None] * g["cb"] - d2 * g["sb"] - float(VEXT[0])) / DV
        j = torch.floor(p.detach().clamp(1, NV - 2) + 0.5)
        f = (p - j).clamp(-0.5, 0.5)
        j = (j.long() + g["row"]).reshape(-1)
        lo, up = 0.5 * (0.5 - f) ** 2 * n, 0.5 * (0.5 + f) ** 2 * n
        H = torch.zeros(nl * nb * NV)
        H = H.index_add(0, j - 1, lo.reshape(-1)).index_add(0, j, (n - lo - up).reshape(-1)).index_add(0, j + 1, up.reshape(-1))
        return H.view(nl * nb, NV)

    def grid(self, m):
        """T/Tsys for every direction of the grid."""
        V0 = m.V(torch.tensor([R0]))[0]
        rg = RG.clone(); rg[0] = 1e-3
        TB = torch.stack([m.V(rg), torch.log(m.Sigma(rg) + 1e-12), torch.log(m.h(rg))])
        d, sg, f2 = 10 * m.dsun, m.sigmas(), torch.sigmoid(m.lfrac)
        # the line's own width as a matrix from speed bins to recorded speeds (the spline above is itself DV/2 wide)
        u = torch.arange(-60, 61, dtype=torch.float32) * DV
        k1, k2 = (torch.exp(-0.5 * u ** 2 / (s_ ** 2 - 0.25 * DV ** 2)) for s_ in (sg[0], sg[1]))
        ker = ((1 - f2) * k1 / k1.sum() + f2 * k2 / k2.sum()) / DV
        q = torch.arange(NV)[:, None] - (IV0 + torch.arange(len(VDAT)))[None]
        K = torch.where(q.abs() <= 60, ker[(60 - q).clamp(0, 120)], torch.zeros(()))
        out = []
        for g in self.bands:
            X, Y, R = g["X"], g["Y"], g["R"]
            F = torch.lerp(TB.index_select(1, g["ri"]), TB.index_select(1, g["ri"] + 1), g["rf"]).view(3, *R.shape)
            h = torch.exp(F[2])
            w = (F[0] * g["R0R"] - V0 - d[1]) * g["sl"] - d[0] * g["cl"]
            D, z0 = torch.exp(F[1] + m.mxy(X, Y)) / (2 * h), m.z0(R, X, Y)
            if not all(bool(torch.isfinite(a.detach().sum())) for a in (w, D, z0, h)):
                raise FloatingPointError("the model has left the numbers")
            out.append(self._bins(w, D, z0, 1 / h, m.zsun, d[2], g))
        return -torch.exp(m.lA) * torch.expm1(-(torch.cat(out) @ K))

    def __call__(self, m):
        return _Mix.apply(self.grid(m), self)

    def support(self, m, R):
        """How much of the recorded light comes from each distance R (kpc) from the Galactic centre, weighted by |sin l|."""
        q, s, n0 = (self.WT @ torch.ones(self.P, 1)).squeeze(1), np.zeros(len(R)), 0
        dR = R[1] - R[0]
        for g in self.bands:
            RG_ = g["R"]; h = m.h(RG_)
            a = torch.exp(-2 * ((g["z"] + m.zsun - m.z0(RG_, g["X"], g["Y"])[:, None]) / h[:, None]).abs())
            n = (4 * a / (1 + a) ** 2 * (m.Sigma(RG_) * torch.exp(m.mxy(g["X"], g["Y"])) / (2 * h))[:, None] * g["ds"] *
                 (g["sl"].abs()[:, None] * g["cb"]) * q[n0:n0 + g["m"]].view(RG_.shape[0], -1, 1))
            n0 += g["m"]
            s += np.histogram(RG_.numpy().ravel(), bins=np.r_[R - dR / 2, R[-1] + dR / 2], weights=n.sum(1).numpy().ravel())[0]
        return s


def exact(m, l, b, sig=None, step=1.5, chunk=24):
    """The spectra of a few pointings with about 420 directions across the beam and none of the grid's short cuts:
    the yardstick for the grid (python sky.py)."""
    sig = G.BEAM_FWHM / 2.3548 if sig is None else sig
    X, Y = np.meshgrid(np.arange(-40, 41) * step, np.arange(-40, 41) * step)
    r = np.hypot(X, Y); k = r < 3 * sig
    nd, w = np.radians(np.c_[X[k], Y[k]]), np.exp(-0.5 * (r[k] / sig) ** 2)
    out = []
    with torch.no_grad():
        for i in range(0, len(l), chunk):
            g = G.build_geometry(np.radians(l[i:i + chunk]), np.radians(b[i:i + chunk]), nodes=nd, wts=w / w.sum())
            out.append(m.spectra(g).numpy())
    return np.concatenate(out)


if __name__ == "__main__":                 # python sky.py [FIT.pt]: the grid against 420 directions, on 10 pointings
    import sys, time
    torch.manual_seed(1); torch.set_num_threads(1)
    m = G.load_model(sys.argv[1]) if len(sys.argv) > 1 else G.Galaxy()
    rng = np.random.default_rng(1)
    l, b = rng.uniform(30, 215, 10), np.r_[rng.uniform(-15, 15, 7), rng.uniform(-45, 45, 3)]
    s = Sky(l, b); t0 = time.time()
    with torch.no_grad():
        y = s(m).numpy()
    e = exact(m, l, b)
    print("%d directions on the grid; brightest %.4f, largest difference from 420 directions %.5f (%.2f%%), %.1f s" % (
        s.n, e.max(), np.abs(y - e).max(), 100 * np.abs(y - e).max() / e.max(), time.time() - t0))
