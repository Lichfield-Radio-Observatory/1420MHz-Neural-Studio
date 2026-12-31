# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.6_301226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Where the recorded hydrogen lies, from its velocity (kinematic distances).  Used by steps 11 and 12.

The distances come from a flat rotation curve at the adopted speed, not from the neural Galaxy model: its outer curve
is not measured.  Gas outside the Sun's orbit has one distance; inside it, only gas at the tangent point is placed.
Streaming gas lands at a wrong distance (the Perseus arm at about twice its true one).
"""
import numpy as np
from galaxy_model import R0, V0_ADOPTED, BEAM_FWHM

V0 = V0_ADOPTED


def plot_frame(X, Y):
    """Model frame (Galactic centre at the origin, Sun at +X, l = 90 towards +Y) to the plots: seen from the north
    Galactic pole, with the Sun at the bottom."""
    return -np.asarray(Y), -np.asarray(X)


def locate(l, v):
    """X, Y, R and distance (kpc) of gas outside the Sun's orbit at longitude l (degrees) and velocity v (km/s)."""
    s = np.linspace(0.05, 30, 3000); lr = np.radians(l)
    X, Y = R0 - s * np.cos(lr), s * np.sin(lr)
    R = np.hypot(X, Y)
    d = np.where(R > R0, np.abs(V0 * (R0 / R - 1) * np.sin(lr) - v), 1e9)
    i = int(np.argmin(d))
    return X[i], Y[i], R[i], s[i]


def place(p):
    """Every channel with hydrogen (3 sigma) of the map p (pix.npz) that can be given a position."""
    v, T, l, b, noise = p["v"], p["T"], p["l"], p["b"], p["noise"]
    lr = np.radians(l)[:, None]; br = np.radians(b)[:, None]; VV = v[None, :]
    sl = np.sin(lr) * np.cos(br)
    with np.errstate(divide="ignore", invalid="ignore"):
        Rg = R0 / (1 + VV / (V0 * sl))                                  # flat curve: v = V0 (R0/R - 1) sin l cos b
        dp = R0 * np.cos(lr) + np.sqrt(Rg ** 2 - (R0 * np.sin(lr)) ** 2)    # far root, R > R0
        eps = 0.05                                                      # |dv/ds| turns brightness into density
        R2 = np.sqrt(R0 ** 2 + (dp + eps) ** 2 - 2 * R0 * (dp + eps) * np.cos(lr))
        dvds = np.abs(V0 * (R0 / R2 - 1) * sl - VV) / eps
    outer = (Rg > R0 + 0.3) & (Rg < 24) & np.isfinite(dp) & (dp > 0.3) & (np.abs(np.sin(lr)) > 0.25) & (np.abs(VV) >= 10)
    vt = V0 * (1 - np.sin(lr)) * np.cos(br)
    tan = (np.degrees(lr) < 88) & (np.abs(VV - vt) < 8) & (VV > 10)
    d = np.where(tan, R0 * np.cos(lr), dp)
    w = np.where(tan, T * 8.0, T * np.clip(np.nan_to_num(dvds, nan=1), 3, 60))
    ii, jj = np.where((outer | tan) & (T > 3 * noise[:, None]) & (np.abs(b)[:, None] < 40))
    dd = d[ii, jj]
    X = R0 - dd * np.cos(np.radians(l[ii])); Y = dd * np.sin(np.radians(l[ii])); Z = dd * np.tan(np.radians(b[ii]))
    k = (np.abs(b[ii]) < BEAM_FWHM) & (np.abs(Z) < 1.2) & ~(tan[ii, jj] & (np.abs(b[ii]) > 5))
    ii, jj = ii[k], jj[k]
    return dict(X=X[k], Y=Y[k], Z=Z[k], W=w[ii, jj], l=l[ii], b=b[ii], v=v[jj], tangent=tan[ii, jj])


def plane_coverage(p, step=2.0, bmax=2.5):
    """Longitudes at which a track crosses the plane, as (first, last) pairs."""
    segs, cur = [], None
    for ll in np.arange(0, 360, step):
        m = np.abs(((p["l"] - ll + 180) % 360) - 180) < step
        if m.any() and np.abs(p["b"][m]).min() < bmax:
            cur = [ll, ll] if cur is None else [cur[0], ll]
        elif cur is not None:
            segs.append(cur); cur = None
    return segs + ([cur] if cur else [])


def track_decs(p):
    """Declination of each drift track (one pointing of the telescope), in order."""
    return sorted(float(np.median(p["dec"][(p["az"] == a) & (p["el"] == e)])) for a, e in set(zip(p["az"].tolist(), p["el"].tolist())))
