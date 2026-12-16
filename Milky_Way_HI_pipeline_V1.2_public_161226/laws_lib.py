# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.2_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Shared law candidates and mass-model components (used by step6_laws.py and step9_plots.py)."""
import numpy as np
from galaxy_model import R0

G_kpc = 4.30091e-6          # kpc (km/s)^2 / Msun

rc_cands = [
    ("flat", lambda R, V0: V0 + 0 * R, [220], "V = V0"),
    ("solid body", lambda R, w: w * R, [25], "V = w R"),
    ("Keplerian", lambda R, GM: np.sqrt(GM / R), [4e5], "V = sqrt(GM/R)"),
    ("linear", lambda R, V0, d: V0 + d * (R - R0), [220, 0], "V = V0 + dV/dR (R-R0)"),
    ("power law", lambda R, V0, a: V0 * (R / R0) ** a, [220, 0], "V = V0 (R/R0)^a"),
    ("Brandt", lambda R, Vm, Rm, n: Vm * (R / Rm) / (1 / 3 + 2 / 3 * (R / Rm) ** n) ** (1.5 / n), [230, 6, 1], "Brandt"),
    ("arctan", lambda R, Vf, Rt: 2 / np.pi * Vf * np.arctan(R / Rt), [230, 1], "V = (2/pi) Vf arctan(R/Rt)"),
    ("Keplerian+flat", lambda R, V0, GM: np.sqrt(V0 ** 2 + GM / R), [200, 1e5], "V^2 = V0^2 + GM/R"),
    ("log-potential", lambda R, V0, Rc: V0 * R / np.sqrt(R ** 2 + Rc ** 2), [230, 1], "V = V0 R / sqrt(R^2+Rc^2)"),
]


def v_hern(R, M, a):
    return np.sqrt(G_kpc * M * R / (R + a) ** 2)

def v_expdisc(R, M, Rd):
    from scipy.special import i0, i1, k0, k1
    y = R / (2 * Rd)
    return np.sqrt(np.clip(2 * G_kpc * M / Rd * y ** 2 * (i0(y) * k0(y) - i1(y) * k1(y)), 0, None))

def v_nfw(R, rho_s, rs):   # rho_s in Msun/kpc^3
    M = 4 * np.pi * rho_s * rs ** 3 * (np.log(1 + R / rs) - (R / rs) / (1 + R / rs))
    return np.sqrt(G_kpc * M / R)

BULGE = (0.9e10, 0.5)          # literature-fixed bulge (inner kpc is not sampled by our tangent points)
RD = 2.6                       # stellar disc scale length (literature, Bland-Hawthorn & Gerhard 2016)

def model_bary(R, Md):
    return np.sqrt(v_hern(R, *BULGE) ** 2 + v_expdisc(R, Md, RD) ** 2)

def model_full(R, Md, lrho, rs):
    return np.sqrt(model_bary(R, Md) ** 2 + v_nfw(R, 10 ** lrho, rs) ** 2)


sd_cands = [
    ("exponential", lambda R, a, Rs: a - (R - R0) / Rs, [0, 4], "Sigma = Sigma0 exp(-(R-R0)/Rs)"),
    ("power law", lambda R, a, k: a - k * np.log(R / R0), [0, 1], "Sigma = Sigma0 (R/R0)^-k"),
    ("flat + exp (broken)", lambda R, a, Rb, Rs: a - np.clip(R - Rb, 0, None) / Rs, [0, 12, 3], "flat to Rb then exp"),
    ("constant", lambda R, a: a + 0 * R, [0], "Sigma = const"),
]

fl_cands = [
    ("constant", lambda R, h0: h0 + 0 * R, [0.15], "h = h0"),
    ("linear", lambda R, h0, d: h0 + d * (R - R0), [0.15, 0.02], "h = h0 + k (R-R0)"),
    ("exponential flare", lambda R, h0, Rf: h0 * np.exp((R - R0) / Rf), [0.15, 8], "h = h0 exp((R-R0)/Rf)"),
    ("power law", lambda R, h0, k: h0 * (R / R0) ** k, [0.15, 1.5], "h = h0 (R/R0)^k"),
]
