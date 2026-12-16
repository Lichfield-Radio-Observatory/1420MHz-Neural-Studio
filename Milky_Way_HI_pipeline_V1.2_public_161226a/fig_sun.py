# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.2_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Combined Sun figure: solar transits in the raw LRO-H1 data, beam fit, off-axis response, sky geometry."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from astropy.time import Time
from astropy.coordinates import get_body, EarthLocation
import astropy.units as u

d = np.load("cache/raw.npz"); fn = d["fname"]; names = np.unique(fn)
loc = EarthLocation(lat=52.7 * u.deg, lon=-1.8 * u.deg, height=81 * u.m)

rows = []
for nm in names:
    s = fn == nm
    t = Time(d["jd"][s], format="jd"); sun = get_body("sun", t, loc)
    dra = ((d["ra"][s] - sun.ra.deg + 180) % 360 - 180) * np.cos(np.radians(d["dec"][s]))
    ddec = d["dec"][s] - sun.dec.deg
    pa = (d["ant"][s][:, 20:-20] ** 2).mean(1)
    near = abs(dra) < 60
    if near.sum() < 50:
        continue
    off = near & (abs(dra) > 25)
    if off.sum() > 20:
        rel = pa / np.polyval(np.polyfit(dra[off], pa[off], 2), dra) - 1
    else:
        rel = pa / np.median(pa) - 1
    rows.append((nm, dra[near], rel[near], np.median(ddec[near])))

fig = plt.figure(figsize=(15, 10))
ax1 = fig.add_subplot(2, 2, 1); ax2 = fig.add_subplot(2, 2, 2); ax3 = fig.add_subplot(2, 1, 2)

def g(x, a, x0, s): return a * np.exp(-0.5 * ((x - x0) / s) ** 2)

xs, ys = [], []
for nm, x, y, md in rows:
    if abs(md) < 3:
        lab = nm.split("SAWB_")[1].replace(".txt", "")
        ax1.plot(x, y * 100, '.', ms=2, label=f"{lab}  dDec={md:+.1f} deg")
        xs.append(x); ys.append(y * 100)
xs = np.concatenate(xs); ys = np.concatenate(ys)
p, cov = curve_fit(g, xs, ys, p0=[15, 0, 6])
sig = abs(p[2]); fwhm = 2.3548 * sig
xx = np.linspace(-40, 40, 400)
ax1.plot(xx, g(xx, *p), 'k-', lw=2, label=f"Gaussian beam: FWHM {fwhm:.1f} deg, offset {p[1]:+.1f} deg")
ax1.set_xlabel("RA offset from Sun x cos(Dec) [deg]   (pointing: el 60, corrected az 173)")
ax1.set_ylabel("Raw antenna power rise [%]")
ax1.set_title("Solar transits through the beam (5-6 July 2024)")
ax1.legend(fontsize=8); ax1.set_xlim(-45, 45)

# off-axis response: fixed-shape beam amplitude per day
amps = []
for nm, x, y, md in rows:
    m = abs(x) < 40
    if m.sum() < 30 or abs(md) > 35:
        continue
    A = np.vstack([np.exp(-0.5 * ((x[m] - p[1]) / sig) ** 2), np.ones(m.sum()), x[m]]).T
    c, *_ = np.linalg.lstsq(A, y[m] * 100, rcond=None)
    r = y[m] * 100 - A @ c
    err = np.std(np.convolve(r, np.ones(25) / 25, 'valid'))  # red-noise aware
    amps.append((md, c[0], err))
amps = np.array(amps)
ax2.errorbar(amps[:, 0], amps[:, 1], amps[:, 2], fmt='o', capsize=3, label="fitted Sun amplitude, each day")
dx = np.linspace(-5, 35, 300)
ax2.plot(dx, p[0] * np.exp(-0.5 * (dx / sig) ** 2), 'k--', label=f"prediction of same Gaussian beam")
ax2.axhline(0, color='0.5', lw=.5); ax2.set_xlim(-5, 35)
ax2.set_xlabel("Beam Dec - Sun Dec [deg]"); ax2.set_ylabel("Sun-shaped power rise [%]")
ax2.set_title("Off-axis Sun response (az-163 days)"); ax2.legend(fontsize=8)

# sky geometry
for nm in names:
    s = fn == nm
    ax3.plot(d["ra"][s], d["dec"][s], ',', color='0.6')
tt = Time("2024-01-01") + np.arange(0, 366, 2) * u.day; sp = get_body("sun", tt, loc)
sc = ax3.scatter(sp.ra.deg, sp.dec.deg, c=(tt.jd - tt.jd[0]), cmap="plasma", s=8, label="Sun path 2024")
for nm in names:
    s = fn == nm; t = Time(d["jd"][s][::40], format="jd"); spp = get_body("sun", t, loc)
    ax3.plot(spp.ra.deg, spp.dec.deg, 'r.', ms=4)
th = np.linspace(0, 2 * np.pi, 100)
s5 = get_body("sun", Time("2024-07-05T12:00"), loc)
ax3.plot(s5.ra.deg + fwhm / 2 * np.cos(th) / np.cos(s5.dec.rad), s5.dec.deg + fwhm / 2 * np.sin(th), 'r-', lw=1,
         label="beam FWHM around Sun, 5 July")
ax3.set_xlabel("RA [deg]"); ax3.set_ylabel("Dec [deg]"); ax3.set_xlim(360, 0)
ax3.set_title("Beam drift tracks (grey) and the Sun during each observing day (red)"); ax3.legend(fontsize=8)
plt.colorbar(sc, ax=ax3, label="day of 2024")
plt.tight_layout(); plt.savefig("figures/sun_combined.png", dpi=110)
print("fit amp %.1f%% offset %.2f deg FWHM %.2f deg" % (p[0], p[1], fwhm))
print(np.round(amps, 2))
