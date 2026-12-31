# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.6_301226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 1: parse ezCol files -> paired Ant/Ref spectra with sky coordinates and VLSR.

ezCol writes RMS *voltage* spectra (sqrt of mean power); reference samples
(frequency-switched to 1423.405 MHz) end with ' R'.  Power ratio = (Ant/Ref)^2.
The frequency of each channel comes from the header of the files (channels.py, new in V1.5).
"""
import glob, os, re, sys
import numpy as np
from astropy.time import Time
from astropy.coordinates import (EarthLocation, AltAz, SkyCoord, LSR, ICRS,
                                 Galactic)
import astropy.units as u
from channels import channels, centres_in

DATA = os.environ.get("LRO_DATA", r"D:/LRO-H1-test-data/data")   # folder of ezCol .txt files
OUT = os.path.join(os.path.dirname(__file__), "cache")
os.makedirs(OUT, exist_ok=True)

F0 = 1420.405751768  # MHz
C = 299792.458
# Pointing correction found from the solar transit (FWHM 14.4 deg beam, 5.7 deg RA lag) and from
# requiring HI plane crossings at b=0 on all 12 southern tracks: true azimuth = 163 + 10 = 173 deg.
AZ_CORR = {163.0: 10.0}


def parse(fn):
    hdr = {}
    times, spec, ref = [], [], []
    with open(fn) as fh:
        for line in fh:
            if line.startswith("20"):
                parts = line.split()
                isref = parts[-1] == "R"
                vals = parts[1:-1] if isref else parts[1:]
                if len(vals) != 256:
                    continue
                times.append(parts[0]); spec.append(np.array(vals, float)); ref.append(isref)
            elif line.startswith("lat"):
                p = line.split(); hdr["lat"] = float(p[1]); hdr["lon"] = float(p[3]); hdr["amsl"] = float(p[5])
            elif line.startswith("freqMin"):
                p = line.split(); hdr["fmin"] = float(p[1]); hdr["fmax"] = float(p[3]); hdr["nbin"] = int(p[5])
            elif line.startswith("az"):
                p = line.split(); hdr["az"] = float(p[1]); hdr["el"] = float(p[3])
            elif line.startswith("from "):
                p = line.split(); q = dict(zip(p, p[1:]))
                if "-ezColCenterFreqAnt" in q:
                    hdr["tuned"] = float(q["-ezColCenterFreqAnt"]); hdr["band"] = float(q.get("-ezColBandWidth", 2.4))
            hdr["centres"] = hdr.get("centres", False) or centres_in(line)
    return hdr, np.array(times), np.array(spec), np.array(ref)


def main():
    files = sorted(glob.glob(os.path.join(DATA, "*.txt")))
    files = [f for f in files if "_Array_" not in f]  # exact duplicate of the 240110 file
    allrows, freqs = [], None
    for fn in files:
        hdr, t, s, r = parse(fn)
        if len(t) == 0:
            print(f"{os.path.basename(fn)}: left out, no spectra with 256 channels"); continue
        f = channels(hdr.get("fmin", 1419.2), hdr.get("fmax", 1421.61), 256, hdr["centres"], hdr.get("tuned"), hdr.get("band"))
        if freqs is None:
            freqs = f
        elif abs(f - freqs).max() > 0.001:      # MHz
            print(f"{os.path.basename(fn)}: left out, recorded at other frequencies than the first file"); continue
        tt = Time(list(t), format="isot", scale="utc")
        jd = tt.jd
        ant = ~r
        # pair each Ant sample with the time-interpolated Ref spectrum (per bin)
        jr, sr = jd[r], s[r]
        ja, sa = jd[ant], s[ant]
        if len(jr) < 2:
            continue
        refi = np.empty_like(sa)
        for k in range(sa.shape[1]):
            refi[:, k] = np.interp(ja, jr, sr[:, k])
        # reject Ant samples more than 90 s from nearest ref
        idx = np.searchsorted(jr, ja).clip(1, len(jr) - 1)
        dt = np.minimum(abs(ja - jr[idx - 1]), abs(ja - jr[idx])) * 86400
        good = dt < 90
        loc = EarthLocation(lat=hdr["lat"] * u.deg, lon=hdr["lon"] * u.deg, height=hdr["amsl"] * u.m)
        tA = Time(ja[good], format="jd", scale="utc")
        az_true = hdr["az"] + AZ_CORR.get(hdr["az"], 0.0)
        aa = AltAz(alt=np.full(good.sum(), hdr["el"]) * u.deg, az=np.full(good.sum(), az_true) * u.deg,
                   obstime=tA, location=loc)
        icrs = SkyCoord(aa).transform_to(ICRS())
        icrs = SkyCoord(ra=icrs.ra, dec=icrs.dec, frame="icrs")
        gal = icrs.galactic
        # radial velocity correction: observer velocity toward source relative to LSR (kinematic)
        vcorr = icrs.radial_velocity_correction(kind="barycentric", obstime=tA, location=loc).to(u.km / u.s).value
        # barycentric -> LSR (standard solar motion 20 km/s toward RA18h Dec30 (B1900) == kinematic LSR)
        sun = SkyCoord(ra=270.0 * u.deg, dec=30.0 * u.deg, frame="fk4", equinox="B1900").icrs
        vlsr_sun = 20.0 * (np.sin(np.radians(icrs.dec.deg)) * np.sin(sun.dec.rad) +
                          np.cos(np.radians(icrs.dec.deg)) * np.cos(sun.dec.rad) *
                          np.cos(np.radians(icrs.ra.deg) - sun.ra.rad))
        vlsr_corr = vcorr + vlsr_sun
        lst = tA.sidereal_time("apparent", longitude=loc.lon).hour
        name = os.path.basename(fn)
        print(f"{name}: ant={good.sum()} el={hdr['el']} az={hdr['az']} dec={icrs.dec.deg.mean():.2f} "
              f"l=[{gal.l.deg.min():.1f},{gal.l.deg.max():.1f}] b=[{gal.b.deg.min():.1f},{gal.b.deg.max():.1f}]")
        allrows.append(dict(fname=np.full(good.sum(), name), jd=ja[good], ant=sa[good], ref=refi[good],
                            ra=icrs.ra.deg, dec=icrs.dec.deg, l=gal.l.deg, b=gal.b.deg,
                            vlsrcorr=vlsr_corr, lst=lst, el=np.full(good.sum(), hdr["el"]),
                            az=np.full(good.sum(), hdr["az"])))
    keys = allrows[0].keys()
    cat = {k: np.concatenate([r[k] for r in allrows]) for k in keys}
    print("channel 128 at %.4f MHz, channels %.4f kHz apart" % (freqs[128], (freqs[1] - freqs[0]) * 1000))
    np.savez_compressed(os.path.join(OUT, "raw.npz"), freqs=freqs, speeds="V1.5: channels where ezCol tuned them", **cat)
    print("total ant samples", len(cat["jd"]))


if __name__ == "__main__":
    main()
