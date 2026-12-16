# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.2_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Fit the solar transit (raw Ant power) on the July El-60 drift scans -> beam FWHM and RA pointing offset."""
import numpy as np, json
from scipy.optimize import curve_fit
from astropy.time import Time
from astropy.coordinates import get_body, EarthLocation
import astropy.units as u
d=np.load("cache/raw.npz"); fn=d["fname"]
loc=EarthLocation(lat=52.7*u.deg,lon=-1.8*u.deg,height=81*u.m)
res=[]
def g(x,a,x0,s,c0,c1,c2): return a*np.exp(-0.5*((x-x0)/s)**2)+c0+c1*x+c2*x*x
for key in ["240705","240706"]:
    s=np.array([key in x for x in fn])
    t=Time(d["jd"][s],format="jd"); sun=get_body("sun",t,loc)
    dra=((d["ra"][s]-sun.ra.deg+180)%360-180)*np.cos(np.radians(d["dec"][s]))
    ddec=np.median(d["dec"][s]-sun.dec.deg)
    pa=(d["ant"][s][:,20:-20]**2).mean(1); pa/=np.median(pa)
    m=abs(dra)<35
    p,cov=curve_fit(g,dra[m],pa[m],p0=[0.15,5,6,1,0,0])
    fw=2.3548*abs(p[2]); off=p[1]
    # true 1-D cut through beam at ddec offset: FWHM along RA of 2-D gaussian (circular) equals true FWHM
    print(key, "amp",p[0],"RA offset",off,"FWHM",fw,"dDec",ddec)
    res.append(dict(day=key,amp=p[0],ra_off=off,fwhm=fw,ddec=ddec))
fw=np.mean([r["fwhm"] for r in res]); off=np.mean([r["ra_off"] for r in res])
# HA offset => dt
print("mean FWHM %.2f deg, RA offset %.2f deg (= %.1f min of time)"%(fw,off,off/np.cos(np.radians(23.5))*4))
json.dump(dict(fwhm=fw,ra_off_deg_on_sky=off,fits=res),open("cache/beam.json","w"),indent=1)
