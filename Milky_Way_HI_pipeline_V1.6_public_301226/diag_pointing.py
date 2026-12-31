import glob, os
import numpy as np
from astropy.coordinates import SkyCoord, AltAz, EarthLocation, ICRS
from astropy.time import Time
import astropy.units as u
from scipy.optimize import minimize_scalar
p=np.load("cache/pix.npz"); v=p["v"]; T=p["T"]
W=np.nansum(np.where(abs(v)<150,T,0),1)*2.0
# the latitude of the telescope, from the header of the first ezCol file (the folder is the one of step1_parse.py)
DATA=os.environ.get("LRO_DATA", r"D:/LRO-H1-test-data/data")
with open(sorted(glob.glob(os.path.join(DATA,"*.txt")))[0]) as fh:
    lat=np.radians(next(float(q.split()[1]) for q in fh if q.startswith("lat")))
def radec_from_azel(az,el,lst_deg):
    az,el=np.radians(az),np.radians(el)
    dec=np.arcsin(np.sin(el)*np.sin(lat)+np.cos(el)*np.cos(lat)*np.cos(az))
    ha=np.arctan2(-np.sin(az)*np.cos(el), np.sin(el)*np.cos(lat)-np.cos(el)*np.sin(lat)*np.cos(az))
    return (lst_deg-np.degrees(ha))%360, np.degrees(dec)
def ha_of(az,el):
    ra0,dec=radec_from_azel(az,el,0.0); return (-ra0)%360, dec
# per track: smooth W(ra); find peaks; galactic b at the peak for given model (daz, dt_deg)
tracks=sorted(set(zip(p["az"],p["el"])))
def crossings(daz,dra):
    out=[]
    for a,e in tracks:
        if a!=163: continue
        m=(p["az"]==a)&(p["el"]==e); ra=p["ra"][m]; w=W[m]
        ha0,dec0=ha_of(a,e); ha1,dec1=ha_of(a+daz,e)
        # computed ra = LST - ha0 ; true ra = LST - ha1  - dra
        ra_t=(ra+ha0-ha1-dra)%360
        g=SkyCoord(ra=ra_t*u.deg,dec=np.full(len(ra_t),dec1)*u.deg).galactic
        b=g.b.deg
        o=np.argsort(ra_t); rs=ra_t[o]; ws=w[o]; bs=b[o]
        # circular smoothing 7 deg
        k=np.exp(-0.5*(np.arange(-15,16)/3.0)**2); k/=k.sum()
        full=np.interp(np.arange(360),rs,ws,period=360); sm=np.convolve(np.r_[full[-15:],full,full[:15]],k,'valid')
        bfull=np.interp(np.arange(360),rs,bs,period=360)
        for lo,hi in [(40,160),(240,340)]:
            j=lo+np.argmax(sm[lo:hi]); out.append(bfull[j])
    return np.array(out)
for daz in [0,5,10,15]:
    c=crossings(daz,0); print("daz",daz,"b at peaks",np.round(c,1),"rms",np.sqrt(np.mean(c**2)).round(2))
for dra in [5.7]:
    c=crossings(0,dra); print("dra",dra,"b at peaks",np.round(c,1),"rms",np.sqrt(np.mean(c**2)).round(2))
# what daz reproduces the sun RA offset at el 60?
for daz in [5,8,10,12,15]:
    h0,d0=ha_of(163,60); h1,d1=ha_of(163+daz,60); print("daz",daz,"dHA",round(h1-h0,2),"ddec",round(d1-d0,2))
print("---- grid (excluding partial-coverage outliers |b|>8)")
best=[]
for daz in np.arange(4,17,1.0):
    for dra in [0,1,2,3,4,5,6]:
        c=crossings(daz,dra); c=c[abs(c)<8]; r=np.sqrt(np.mean(c**2)); best.append((r,daz,dra,len(c)))
best.sort(); print(best[:8])
# sun constraint: at el 60, total dHA+dra must equal 5.7 deg
for r,daz,dra,n in best[:8]:
    h0,d0=ha_of(163,60); h1,d1=ha_of(163+daz,60); print(daz,dra,"sun-predicted RA shift",round(h1-h0+dra,2),"(measured 5.7)")
