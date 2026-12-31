import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from astropy.time import Time
from astropy.coordinates import get_body, SkyCoord
import astropy.units as u
d=np.load("cache/raw.npz"); fn=d["fname"]
# the Sun as seen from the centre of the Earth: at most 0.0025 degree from where any telescope sees it
fig,axs=plt.subplots(3,2,figsize=(14,11)); axs=axs.ravel(); k=0
for key in ["240705","240706","240605","240626","240929","240917"]:
    s=np.array([key in x for x in fn])
    t=Time(d["jd"][s],format="jd"); sun=get_body("sun",t)
    p=SkyCoord(ra=d["ra"][s]*u.deg,dec=d["dec"][s]*u.deg)
    sep=p.separation(SkyCoord(ra=sun.ra,dec=sun.dec)).deg
    pa=(d["ant"][s][:,20:-20]**2).mean(1); pr=(d["ref"][s][:,20:-20]**2).mean(1)
    dra=((d["ra"][s]-sun.ra.deg+180)%360-180)*np.cos(np.radians(d["dec"][s]))
    ax=axs[k]; k+=1
    m=abs(dra)<60
    ax.plot(dra[m],pa[m]/np.median(pa),'.',ms=2,label='ant'); ax.plot(dra[m],pr[m]/np.median(pr),'.',ms=2,label='ref')
    ax.set_title(f"{key} min sep {sep.min():.1f} deg, dDec {np.median(d['dec'][s]-sun.dec.deg):.1f}"); ax.legend()
    print(key, sep.min(), (pa/np.median(pa)).max())
import os; os.makedirs("diag",exist_ok=True); plt.savefig("diag/sun.png",dpi=70)
