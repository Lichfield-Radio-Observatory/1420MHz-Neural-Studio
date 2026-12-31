# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.6_301226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Bonus: search for high-velocity clouds (V_LSR < -90 km/s) in the stacked pixels."""
import os, json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE=os.path.dirname(os.path.abspath(__file__))
p=np.load(os.path.join(HERE,"cache","pix.npz")); v=p["v"]; T=np.nan_to_num(p["T"]); l=p["l"]; b=p["b"]; noise=p["noise"]
Tsys=json.load(open(os.path.join(HERE,"cache","classic.json")))["Tsys_K_implied"]
win=(v>-190)&(v<-90); dv=2.0
W=T[:,win].sum(1)*dv; eW=noise*np.sqrt(win.sum())*dv
snr=W/eW
# also the flat-rotation maximum negative velocity expected from the disc (out to R=25 kpc) to exclude disc gas
R0,V0=8.2,220.0
def vmin_disc(li,bi):
    s=np.linspace(0,40,800); lr,br=np.radians(li),np.radians(bi)
    z=s*np.sin(br); s=s[np.abs(z)<3]; dp=s*np.cos(br)
    R=np.sqrt(R0**2+dp**2-2*R0*dp*np.cos(lr)); vv=(V0*R0/np.maximum(R,.5)-V0)*np.sin(lr)*np.cos(br)
    return vv.min()
vd=np.array([vmin_disc(a,c) for a,c in zip(l,b)])
hvc=(snr>5)&(vd>-70)&(np.abs(b)>8)
# velocity centroid of the HVC emission
vc=np.array([np.sum(T[i,win]*v[win])/max(np.sum(T[i,win]),1e-9) for i in range(len(l))])
print("pixels with >5 sigma emission below -90 km/s where disc can't reach:",hvc.sum())
fig,ax=plt.subplots(1,2,figsize=(16,6))
sc=ax[0].scatter(l,b,c=np.clip(W*Tsys,0,None),s=10,cmap="magma",vmin=0,vmax=np.percentile(W[hvc]*Tsys,95) if hvc.sum() else 1)
ax[0].scatter(l[hvc],b[hvc],facecolors="none",edgecolors="c",s=30,lw=.6,label="HVC detection (>5σ, beyond disc kinematics)")
ax[0].set_xlim(360,0); ax[0].set_xlabel("l [deg]"); ax[0].set_ylabel("b [deg]"); ax[0].legend(fontsize=8,loc="lower left")
for nm,(lx,by) in {"Complex C":(100,40),"Complex A":(150,35),"Complex H":(130,0)}.items(): ax[0].text(lx,by,nm,color="w",fontsize=9,ha="center")
plt.colorbar(sc,ax=ax[0],label="∫T dv, −190…−90 km/s [K km/s]")
ax[0].set_title("High-velocity HI (V_LSR < −90 km/s) across the LRO-H1 tracks")
if hvc.sum():
    i=np.where(hvc)[0][np.argsort(-snr[hvc])[:3]]
    for k in i: ax[1].plot(v,T[k]*Tsys,label=f"l={l[k]:.0f} b={b[k]:+.0f}  ({snr[k]:.0f}σ)")
ax[1].axvspan(-190,-90,color="c",alpha=.1); ax[1].set_xlim(-200,100); ax[1].set_ylim(-1,8)
ax[1].set_xlabel("V_LSR [km/s]"); ax[1].set_ylabel("T_B [K]"); ax[1].legend(fontsize=8); ax[1].set_title("Strongest HVC spectra (zoomed)")
os.makedirs(os.path.join(HERE,"figures"),exist_ok=True)
plt.tight_layout(); plt.savefig(os.path.join(HERE,"figures","hvc.png"),dpi=95)
out=dict(n_hvc_pixels=int(hvc.sum()), n_searched=int(((np.abs(b)>8)&(vd>-70)).sum()),
         l_range=[float(l[hvc].min()),float(l[hvc].max())] if hvc.sum() else None,
         b_range=[float(b[hvc].min()),float(b[hvc].max())] if hvc.sum() else None,
         v_centroid_median=float(np.median(vc[hvc])) if hvc.sum() else None,
         peak_W_K_kms=float((W[hvc]*Tsys).max()) if hvc.sum() else None)
json.dump(out,open(os.path.join(HERE,"cache","hvc.json"),"w"),indent=1); print(out)
