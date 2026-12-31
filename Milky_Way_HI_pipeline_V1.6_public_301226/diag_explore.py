import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d=np.load("cache/raw.npz"); f=d["freqs"]; ant=d["ant"]; ref=d["ref"]; b=d["b"]; l=d["l"]; fn=d["fname"]
v_topo=(1420.405751768-f)/1420.405751768*299792.458
P=(ant/ref)**2-1
sel=fn==np.unique(fn)[-3]  # 241102 el 42.9
fig,ax=plt.subplots(2,2,figsize=(14,10))
ax[0,0].plot(f,ant[sel].mean(0),label="ant"); ax[0,0].plot(f,ref[sel].mean(0),label="ref"); ax[0,0].legend()
for lo,hi,c in [(0,3,'r'),(30,90,'k')]:
    m=sel&(abs(b)>=lo)&(abs(b)<hi)
    ax[0,1].plot(v_topo,P[m].mean(0),c,label=f"|b| {lo}-{hi} n={m.sum()}")
ax[0,1].legend(); ax[0,1].set_xlabel("v topo")
im=ax[1,0].imshow(P[sel],aspect="auto",vmin=-0.05,vmax=0.3,extent=[v_topo[0],v_topo[-1],sel.sum(),0]); plt.colorbar(im,ax=ax[1,0])
# continuum: total power vs time
ax[1,1].plot((ant[sel]**2).mean(1)/ (ref[sel]**2).mean(1)); ax2=ax[1,1].twinx(); ax2.plot(b[sel],'r',alpha=.4)
import os; os.makedirs("diag",exist_ok=True); plt.savefig("diag/explore.png",dpi=80)
print("edge bins ratio", P[sel][:, :10].mean(), P[sel][:, -10:].mean())
