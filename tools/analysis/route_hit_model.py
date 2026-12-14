import numpy as np, struct
import os
K=os.path.join(os.environ.get("KLD_WORK", os.path.expanduser("~/src/kld-work")), "")
dt=np.dtype([("l","u1"),("pos","<u4"),("id","<u2",(10,)),("w","<f4",(10,))],align=False)
assert dt.itemsize==65
def load(d):
    a=np.fromfile(K+d+"/route.bin",dtype=dt); return a["l"].astype(np.int32),a["id"].astype(np.int32)
def counts(d):
    l,ids=load(d); c=np.zeros((48,512),np.int64)
    np.add.at(c,(np.repeat(l,10),ids.ravel()),1); return c
C={d:counts(d) for d in ("dump_train","dump_small","dump_live")}
for d,c in C.items(): print(d,"tokens",c.sum()//480)
# shipped profile
b=open("/var/lib/strata/Strata-data/models/swift-iq3_s/iq3s-profile.bin","rb").read()
slots,nr=struct.unpack_from("<II",b,16); ranked=np.frombuffer(b[24:24+nr*4],"<u2").reshape(-1,2)
print("profile slots",slots,"ranked",nr)
N=4191  # resident experts at 8192 MiB
def hit(c,mask): return c[mask].sum()/c.sum()
prof=np.zeros((48,512),bool); prof[ranked[:N,0],ranked[:N,1]]=True
def topn(c,n):
    m=np.zeros(c.size,bool); m[np.argsort(-c.ravel(),kind="stable")[:n]]=True; return m.reshape(c.shape)
tr=topn(C["dump_train"],N)
print("\nhit rate of an 8 GiB tier (4191 of 24576 experts = %.1f%%), global placement"%(100*N/24576))
print("%-12s %8s %8s %8s"%("dataset","profile","train-top","self-top"))
for d,c in C.items(): print("%-12s %7.1f%% %7.1f%% %7.1f%%"%(d,100*hit(c,prof),100*hit(c,tr),100*hit(c,topn(c,N))))
# usage CDF (train): share of selections in top x% experts
f=np.sort(C["dump_train"].ravel())[::-1]; cs=np.cumsum(f)/f.sum()
print("\ntrain usage CDF: top 10/17/20/34/50% experts take",[round(100*cs[int(24576*p)-1],1) for p in (.1,.17,.2,.34,.5)])
# pruning: keep top-P% per layer by TRAIN counts
print("\npruning by train usage (per layer), evaluated per dataset:")
print("%-6s %-12s %12s %14s %14s"%("keep","dataset","mass lost","tier hit (cond.)","tier hit (none)"))
for keep in (0.8,0.65,0.5):
    k=int(512*keep); km=np.zeros((48,512),bool)
    for L in range(48): km[L,np.argsort(-C["dump_train"][L],kind="stable")[:k]]=True
    kept=int(km.sum()); tier=np.zeros((48,512),bool)
    ct=C["dump_train"]*km; idx=np.argsort(-ct.ravel(),kind="stable")[:min(N,kept)]; tier.ravel()[idx]=True
    for d,c in C.items():
        lost=1-c[km].sum()/c.sum(); print("%-6s %-12s %11.1f%% %13.1f%% %14.1f%%"%("%d%%"%(keep*100),d,100*lost,100*c[tier].sum()/c[km].sum(),100*c[tier].sum()/c.sum()))
