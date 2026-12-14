import numpy as np
import os
K=os.path.join(os.environ.get("KLD_WORK", os.path.expanduser("~/src/kld-work")), "")
dt=np.dtype([("l","u1"),("pos","<u4"),("id","<u2",(10,)),("w","<f4",(10,))])
def recs(d):
    a=np.fromfile(K+d+"/route.bin",dtype=dt); return a["l"].astype(np.int32),a["pos"].astype(np.int64),a["id"].astype(np.int32)
def cnt(l,ids,sel):
    c=np.zeros((48,512),np.int64); L=np.repeat(l[sel],10); np.add.at(c,(L,ids[sel].ravel()),1); return c
def keepmask(c,keep):
    k=int(512*keep); m=np.zeros_like(c,bool)
    for L in range(48): m[L,np.argsort(-c[L],kind="stable")[:k]]=True
    return m
def tier(c,m,n=4191):
    t=np.zeros(c.size,bool); t[np.argsort(-(c*m).ravel(),kind="stable")[:n]]=True; return t.reshape(c.shape)
def report(name,cal,ev):
    print(name)
    for keep in (0.8,0.65,0.5):
        m=keepmask(cal,keep); t=tier(cal,m)
        print("  keep %2d%%: mass lost %5.1f%%, 8GiB-tier hit among kept %5.1f%%"%(keep*100,100*(1-ev[m].sum()/ev.sum()),100*ev[t].sum()/ev[m].sum()))
    t=tier(cal,np.ones_like(cal,bool)); print("  no pruning: tier hit %5.1f%%"%(100*ev[t].sum()/ev.sum()))
# train: documents from pos resets at layer 0
l,pos,ids=recs("dump_train"); l0=np.where(l==0)[0]; p0=pos[l0]
doc0=np.cumsum(np.r_[0,(np.diff(p0)<0).astype(int)]) ; print("train docs:",doc0.max()+1)
docid=np.zeros(len(l),int); 
# map each record to doc via its layer-0 token order: records come token-major (48 per token)
tok=np.repeat(np.arange(len(l)//48),48)[:len(l)] if len(l)%48==0 else None
d_of_tok=doc0; docid=d_of_tok[tok]
A=cnt(l,ids,docid%2==0); B=cnt(l,ids,docid%2==1)
report("train: calibrate on even docs, evaluate on odd docs",A,B)
# first-half / second-half docs (topic drift)
h=docid<docid.max()//2
report("train: calibrate on first half of docs, evaluate on second half",cnt(l,ids,h),cnt(l,ids,~h))
# live: contiguous halves
l2,pos2,ids2=recs("dump_live"); tok2=np.repeat(np.arange(len(l2)//48),48); half=tok2<tok2.max()//2
report("live agent prompt: first half -> second half",cnt(l2,ids2,half),cnt(l2,ids2,~half))
# cross-domain: calibrate on train, evaluate on live and vice versa
report("calibrate on train corpus, evaluate on live agent prompt",cnt(l,ids,np.ones(len(l),bool)),cnt(l2,ids2,np.ones(len(l2),bool)))
report("calibrate on live agent prompt, evaluate on train corpus",cnt(l2,ids2,np.ones(len(l2),bool)),cnt(l,ids,np.ones(len(l),bool)))
