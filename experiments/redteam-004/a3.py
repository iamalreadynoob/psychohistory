from common import *
pin(3)
def bt(w,a,b,mode,B=1000,seed=2,bl=5):
    r=np.random.default_rng(seed); cid=w.groupby(["event","h","n"]).ngroup().to_numpy(); C=cid.max()+1
    ty=np.sort(w.time.unique()); ti=np.searchsorted(ty,w.time.to_numpy()); ui=pd.factorize(w.unit)[0]; T=len(ty);U=ui.max()+1
    A={m:((w[m]-w.y)**2).to_numpy() for m in(a,b,"climatology")}; o=[]
    for _ in range(B):
        if mode in("block","two-way block"):
            s=r.integers(0,T,int(np.ceil(T/bl))); ix=np.concatenate([(x+np.arange(bl))%T for x in s])[:T]; wt=np.bincount(ix,minlength=T)
        else: wt=r.multinomial(T,np.ones(T)/T)
        q=wt[ti].astype(float)
        if mode.startswith("two-way"): q=q*r.multinomial(U,np.ones(U)/U)[ui]
        S={m:np.bincount(cid,q*A[m],C) for m in A}
        with np.errstate(all="ignore"): o.append(np.nanmean(100*(S[b]-S[a])/np.where(S["climatology"]>0,S["climatology"],np.nan)))
    o=np.array(o); return np.percentile(o,[2.5,5,97.5]).round(1),"P(diff<-2)=%.3f"%(o<-2).mean()
w=load("vault"); v=cells(w[w.time>=2018])
for lab,x in(("all",w),("origin>=2018",v)):
    for m in("iid years","block","two-way","two-way block"):
        print(lab,m,*bt(x,"seldon","specialist",m,B=400,bl=5 if lab=="all" else 3))
s=skills(v,["seldon","specialist"]); print("origin>=2018 by h",(s.seldon-s.specialist).groupby("h").agg(["mean","size"]).round(1).to_dict())
for lab,q in(("unseen events",v.event.isin(["violence","displacement","economy"])),("no economy",v.event!="economy")):
    z=cells(v[q]); s=skills(z,["seldon","specialist"]); print("origin>=2018",lab,(s.seldon-s.specialist).mean().round(2),*[boot(z,"seldon","specialist",b) for b in("unit","time")])
