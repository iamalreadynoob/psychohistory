"""D: b under the null of independent countries given the forecasts, same procedure"""
from common import *
from concurrent.futures import ProcessPoolExecutor
from psychohistory import events as E
def prep(ph,h):
    w=load(ph); rows,_=E.read(); w=w.merge(rows[["unit","time","log_pop"]],on=["unit","time"])
    d=w[(w.h==h)&w.event.isin(["coup","onset","economy","breakdown","displacement"])]
    return d[d.n==d.groupby("event").n.transform("min")].dropna(subset=["log_pop"])
def rec(d,ycol,r,pop="own",k1=False,recal=False,equalpop=False):
    out=[]
    for (e,T),g in d.groupby(["event","time"]):
        p=g.seldon.to_numpy(); P=np.exp(g.log_pop.to_numpy()); 
        if equalpop: P=np.ones(len(P))
        er=(g[ycol]-g.seldon).to_numpy(); pq=(p*(1-p)).mean()
        for _ in range(150):
            k=max(int(np.exp(r.uniform(0,np.log(len(g))))),1); i=r.choice(len(g),k,replace=False); s=P[i].sum()
            out.append((k,np.log(s) if not equalpop else np.log(k),(P[i]@er[i]/s)**2/pq))
    return np.array(out)
def slope(q):
    b=pd.qcut(pd.Series(q[:,1]),8,labels=False,duplicates="drop"); m=pd.DataFrame(q[:,1:]).groupby(b.to_numpy()).mean(); return -np.polyfit(m[0],.5*np.log(m[1]),1)[0]
def job(a):
    i,ph,h=a; pin(i%5); d=prep(ph,h).copy(); r=np.random.default_rng(100+i); o={}
    q=rec(d,"y",r); o["observed groups"]=slope(q); o["observed equal-weight people=1"]=slope(rec(d,"y",r,equalpop=True))
    # systematic-bias removed: rescale forecasts per event-year is look-ahead diagnostic only
    N=[];N1=[]
    for s in range(12):
        d["ys"]=(r.random(len(d))<d.seldon).astype(float); N.append(slope(rec(d,"ys",r))); N1.append(slope(rec(d,"ys",r,equalpop=True)))
    # null when forecasts biased as observed (scale hazard per event so expected=actual), countries still independent
    f=d.groupby("event").y.transform("sum")/d.groupby("event").seldon.transform("sum"); pb=np.clip(d.seldon*f,0,1); NB=[]
    for s in range(12): d["ys"]=(r.random(len(d))<pb).astype(float); NB.append(slope(rec(d,"ys",r)))
    # effective number: sum(P)^2/sum(P^2) for all countries
    T=d.time.max(); P=np.exp(d[(d.time==T)&(d.event=="coup")].log_pop); eff=P.sum()**2/(P**2).sum()
    return ph,h,o,N,N1,NB,eff,len(P)
if __name__=="__main__":
    with ProcessPoolExecutor(4) as x:
        for ph,h,o,N,N1,NB,eff,n in x.map(job,[(0,"dev",1),(1,"dev",5),(2,"vault",1),(3,"vault",5)]):
            F=lambda z:f"{np.mean(z):.3f} [{min(z):.3f},{max(z):.3f}]"
            print(ph,"h",h,{k:round(float(v),3) for k,v in o.items()},"| NULL indep, true pop",F(N),"| NULL indep, equal pop (k)",F(N1),"| NULL indep + observed event bias",F(NB),"| eff countries %.1f of %d"%(eff,n))
