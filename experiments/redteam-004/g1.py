"""dev: tuned country rates; within-country placebo; equal-weight b under bias null"""
from common import *
from psychohistory import events as E
from psychohistory.models import UnitRate
pin(0)
rows,mags=E.read(); r=np.random.default_rng(0); t=rows.time.to_numpy()
for ph in("dev","vault"):
    w=load(ph); M=["seldon","specialist","trees","unit_rate"]
    for h in(None,1):
        v0=w if h is None else w[w.h==h]; z=[skills(v0.assign(y=v0.groupby(["event","h","n","unit"]).y.transform(lambda x:r.permutation(x.to_numpy()))),M).mean() for _ in range(3)]
        print(ph,"h",h,"real",skills(v0,M).mean().round(1).to_dict(),"within-country shuffle",pd.DataFrame(z).mean().round(1).to_dict())
w=load("dev"); O=[2001,2005,2009,2013,2016]; w=w[w.time.isin(O)]; out=[]
for T in O:
    tr=(t<=T-1)&(t>=1960); now=rows[t==T]
    for (e,h,n) in w[["event","h","n"]].drop_duplicates().itertuples(index=False):
        if T+h>2018: continue
        y=E.hit(np.where(t+h<=T,mags[e,h],np.nan)[tr],None if n==0 else n); ok=~np.isnan(y); X=rows[tr][ok]
        if y[ok].sum()<10: continue
        o=pd.DataFrame({"event":e,"h":h,"n":n,"unit":now.unit.to_numpy(),"time":T})
        for hl,k in((15,10),(5,3),(5,1),(3,1),(3,.5)): o[f"rate_hl{hl}_k{k}"]=UnitRate(hl,k).fit(X,y[ok],X[["unit","time"]]).predict(now,now[["unit","time"]])
        out.append(o)
w=cells(w.merge(pd.concat(out),on=K)); M=["seldon","specialist","unit_rate"]+[c for c in w if c.startswith("rate_")]
s=skills(w,M); print(s.mean().round(1)); print(s.groupby("event").mean().round(1).T)
b=min(M[2:],key=lambda m:-s[m].mean()); print("seldon - best rate",b,(s.seldon-s[b]).mean().round(1),boot(w,"seldon",b,"unit"),boot(w,"seldon",b,"time"))
from p1 import prep,rec,slope
for ph in("dev","vault"):
  for h in(1,5):
    d=prep(ph,h).copy(); ob=np.mean([slope(rec(d,"y",r,equalpop=True)) for _ in range(5)]); f=d.groupby("event").y.transform("sum")/d.groupby("event").seldon.transform("sum"); N=[]
    for _ in range(10): d["ys"]=(r.random(len(d))<np.clip(d.seldon*f,0,1)).astype(float); N.append(slope(rec(d,"ys",r,equalpop=True)))
    print(ph,h,"equal-weight b observed %.2f; null independent + observed bias %.2f [%.2f,%.2f]"%(ob,np.mean(N),min(N),max(N)))
