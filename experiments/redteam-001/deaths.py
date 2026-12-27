"""6. Deaths: stronger simple baselines, and where the CRPS gain comes from. Development data only."""
from common import *
from concurrent.futures import ProcessPoolExecutor as _P
import multiprocessing as mp, sys
Q=(np.arange(DRAWS)+.5)/DRAWS
def job(h):
    d=dev("deaths",h); P=pred("hl15","deaths",h); y=P.y.to_numpy(); T=P.time.to_numpy(); U=P.unit.to_numpy()
    # last resolved annual value per country: log1p deaths in year t (public at t under the same rule as conflict status)
    a=panel.read(); a=a[(a.time<=2018)]; yr=a.pivot(index="time",columns="unit",values="y_deaths").loc[1989:2018]
    x1=np.log1p(yr); x3=np.log1p(yr.rolling(3,min_periods=1).mean())
    g=lambda X,t,u:X.stack().reindex(pd.MultiIndex.from_arrays([t,u])).fillna(0).to_numpy()
    d["x1"],d["x3"]=g(x1,d.time,d.unit),g(x3,d.time,d.unit); d=d[d.y.notna()]
    tx1,tx3=g(x1,T,U),g(x3,T,U)
    out={k:np.empty((len(P),DRAWS)) for k in ("change","bin_x1","bin_x3","nn_x1x3")}
    for t in np.unique(T):
        tr=d[d.time+h<=t]; w=weights(tr,HL); Y=tr.y.to_numpy(); m=np.where(T==t)[0]
        b1,b3=tr.x1.to_numpy(),tr.x3.to_numpy()
        for i in m:
            # AR-style: last value + empirical past changes, drawn from the 100+ training rows with nearest last value
            for k,dist in (("bin_x1",abs(b1-tx1[i])),("bin_x3",abs(b3-tx3[i])),("nn_x1x3",abs(b1-tx1[i])+abs(b3-tx3[i]))):
                c=np.partition(dist,min(60,len(dist)-1))[min(60,len(dist)-1)]; s=dist<=c+1e-12
                out[k][i]=_quantiles_(Y[s],w[s])
            s=(b1>0)==(tx1[i]>0); out["change"][i]=np.maximum(tx1[i]+_quantiles_((Y-b1)[s],w[s]),0)
    F=np.stack(P.forest); C={"forest":M.crps_ensemble(F,y),**{k:M.crps_ensemble(np.stack(P[k]),y) for k in ("pooled","own","mixed")},**{k:M.crps_ensemble(v,y) for k,v in out.items()}}
    # forest given the deaths-level lags the primary never saw, and history-only forest
    s=f"\n## deaths h={h} n={len(P)} zero share {np.mean(y==0):.2f}\n  mean CRPS "+str({k:round(v.mean(),3) for k,v in C.items()})+"\n"
    for k in C:
        if k!="forest": s+=f"  forest vs {k:8s} {fmt(C['forest'],C[k],P)}\n"
    best=min([k for k in C if k!="forest"],key=lambda k:C[k].mean()); reg=min(("pooled","own","mixed"),key=lambda k:C[k].mean())
    ever=pd.Series(tx3>0).to_numpy(); 
    for nm,m in (("recent conflict (x3>0)",ever),("no recent conflict",~ever),("y==0",y==0),("y>0",y>0)):
        s+=f"  {nm:24s} n={m.sum():4d} share of loss({reg}) {C[reg][m].sum()/C[reg].sum():.2f} gain share {(C[reg]-C['forest'])[m].sum()/(C[reg]-C['forest']).sum():.2f} skill vs {reg} {sk(C['forest'][m],C[reg][m]):.1f} vs {best} {sk(C['forest'][m],C[best][m]):.1f}\n"
    lo,hi=np.percentile(F,[5,95],axis=1); cv=(y>=lo)&(y<=hi); wide=hi>0
    s+=f"  cover90 all {cv.mean():.3f}; recent-conflict rows {cv[ever].mean():.3f}; y>0 rows {cv[y>0].mean():.3f}; degenerate [0,0] intervals {np.mean(~wide):.2f}\n"
    return s
def _quantiles_(y,w):
    o=np.argsort(y); c=np.cumsum(w[o])/w.sum(); return y[o][np.minimum(np.searchsorted(c,Q),len(y)-1)]
if __name__=="__main__":
    with _P(4,mp_context=mp.get_context("spawn")) as ex:
        for s in ex.map(job,[1,2,5,10]): print(s,flush=True)
