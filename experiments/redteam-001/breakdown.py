"""2. Breakdown: under-way events, threshold proximity, stronger V-Dem baselines."""
from common import *
from concurrent.futures import ProcessPoolExecutor as _P
import multiprocessing as mp
ProcessPoolExecutor=lambda n:_P(n,mp_context=mp.get_context("spawn"))
import polars as pl
from psychohistory import load
def regime():
    v=load.vdem(["country_id","year","v2x_regime","v2x_polyarchy","v2svindep"]).filter((pl.col("year")<=2018)&(pl.col("year")>=1945)).to_pandas()
    v=v[v.v2svindep==1].rename(columns={"country_id":"unit"}); v["unit"]=v.unit.astype(int); v["year"]=v.year.astype(int); return v
H=panel.HISTORY
SETS={"poly":["polyarchy"],"poly+sq":["polyarchy","polyarchy_sq"],"poly+d5":["polyarchy","polyarchy_d5"],"poly+dem_yrs":["polyarchy","log_dem_years"],
 "H+poly":H+["polyarchy"],"H+poly+sq+d5":H+["polyarchy","polyarchy_sq","polyarchy_d5"],"HS_noVdem":H+[c for c in panel.STRUCTURE if c not in [*panel.VDEM.values(),"polyarchy_sq","polyarchy_d5","polarisation_d5"]]}
def job(a):
    h,filt=a; d=dev("breakdown",h)
    r=regime(); R=r.set_index(["unit","year"]).v2x_regime
    d["rt"]=R.reindex(pd.MultiIndex.from_arrays([d.unit,d.time])).to_numpy()
    if filt: d=d[d.rt>=2].reset_index(drop=True)
    org=origins("breakdown",h)
    o=d[d.time.isin(org)&d.y.notna()].sort_values("time",kind="stable")[["unit","time","y","rt"]].reset_index(drop=True)
    P=pred("hl15","breakdown",h)
    if not filt: 
        o=o.merge(P.drop(columns="y"),on=["unit","time"],validate="1:1")
    else:
        for n,mk in {"climatology":lambda:UnitRate(HL,per_unit=False),"unit_rate":lambda:UnitRate(HL),"logit_h":lambda:Logit(H,HL),"logit_hs":lambda:Logit(panel.FEATURES,HL),"boost":lambda:Boost(panel.FEATURES,HL)}.items():
            r_=rolling(d,panel.FEATURES,"y",h,org,mk).rename(columns={"p":n}).drop(columns="y"); o=o.merge(r_,on=["unit","time"],validate="1:1")
        o["ensemble"]=pool(o.logit_h,o.logit_hs,o.boost)
    for n,c in SETS.items():
        r_=rolling(d,panel.FEATURES,"y",h,org,lambda c=c:Logit(c,HL)).rename(columns={"p":n}).drop(columns="y"); o=o.merge(r_,on=["unit","time"],validate="1:1")
    return a,o
def rep(o,t):
    print(f"\n## {t}: n={len(o)} events={int(o.y.sum())}"); L={c:M.brier(o[c],o.y) for c in o if c not in("unit","time","y","rt")}
    base=min(["climatology","unit_rate","logit_h"],key=lambda b:L[b].mean())
    print("best registered base",base,"| ensemble skill",fmt(L["ensemble"],L[base],o))
    print("skill vs climatology %:",{k:round(sk(v,L["climatology"]),1) for k,v in L.items()})
    for b in ["poly","poly+sq","poly+dem_yrs","H+poly","H+poly+sq+d5"]: print(f"  ensemble vs {b:13s}",fmt(L["ensemble"],L[b],o),"| logit_hs vs same",fmt(L["logit_hs"],L[b],o))
    print("  HS_noVdem vs logit_h",fmt(L["HS_noVdem"],L["logit_h"],o))
if __name__=="__main__":
    r=regime(); poly=r.set_index(["unit","year"]).v2x_polyarchy; reg=r.set_index(["unit","year"]).v2x_regime
    with ProcessPoolExecutor(4) as ex: res=dict(ex.map(job,[(int(h),f) for h in (sys.argv[1] if len(sys.argv)>1 else "1,5").split(",") for f in (0,1)]))
    for (h,f),o in res.items():
        rep(o,f"h={h} "+("REFIT on regime_t>=2" if f else "as registered"))
        if not f:
            u=o.rt<2; print(f"under way at t: rows {u.sum()} events {int(o.y[u].sum())} of {int(o.y.sum())}; mean p there {o.ensemble[u].mean():.2f}")
            rep(o[~u].reset_index(drop=True),f"h={h} trained as registered, TEST rows regime_t>=2")
            # size of the polyarchy move at the event
            e=o[o.y==1]; mv=[]
            for a,t in zip(e.unit,e.time):
                yr=next(k for k in range(t+1,t+h+1) if reg.get((a,k),9)<2); mv.append((poly.get((a,t-1)),poly.get((a,yr))))
            mv=np.array(mv,float); dlt=mv[:,0]-mv[:,1]
            print("events: polyarchy t-1 median %.2f; drop to event year median %.2f; share with drop<0.05: %.2f; <0.10: %.2f"%(np.median(mv[:,0]),np.median(dlt),(dlt<.05).mean(),(dlt<.1).mean()))
            sm=np.zeros(len(o),bool); sm[np.where(o.y==1)[0]]=dlt<.05
            rep(o[~sm].reset_index(drop=True),f"h={h} excluding small-move (<0.05) events (diagnosis)")
