"""Does structure really add little for coup/onset? logit_h+s with fair shrinkage, and classic vs logit_h. Also 1-year lag of conflict info (UCDP lag_months=6)."""
from common import *
from baselines import CL
from concurrent.futures import ProcessPoolExecutor as _P
import multiprocessing as mp
H=panel.HISTORY
def job(a):
    name,h=a; d=dev(name,h); s=f"\n## {name} h={h}\n"
    if name!="deaths":
        P=pred("hl15",name,h); y=P.y; f=lambda D,mk:M.brier(run(D,name,h,mk),y)
        lh={al:f(d,lambda:Logit(H,HL,al)) for al in (10.,100.)}; hs={al:f(d,lambda:Logit(panel.FEATURES,HL,al)) for al in (100.,1000.)}
        cl=f(d,lambda:Logit(CL[name],HL)); clh=f(d,lambda:Logit(list(dict.fromkeys(CL[name]+H)),HL,100.)); b=min(lh,key=lambda k:lh[k].mean())
        for al in hs: s+=f"  logit_hs a{al:.0f} vs best logit_h (a{b:.0f}) {fmt(hs[al],lh[b],P)}\n"
        s+=f"  classic vs best logit_h        {fmt(cl,lh[b],P)}\n  H+classic a100 vs best logit_h {fmt(clh,lh[b],P)}\n"
    if name in("onset","deaths","coup"):
        # lag every conflict-derived feature by one year (the source registry says 6 months)
        full=panel.read(); full=full[full.time<=2018].sort_values(["unit","time"]); cc=[c for c in H if c.startswith("conflict_")]
        L=full[["unit","time"]].join(full.groupby("unit")[cc].shift(1)); e=d.drop(columns=cc).merge(L,on=["unit","time"],how="left",validate="1:1")
        if name=="deaths":
            P=pred("hl15",name,h); F=M.crps_ensemble(np.stack(P.forest),P.y); r=rolling(e,panel.FEATURES,"y",h,origins(name,h),lambda:ForestDraws(panel.FEATURES,HL))
            assert (r.unit.to_numpy()==P.unit.to_numpy()).all(); G=M.crps_ensemble(np.stack(r.p),r.y)
            # own baseline without year-t deaths: drop training windows ending at T
            o=rolling(e,panel.FEATURES,"y",h,origins(name,h),lambda:Own1(h)); O=M.crps_ensemble(np.stack(o.p),o.y); O0=M.crps_ensemble(np.stack(P.own),P.y)
            s+=f"  lagged forest vs forest {fmt(G,F,P)}\n  lagged forest vs lagged own {fmt(G,O,P)}\n  lagged forest vs unlagged own {fmt(G,O0,P)}\n"
        else:
            p={k:run(e,name,h,mk) for k,mk in {"h":lambda:Logit(H,HL),"hs":lambda:Logit(panel.FEATURES,HL),"b":lambda:Boost(panel.FEATURES,HL)}.items()}
            E=M.brier(pool(p["h"],p["hs"],p["b"]),y); s+=f"  conflict info lagged 1y: ensemble vs logit_h (both lagged) {fmt(E,M.brier(p['h'],y),P)} | lagged vs registered ensemble {sk(E,M.brier(P.ensemble,y)):.1f}\n"
    return s
class Own1(PastDraws):
    def __init__(self,h): super().__init__("own",HL); self.h=h
    def fit(self,X,y,meta):
        k=meta.time.to_numpy()<meta.time.max(); return super().fit(X[k],y[k],meta[k])
if __name__=="__main__":
    with _P(4,mp_context=mp.get_context("spawn")) as ex:
        for s in ex.map(job,[("deaths",1),("deaths",5),("coup",1),("coup",5),("onset",1),("onset",5)]): print(s,flush=True)
