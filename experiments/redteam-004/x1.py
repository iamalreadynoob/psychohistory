"""C: population exponents under other specifications. Development only (outcomes to 2018)."""
from common import *
import sys
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
def fit(a):
    i,var,seed=a; pin(i%5)
    from psychohistory import events as E, seldon as S
    rows,mags=E.read(); t=rows.time.to_numpy(); k=(t<=2017)&(t>=1960)
    if "noCI" in var: k&=~rows.name.isin(["China","India"]).to_numpy()
    if "no10" in var: k&=~rows.unit.isin(rows[rows.time==2010].nlargest(10,"log_pop").unit).to_numpy()
    past={q:np.where(t+q[1]<=2018,m,np.nan)[k] for q,m in mags.items()}; rows=rows[k].reset_index(drop=True)
    drop=[]
    if "nodens" in var: drop+=["log_density"]
    if "nomom" in var: # total effect: remove past-event size features which already carry population
        drop+=["deaths_last","deaths_mean3","deaths_mean10","violence_last","violence_mean3","displaced","displaced_rise"]
        for e in ("war","violence","displacement"): S.OWN[e]=["polyarchy","polyarchy_sq","log_gdppc"]
        S.OWN["onset"]=["polyarchy","polyarchy_sq","log_gdppc"]
        drop+=["conflict_hl2","conflict_hl10","conflict_since","conflict_now"]
    S.FEATURES=[f for f in S.FEATURES if f not in drop]
    w=None
    if seed:
        u,j=np.unique(rows.unit,return_inverse=True); w=np.random.default_rng(seed).multinomial(len(u),np.ones(len(u))/len(u))[j].astype(float)
    q=S.Equation(factors=5,ridge=0.01 if "ridge" not in var else 0.03,maxiter=200).fit(rows,past,w).q
    return var,seed,q["pi"]
if __name__=="__main__":
    V=sys.argv[1].split(","); B=int(sys.argv[2])
    from psychohistory.events import EVENTS
    with ProcessPoolExecutor(5,mp_context=get_context("spawn")) as x: r=list(x.map(fit,[(i,v,s) for i,(v,s) in enumerate((v,s) for v in V for s in range(B+1))]))
    for v in V:
        P=np.array([p for a,s,p in r if a==v]); print(f"{v:14}"," ".join(f"{e[:6]} {P[0,j]:+.2f}"+(f"[{P[1:,j].min():+.2f},{P[1:,j].max():+.2f}]" if B else "") for j,e in enumerate(EVENTS)),flush=True)
