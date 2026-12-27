"""6b. Is the persistence result robust to k, to lagging deaths a year, and does the forest recover when given deaths lags?"""
from common import *
from deaths import _quantiles_
from concurrent.futures import ProcessPoolExecutor as _P
import multiprocessing as mp
def job(h):
    d=dev("deaths",h); P=pred("hl15","deaths",h); y=P.y.to_numpy(); T=P.time.to_numpy(); U=P.unit.to_numpy()
    a=panel.read(); a=a[a.time<=2018]; yr=a.pivot(index="time",columns="unit",values="y_deaths").loc[1989:2018]
    F=M.crps_ensemble(np.stack(P.forest),y); s=f"\n## h={h}\n"
    feats={}
    for lag in (0,1):
        for nm,X in (("x1",np.log1p(yr)),("x3",np.log1p(yr.rolling(3,min_periods=1).mean()))):
            v=X.shift(lag).stack(); feats[f"{nm}l{lag}"]=v
            d[f"{nm}l{lag}"]=v.reindex(pd.MultiIndex.from_arrays([d.time,d.unit])).fillna(0).to_numpy()
    d=d[d.y.notna()].reset_index(drop=True); te=d.set_index(["time","unit"]).loc[list(zip(T,U))]
    for lag in (0,1):
        for k in (30,60,150):
            o=np.empty((len(P),DRAWS))
            for t in np.unique(T):
                tr=d[d.time+h<=t]; w=weights(tr,HL); Y=tr.y.to_numpy(); B=tr[[f"x1l{lag}",f"x3l{lag}"]].to_numpy()
                for i in np.where(T==t)[0]:
                    q=te[[f"x1l{lag}",f"x3l{lag}"]].iloc[i].to_numpy(); dist=abs(B-q).sum(1); kk=min(k,len(dist)-1); z=dist<=np.partition(dist,kk)[kk]+1e-12
                    o[i]=_quantiles_(Y[z],w[z])
            s+=f"  deaths lag {lag} k={k:3d}: forest vs nn {fmt(F,M.crps_ensemble(o,y),P)}\n"
        c=panel.FEATURES+[f"x1l{lag}",f"x3l{lag}"]
        if h in (1,5):
            r=rolling(d,c,"y",h,origins("deaths",h),lambda:ForestDraws(c,HL)); G=M.crps_ensemble(np.stack(r.p),r.y)
            assert (r.unit.to_numpy()==U).all(); s+=f"  forest+deaths(lag {lag}) CRPS {G.mean():.3f}; vs forest {fmt(G,F,P)}\n"
    return s
if __name__=="__main__":
    with _P(3,mp_context=mp.get_context("spawn")) as ex:
        for s in ex.map(job,[1,2,5]): print(s,flush=True)
