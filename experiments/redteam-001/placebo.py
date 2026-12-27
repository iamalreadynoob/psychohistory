"""3. Placebos. within-year: permute outcome across at-risk countries in each year. within-country: permute over years in each country.
Refit logit_h, logit_hs, boost, unit_rate, climatology on the permuted data."""
from common import *
from concurrent.futures import ProcessPoolExecutor as _P
import multiprocessing as mp
ProcessPoolExecutor=lambda n:_P(n,mp_context=mp.get_context("spawn"))
def job(a):
    name,h,kind,seed=a; d=dev(name,h); r=np.random.default_rng(seed)
    d=d[d.y.notna()].reset_index(drop=True)
    d["y"]=d.groupby("time" if kind=="year" else "unit").y.transform(lambda s:r.permutation(s.to_numpy()))
    f=lambda mk:run(d,name,h,mk)
    P={"climatology":f(lambda:UnitRate(HL,per_unit=False)),"unit_rate":f(lambda:UnitRate(HL)),"logit_h":f(lambda:Logit(panel.HISTORY,HL)),"logit_hs":f(lambda:Logit(panel.FEATURES,HL)),"boost":f(lambda:Boost(panel.FEATURES,HL))}
    P["ensemble"]=pool(P["logit_h"],P["logit_hs"],P["boost"])
    y=rolling(d,panel.FEATURES,"y",h,origins(name,h),lambda:UnitRate(HL,per_unit=False)).y.to_numpy()
    L={k:M.brier(p,y).mean() for k,p in P.items()}; b=min(["climatology","unit_rate","logit_h"],key=L.get)
    return {"t":name,"h":h,"kind":kind,"seed":seed,"best":b,"ens_vs_best":100*(1-L["ensemble"]/L[b]),"ens_vs_logit_h":100*(1-L["ensemble"]/L["logit_h"]),**{k+"_vs_clim":100*(1-v/L["climatology"]) for k,v in L.items() if k!="climatology"}}
if __name__=="__main__":
    jobs=[(n,h,k,s) for n,h in (("coup",1),("coup",5),("breakdown",1)) for k in ("year","unit") for s in range(4 if k=="year" else 2)]
    with ProcessPoolExecutor(4) as ex: t=pd.DataFrame(ex.map(job,jobs))
    pd.set_option("display.width",250); print(t.round(2).to_string(index=False))
