"""Independent recomputation: plain pandas, no project scoring code."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

O="data/e002/"
# outcomes straight from the raw files
from psychohistory import load

c=load.load("coups").to_pandas(); ids=load.vdem(["country_id","COWcode","year"]).drop_nulls().to_pandas(); m=ids.groupby("COWcode").country_id.first()
cs=set(zip(c.cow_code.map(m),c.year))
d=pd.read_parquet(O+"vault_coup_5.parquet"); y=[float(any((u,t+k) in cs for k in range(1,6))) for u,t in zip(d.unit,d.time)]
print("coup5 outcome mismatches",int((d.y!=y).sum()),"skill",round(100*(1-((d.ensemble2-y)**2).sum()/((d.logit_h100-y)**2).sum()),2))
u=load.load("ucdp_cy").select("country_id","year","sb_total_deaths_best").to_pandas(); code={**{int(k):v for k,v in m.items()},340:m[345],678:m[679],260:m[255]}
dd=u.assign(unit=u.country_id.map(code)).dropna().groupby(["unit","year"]).sb_total_deaths_best.sum()
d=pd.read_parquet(O+"vault_deaths_1.parquet"); y=np.log1p([dd.get((a,t+1),0) for a,t in zip(d.unit,d.time)]); print("deaths1 outcome max diff",abs(y-d.y).max())
crps=lambda X:np.mean([np.abs(x-v).mean()-.5*np.abs(x[:,None]-x[None]).mean() for x,v in zip(X,y)])
print("deaths1 skill vs own",round(100*(1-crps(d.blend)/crps(d.own)),2))
r=pd.read_parquet("data/panel_lag0.parquet"); d=pd.read_parquet(O+"vault_breakdown_1.parquet"); v=load.vdem(["country_id","year","v2x_regime"]).to_pandas().set_index(["country_id","year"]).v2x_regime
print("breakdown1 mismatches",sum((v[(a,t+1)]<2)!=bool(b) for a,t,b in zip(d.unit,d.time,d.y)),"at risk not democracy",sum(v[(a,t)]<2 for a,t in zip(d.unit,d.time)))
nm=r.drop_duplicates("unit").set_index("unit").name
print("events",[(nm[a],t+1) for a,t,b in zip(d.unit,d.time,d.y) if b])
# derived yes/no: 25+ deaths. descriptive

from psychohistory import metrics as M

L=np.log1p(25)
for h in (1,5):
  for ph in ("dev","vault"):
    d=pd.read_parquet(O+f"{ph}_deaths_{h}.parquet"); b=(d.y>=L).astype(float); p={k:np.clip((np.stack(d[k])>=L).mean(1),.0025,.9975) for k in ("blend","neighbours","own","last_change")}
    s=M.calibration_slope(p["blend"],b,d.unit); print(h,ph,"rate {:.3f} mean {:.3f}".format(b.mean(),p["blend"].mean()),{k:(round(M.brier(q,b).mean(),4),round(roc_auc_score(b,q),3)) for k,q in p.items()},"slope {:.2f} [{:.2f} {:.2f}]".format(s["slope"],s["lo"],s["hi"]))
p=pd.read_parquet("data/panel_lag1.parquet").set_index(["unit","time"]).deaths_last
d=pd.read_parquet(O+"vault_deaths_1.parquet"); d=d[d.time>=2021]; b=d.y>=L; z=[p[(a,t)] for a,t in zip(d.unit,d.time)]; print("AUC of last year's deaths alone, 2022-25:",round(roc_auc_score(b,z),3))
