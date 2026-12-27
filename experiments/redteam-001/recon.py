"""1/2. Rebuild development outcomes independently from raw files; reproduce saved predictions; single-feature AUC audit."""
from common import *
import polars as pl
from psychohistory import load
from psychohistory.backtest import audit
v=load.vdem(["country_id","COWcode","year","v2x_regime","v2svindep"]).filter((pl.col("year")<=2018)&(pl.col("year")>=1945)).to_pandas()
code=v.dropna(subset=["COWcode"]).drop_duplicates("COWcode").set_index("COWcode").country_id.astype(int); 
c=load.load("coups").filter(pl.col("year")<=2018).to_pandas(); C=set(zip(c.cow_code.map(code),c.year))
a=load.load("ucdp_acd").filter((pl.col("year")<=2018)&pl.col("type_of_conflict").cast(pl.Int64).is_in([3,4])).select("year","gwno_loc").to_pandas()
A={(code.get(float(g)),y) for s,y in zip(a.gwno_loc.astype(str),a.year) for g in s.split(",")}
r=v[v.v2svindep==1]; B={(int(u),int(y)) for u,y,g in zip(r.country_id,r.year,r.v2x_regime) if g<2}
for n,S in (("coup",C),("onset",A),("breakdown",B)):
    for h in (1,5):
        P=pred("hl15",n,h); y=[any((u,t+k) in S for k in range(1,h+1)) for u,t in zip(P.unit,P.time)]
        print(n,h,"mismatches",int((np.array(y)!=P.y.astype(bool)).sum()),"of",len(P),"| audit flags",audit(dev(n,h),panel.FEATURES,"y"), "| max time+h", int((P.time+h).max()))
d=dev("breakdown",1); P=pred("hl15","breakdown",1); print("reproduces logit_hs:",np.abs(run(d,"breakdown",1,lambda:Logit(panel.FEATURES,HL))-P.logit_hs).max())
