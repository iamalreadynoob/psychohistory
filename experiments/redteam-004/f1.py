"""placebos and fragility on stored forecasts"""
from common import *
from psychohistory import events as E
pin(4)
rows,_=E.read(); r=np.random.default_rng(0); w=load("vault"); M=["seldon","specialist","trees","unit_rate"]
w=w.merge(rows[["unit","time","region","name","log_pop"]],on=["unit","time"])
print("real",skills(w,M).mean().round(1).to_dict())
for lab,by in(("within year",["event","h","n","time"]),("within country",["event","h","n","unit"])):
    z=[]
    for _ in range(5): v=w.assign(y=w.groupby(by).y.transform(lambda x:r.permutation(x.to_numpy()))); z.append(skills(v,M).mean())
    print("placebo",lab,pd.DataFrame(z).mean().round(1).to_dict())
def show(lab,v):
    v=cells(v); s=skills(v,M).mean(); print(f"{lab:38} seldon {s.seldon:5.1f} -unit_rate {s.seldon-s.unit_rate:+5.1f} -specialist {s.seldon-s.specialist:+5.2f} unit{boot(v,'seldon','specialist','unit',B=300)} time{boot(v,'seldon','specialist','time',B=300)}")
show("all",w)
for g in sorted(w.region.dropna().unique()): show(f"drop region {g}",w[w.region!=g])
g=w.assign(d=(w.y-w.specialist)**2-(w.y-w.seldon)**2).groupby(["event","h","n"]).d
w["gain"]=((w.y-w.specialist)**2-(w.y-w.seldon)**2)/w.groupby(["event","h","n"]).y.transform(lambda x:((x-x.mean())**2).sum())
top=w.groupby("name").gain.sum().sort_values(); print("top gain vs specialist",top.tail(5).round(3).to_dict(),"worst",top.head(5).round(3).to_dict()); show("drop 5 countries with most gain",w[~w.name.isin(top.tail(5).index)])
big=w.groupby("name").log_pop.max().sort_values().tail(5).index; show("drop 5 most populous",w[~w.name.isin(big)])
act=w[w.y==1].name.value_counts().head(5).index; print(list(act)); show("drop 5 countries with most events",w[~w.name.isin(act)])
for t in sorted(w.time.unique()): show(f"drop origin {t}",w[w.time!=t])
for h in(1,2,3,5,10): show(f"only h={h}",w[w.h==h])
print("window ends 2019-2025 with origin>=2018, dropping 2019 (COVID origin)"); show("origin>=2018",w[w.time>=2018])
b=w[w.event=="breakdown"]; df,y=E.build(); reg=y["breakdown"]; b=b.assign(under=[reg.at[t,u] for t,u in zip(b.time,b.unit)])
for lab,v in(("breakdown, all",b),("breakdown, still a democracy in t",b[b.under==0])): v=cells(v); print(lab,len(v),int(v[v.h==1].y.sum()),skills(v,M).mean().round(1).to_dict())
