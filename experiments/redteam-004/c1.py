from common import *
pin(5)
from psychohistory import events as E, load as L, panel
df,y=E.build(); names=df.drop_duplicates("unit").set_index("unit").name
u=L.load("unhcr"); print(u.year.min(),u.year.max()); print(u.groupby("year")[["refugees","asylum_seekers","idps"]].sum().tail(4)/1e6)
v=L.vdem(["country_id","country_text_id","year"]).to_pandas(); iso=v[v.year>=1946].drop_duplicates("country_id",keep="last").set_index("country_text_id").country_id
u=u.assign(unit=u.coo_iso.map(iso)).dropna(subset=["unit"]); print("dup iso-years",u.duplicated(["unit","year"]).sum())
idp=u.pivot(index="year",columns="unit",values="idps").reindex(range(1989,2026)).fillna(0); ref=u.assign(r=u.refugees+u.asylum_seekers).pivot(index="year",columns="unit",values="r").reindex(range(1989,2026)).fillna(0)
first=(idp>0).idxmax().where((idp>0).any()); st=y["stock"]
for n in(1e4,1e5,1e6):
    m=E.hit(E.magnitude(y,"displacement",1).to_numpy(),n); T,U=np.where(m==1); yr=st.index.to_numpy()[T]+1; un=st.columns.to_numpy()[U]
    d=pd.DataFrame({"year":yr,"unit":un}); d["first"]=[first.get(a)==b for a,b in zip(un,yr)]
    d["restart"]=[(idp.at[b,a]>0 and idp.at[b-1,a]==0) if b>1989 else False for a,b in zip(un,yr)]
    d["idp_only"]=[(ref.at[b,a]-ref.at[b-1,a])<n for a,b in zip(un,yr)]
    d["art"]=d["restart"]&d.idp_only
    for lab,q in(("1994+",d),("2019+",d[d.year>=2019])): print(f"n={n:.0e} {lab}: h=1 events {len(q)}; first-ever IDP figure {q['first'].sum()}; IDP went 0->positive {q.restart.sum()}; of which event vanishes without IDP {q.art.sum()} ({q.art.mean():.0%})")
    if n==1e5: print([(names[a],b,round(idp.at[b,a]/1e6,2)) for a,b in d[d.art][["unit","year"]].itertuples(index=False)][:40])
# was there conflict when idp counting began?
dead=y["war"]; v_=y["violence"]
f=[(names[a],int(b)) for a,b in first.dropna().items()]; print("first IDP year count by year",pd.Series([b for _,b in f]).value_counts().sort_index().to_dict())
q=first.dropna(); lagc=[(dead.at[int(b)-1,a] if a in dead and b-1>=1989 else np.nan) for a,b in q.items()]; print("countries whose first IDP figure came with 25+ battle deaths already the year BEFORE:",sum(np.array(lagc)>=25),"of",len(q))
# GDP coverage/NaN; missing at end selection
g=y["gdp"]; print("gdp non-missing by year",g.notna().sum(1).loc[[1990,2000,2010,2018,2019,2020,2023,2024,2025]].to_dict()); print("missing 2024 but in 2015:",[names[c] for c in g.columns if pd.notna(g.at[2015,c]) and pd.isna(g.at[2024,c])])
print("stock 2025 zero while 2024>1e5",[names[c] for c in st.columns if st.at[2024,c]>1e5 and st.at[2025,c]==0], "violence notna",v_.notna().sum(1).loc[[1988,1989,2024,2025]].to_dict(),"war",dead.notna().sum(1).loc[[1988,1989,2024,2025]].to_dict())
print("war: nan units with existing rows, 2020:",[names[c] for c in dead.columns if pd.isna(dead.at[2020,c]) and df[(df.unit==c)&(df.time==2020)].exists.any()])
# breakdown already under way at t
r=df[df.exists&df.at_breakdown]; reg=y["breakdown"]; a=r[(r.time>=2000)&(r.time<=2024)]; now=np.array([reg.at[t,k] for t,k in zip(a.time,a.unit)]); nx=np.array([reg.at[t+1,k] for t,k in zip(a.time,a.unit)])
print("breakdown h=1 events 2001-25:",int(np.nansum(nx)),"already below democracy in t:",int(np.nansum((nx==1)&(now==1))))
# feature-label timing: correlation of each feature at t with y lead vs contemporaneous, exact equality checks
S=df.set_index(["time","unit"]); 
print("displaced(t)==log1p(stock[t-1])",np.nanmax(np.abs(S.displaced.unstack().loc[2005]-np.log1p(st.loc[2004]))),"growth(t)==g[t-1]-g[t-2]",np.nanmax(np.abs(S.growth.unstack().loc[2005]-np.log(g.loc[2004]/g.loc[2003]))))
