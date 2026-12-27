from common import *
pin(1)
from psychohistory import events as E
M=["seldon",EQ,"trees","specialist","unit_rate"]
rows,mags=E.read()
print(len(rows),rows.time.min(),rows.time.max())
# recent-event flags known at t: war: deaths in t,t-1,t-2 ; displacement rise etc.
r=rows[["unit","time","region","name","conflict_now","coup_since","conflict_since","breakdown_since","deaths_last","deaths_mean3","deaths_mean10","violence_last","violence_mean3","displaced","displaced_rise","growth","worst_fall","polyarchy"]]
for ph in ("vault","dev"):
    w=load(ph).merge(r,on=["unit","time"])
    q={"war":w.deaths_mean3.fillna(0)<np.log1p(25/3),"violence":w.violence_mean3.fillna(0)<np.log1p(25/3),"displacement":w.displaced_rise.fillna(0)<np.log1p(1e4),
       "economy":w.worst_fall.fillna(0)>-0.05,"coup":w.coup_since>np.log1p(5),"onset":w.conflict_since>np.log1p(10),"breakdown":w.breakdown_since>np.log1p(10)}
    quiet=np.zeros(len(w),bool)
    for e,m in q.items(): quiet|=((w.event==e)&m).to_numpy()
    for lab,m in (("QUIET (no recent event of the type)",quiet),("ACTIVE",~quiet)):
        v=cells(w[m]); s=skills(v,M)
        # climatology is a poor ref for the subset: also use in-subset mean = oracle constant per cell
        v["subset_mean"]=v.groupby(["event","h","n"]).y.transform("mean"); s3=skills(v,M+["climatology"],"subset_mean")
        print("\n==",ph,lab,"rows",len(v),"cells",len(s)); print(pd.DataFrame({"vs clim":s.mean(),"vs subset mean":s3.mean()}).round(1).T)
        for a,b in (("seldon","specialist"),("seldon","unit_rate")): print(a,"-",b,(s[a]-s[b]).mean().round(2),*[boot(v,a,b,by) for by in("unit","time")])
        print(s3.groupby("event").mean().round(1))
