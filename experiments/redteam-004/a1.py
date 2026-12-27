from common import *
pin(0)
M=["seldon",EQ,"trees","specialist","unit_rate"]
w=load("vault"); s=skills(w,M); print(len(w),len(s)); print(s.mean().round(2))
for a,b in (("seldon","specialist"),("seldon","unit_rate"),(EQ,"specialist"),("trees","specialist")): print(a,b,(s[a]-s[b]).mean().round(2),*[boot(w,a,b,by) for by in("unit","time")])
print("own country+time twoway?");
d=s.seldon-s.specialist
print("median cell diff",d.median().round(2),"share cells worse than specialist",(d<0).mean().round(2),"worse by >2:",(d<-2).mean().round(2))
print("top cells\n",d.sort_values().head(8).round(1),"\n",d.sort_values().tail(8).round(1))
print("event-equal weighting\n",s.groupby("event").mean().mean().round(2))
print("one-cell-per-event-size, h=1\n",s.xs(1,level="h").mean().round(2))
v=w[w.time>=2018]; v=cells(v); s2=skills(v,M); print("origins>=2018 only (no overlap with dev years): cells",len(s2),"rows",len(v)); print(s2.mean().round(2)); 
for a,b in (("seldon","specialist"),("seldon","unit_rate")): print(a,b,(s2[a]-s2[b]).mean().round(2),*[boot(v,a,b,by) for by in("unit","time")])
print(s2.groupby("event").mean().round(1))
v=w[w.time<2018]; print("share of rows with origin<2018:",round(len(v)/len(w),2)," windows' years before 2019 share for h=10")
# pools
w["spec+eq"]=ex((lg(w.specialist)+lg(w[EQ]))/2); w["spec+trees"]=ex((lg(w.specialist)+lg(w.trees))/2); w["all3"]=ex((lg(w.specialist)+lg(w.trees)+lg(w[EQ]))/3)
print("pools",skills(w,["seldon","spec+eq","spec+trees","all3"]).mean().round(2).to_dict()); 
for a in("spec+trees","all3"): print("seldon -",a,[boot(w,"seldon",a,by) for by in("unit","time")])
# pooled log-loss
print("log loss (mean over cells)",{m:round(float(pd.Series(-np.where(w.y==1,np.log(np.clip(w[m],1e-5,1)),np.log(np.clip(1-w[m],1e-5,1)))).groupby([w.event,w.h,w.n]).mean().mean()),4) for m in M+["climatology","spec+trees"]})
