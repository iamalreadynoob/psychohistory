from common import *
pin(0)
b=pd.read_parquet(os.path.dirname(os.path.abspath(__file__))+"/b1.parquet"); w=load("dev"); w=w[w.time.isin(b.time.unique())].merge(b,on=K); w=cells(w)
print(len(w),w.time.nunique(),"check: my spec_a10 vs stored specialist max diff",np.abs(w.spec_a10-w.specialist).max())
w["trees+logit cell"]=ex((lg(w.cell_trees)+lg(w.specialist))/2); w["cell_trees+mid"]=ex((lg(w.cell_trees)+lg(w.mid_a10))/2); w["cell_trees+full"]=ex((lg(w.cell_trees)+lg(w.full_a100))/2)
M=["seldon",EQ,"trees","specialist","spec_a2","mid_a10","full_a30","full_a100","cell_trees","trees+logit cell","cell_trees+mid","cell_trees+full","spec_lagged_labels","last_value","unit_rate"]
s=skills(w,M); print(len(s),"cells"); 
for m in M[1:]: print(f"{m:20} skill {s[m].mean():5.1f}  seldon minus it {(s.seldon-s[m]).mean():+.2f} unit {boot(w,'seldon',m,'unit')} time {boot(w,'seldon',m,'time')}")
print("seldon",s.seldon.mean().round(2)); print(s.groupby("event").mean().round(1).T); print(s.groupby("h").mean().round(1).T)
wv=w[w.event.isin(["war","violence"])]; print("war+violence: seldon - last_value",(skills(wv,M).seldon-skills(wv,M).last_value).mean().round(2),boot(wv,"seldon","last_value","unit"))
