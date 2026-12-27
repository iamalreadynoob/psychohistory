"""Holdout skill of experiment 004, split by seen and unseen event types."""
import pandas as pd
from e004_claims import data
from e004_score import *

pd.set_option("display.width",200); pd.set_option("display.max_columns",20)
w=data("vault").drop(columns=["region","log_pop"])
P=[("seldon","specialist"),("eq_k5_r0.01","specialist"),("seldon","unit_rate")]
new=w.event.isin(["violence","displacement","economy"])
for lab,v in (("ALL",w),("UNSEEN events",w[new]),("SPENT events",w[~new])):
    v=v.reset_index(drop=True); t,c=summary(v,P,500); print("==",lab,len(v),"forecasts",len(c),"cells\n",t.to_string())
print(by_event(w)); print(by_event(w,"h"))
