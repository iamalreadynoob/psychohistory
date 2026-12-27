"""1. Truncation test: scramble every raw value after year CUT; features dated <= CUT must not move.
Also scramble V-Dem at t=CUT only (V-Dem should be used through t-1)."""
from common import *
real=panel.raw_tables
CUT=2005
t0,years,units,names,region,unm=real()
def go(fn):
    t={k:v.copy() for k,v in t0.items()}
    fn(t)
    panel.raw_tables=lambda:(t,years,units,names,region,unm)
    d,_=panel.build(); return d
base=go(lambda t:None); base=base[base.time<=CUT]
rng=np.random.default_rng(0)
def scramble(keys,frm,to=9999):
    def fn(t):
        for k in keys:
            m=(years>=frm)&(years<=to)
            x=t[k].to_numpy(float).copy(); s=x[m]; x[m]=rng.permutation(s.ravel()).reshape(s.shape); t[k]=pd.DataFrame(x,index=t[k].index,columns=t[k].columns)
    return fn
def cmp(tag,fn):
    d=go(fn); d=d[d.time<=CUT]
    ch=[c for c in base.columns if not c.startswith("y_") and not base[c].equals(d[c])]
    print(tag,"changed non-outcome columns at t<=CUT:",ch)
    if "FEATURE" in tag: pass
vd=["v2x_regime",*panel.VDEM]; allk=list(t0)
cmp("all raw > CUT",scramble(allk,CUT+1))
cmp("V-Dem at CUT only",scramble(vd,CUT,CUT))
cmp("WPP+GDP at CUT-1..CUT",scramble([*panel.WPP,"gdppc"],CUT-1,CUT))
# region: static, taken from last V-Dem row; does it ever change?
from psychohistory import load
import polars as pl
v=load.vdem(["country_id","year","e_regionpol_6C","v2svindep","COWcode"]).to_pandas(); v=v[(v.year>=1946)&(v.v2svindep==1)]
n=v.groupby("country_id").e_regionpol_6C.nunique(); print("units with >1 region:",int((n>1).sum()), "NaN region:",int(region.isna().sum()))
print("unmatched codes",unm)
# exists vs history of future: units whose independence ends before 2018
d=panel.read(); d=d[d.time<=2018]; g=d[d.exists].groupby("name").time.max(); print("units ending early",g[g<2018].to_dict())
