import os, sys, warnings
os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"
sys.path.insert(0,"/home/sado/Projects/psychohistory/src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from psychohistory import panel, vault, metrics as M
from psychohistory.backtest import rolling
from psychohistory.models import *
HL=15
E001="/home/sado/Projects/psychohistory/data/e001"
def dev(name,h):
    d=vault.dev_view(panel.target(panel.read(),name,h),h)
    if name=="deaths": d=d[d.time>=1989]
    return d.reset_index(drop=True)
def pred(tag,name,h): return pd.read_parquet(f"{E001}/dev_{tag}_{name}_{h}.parquet")
def origins(name,h):
    o=range(2000 if name=="deaths" else 1970, vault.DEV_END-h+1)
    return [t for t in o if name!="deaths" or t>=1990+h]
def run(d,name,h,make,cols=None,org=None):
    return rolling(d,cols or panel.FEATURES,"y",h,org or origins(name,h),make).p.to_numpy()
def sk(a,b): return 100*(1-np.mean(a)/np.mean(b))
def fmt(la,lb,d):
    u,t=M.skill(la,lb,d.unit),M.skill(la,lb,d.time)
    return f"{100*u['skill']:6.1f}  unit[{100*u['lo']:.1f},{100*u['hi']:.1f}] year[{100*t['lo']:.1f},{100*t['hi']:.1f}]"
