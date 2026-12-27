import os,sys
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ.setdefault(v,"1")
os.environ.setdefault("XLA_FLAGS","--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
sys.dont_write_bytecode=True
R="/home/sado/Projects/psychohistory"
sys.path[:0]=[R+"/src",R+"/experiments"]
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width",220); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",200)
def pin(i): 
    c=sorted(os.sched_getaffinity(0)); os.sched_setaffinity(0,{c[(2*i)%len(c)],c[(2*i+1)%len(c)]})
def lg(p): p=np.clip(p,1e-5,1-1e-5); return np.log(p/(1-p))
def ex(z): return 1/(1+np.exp(-z))
K=["event","h","n","unit","time"]; EQ="eq_k5_r0.01"
def load(phase):
    """own implementation, no project scoring code"""
    P=R+"/data/e004/"
    d=pd.read_parquet(P+"dev_main.parquet") 
    if phase!="dev": d=pd.concat([d.assign(s=0),pd.read_parquet(P+"vault_main.parquet").assign(s=1)])
    d=d.astype({"event":str,"model":str}).drop_duplicates(["model",*K])
    w=d.set_index([*K,"y","model"]).p.unstack("model").dropna().reset_index()
    if phase!="dev": w=w[w.time+w.h>=2019]
    return cells(w).assign(seldon=lambda x: ex((lg(x[EQ])+lg(x.trees))/2))
def cells(w,ev=5,co=5):
    g=w[w.y==1].groupby(["event","h","n"]).unit.agg(["size","nunique"])
    g=g[(g["size"]>=ev)&(g["nunique"]>=co)]
    return w.merge(g.reset_index()[["event","h","n"]],on=["event","h","n"]).reset_index(drop=True)
def skills(w,ms,ref="climatology"):
    """mean over cells of 100*(1-Brier/Brier_ref)"""
    e=pd.DataFrame({m:(w[m]-w.y)**2 for m in [*ms,ref]}).groupby([w.event,w.h,w.n]).sum()
    return pd.DataFrame({m:100*(1-e[m]/e[ref]) for m in ms})
def boot(w,a,b,by,ref="climatology",B=1000,seed=1):
    ms=list(dict.fromkeys([a,b,ref])); cid=w.groupby(["event","h","n"]).ngroup().to_numpy(); g=pd.factorize(w[by])[0]; G=g.max()+1;C=cid.max()+1
    S={m:np.bincount(g*C+cid,((w[m]-w.y)**2).to_numpy(),G*C).reshape(G,C) for m in ms}
    wt=np.random.default_rng(seed).multinomial(G,np.ones(G)/G,B)
    d=100*((wt@S[b]-wt@S[a])/(wt@S[ref])); return np.percentile(np.nanmean(d,1),[2.5,97.5]).round(1)
