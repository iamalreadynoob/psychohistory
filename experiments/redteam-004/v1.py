from common import *
pin(4)
for f in("dev_probe","dev_tune_eq","dev_tune_b","dev_main","vault_main"):
    d=pd.read_parquet(R+f"/data/e004/{f}.parquet"); print(f,sorted(d.model.astype(str).unique()),"origins",sorted(d.time.unique()))
from psychohistory import events as E; from psychohistory.seldon import Trees
rows,mags=E.read(); t=rows.time.to_numpy(); T=2010; tr=(t<=T-1)&(t>=1960); m=Trees().fit(rows[tr].reset_index(drop=True),{k:np.where(t+k[1]<=T,v,np.nan)[tr] for k,v in mags.items()})
d=pd.read_parquet(R+"/data/e004/dev_main.parquet"); d=d[(d.model=="trees")&(d.time==T)&(d.event=="war")&(d.h==1)&(d.n==25)].set_index("unit").p; now=rows[t==T]; p=pd.Series(m.predict(now,"war",1,25),index=now.unit); print("refactored Trees vs stored, max abs diff",(p-d).abs().max())
