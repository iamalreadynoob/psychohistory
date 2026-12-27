from common import *
pin(4)
a=pd.read_parquet(R+"/data/e004/dev_main.parquet"); b=pd.read_parquet(R+"/data/e004/dev_refactor.parquet"); 
print(b.model.astype(str).unique(),b.time.unique()); a=a.astype({"event":str,"model":str}); b=b.astype({"event":str,"model":str})
z=a.merge(b,on=["model",*K]); z["d"]=(z.p_x-z.p_y).abs(); print(len(z),z.groupby(["model","time"]).d.max())
from psychohistory import events as E; from psychohistory.seldon import Trees
rows,mags=E.read(); t=rows.time.to_numpy(); T=2010; tr=(t<=T-1)&(t>=1960); now=rows[t==T]
m=Trees().fit(rows[tr].reset_index(drop=True),{k:np.where(t+k[1]<=T,v,np.nan)[tr] for k,v in mags.items()})
s=a[(a.model=="trees")&(a.time==T)]
for e,h,n in(("war",1,25.),("war",1,1000.),("coup",1,0.),("violence",5,25.),("economy",1,5.)):
    p=pd.Series(m.predict(now,e,h,None if n==0 else n),index=now.unit); q=s[(s.event==e)&(s.h==h)&(s.n==n)].set_index("unit").p; dd=(p.reindex(q.index)-q); print(e,h,n,"max %.3f mean abs %.4f corr %.4f"%(dd.abs().max(),dd.abs().mean(),np.corrcoef(p.reindex(q.index),q)[0,1]))
