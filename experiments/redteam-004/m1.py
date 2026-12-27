from common import *
from concurrent.futures import ProcessPoolExecutor
from psychohistory import mule, events as E
S=4000
def crps(s,k): s=np.sort(s); n=len(s); return np.abs(s-k).mean()-np.sum((2*np.arange(1,n+1)-n-1)*s)/n**2
def logs(s,k): # smoothed pmf over 0..180
    p=np.bincount(s.astype(int),minlength=200)[:200]+.05; return -np.log(p[int(k)]/p.sum())
def isc(s,k): lo,hi=np.percentile(s,[5,95]); return hi-lo+20*max(lo-k,0)+20*max(k-hi,0)
def run(e):
    pin(E.EVENTS.index(e)%5)
    from scipy.stats import nbinom
    d=load("dev"); v=load("vault"); 
    first=lambda x: x[(x.event==e)&(x.h==1)&(x.n==x[x.event==e].n.min())].merge(REG,on=["unit","time"])
    a=first(d).sort_values(["time","region"]); b=first(v)
    L=np.array([[mule.loglik(a.seldon.to_numpy(),a.y.to_numpy(),a.time.to_numpy(),a.region.to_numpy(),i,j) for j in mule.GRID] for i in mule.GRID])
    i,j=np.unravel_index(L.argmax(),L.shape); sw,sr=mule.GRID[i],mule.GRID[j]
    # simple overdispersion: Var = m + phi m^2 , phi by moments on dev years
    c=a.groupby("time").agg(k=("y","sum"),m=("seldon","sum")); r=np.random.default_rng(0)
    phi=max(((c.k-c.m)**2-c.m).sum()/(c.m**2).sum(),1e-6); bias=c.k.sum()/c.m.sum()
    hist={T+1:g.y.sum() for T,g in pd.concat([a,b]).drop_duplicates(["unit","time"]).groupby("time")}
    rate={T+1:g.y.mean() for T,g in pd.concat([a,b]).drop_duplicates(["unit","time"]).groupby("time")}
    out=[]
    for T,g in b.groupby("time"):
        k=g.y.sum(); m=g.seldon.sum()
        P={"no mule":mule.simulate(g.seldon,g.region,0,0,S).sum(1),"mule":mule.simulate(g.seldon,g.region,sw,sr,S).sum(1)}
        P["NB phi(dev)"]=r.negative_binomial(1/phi,1/(1+phi*m),S)
        past=np.array([rate[t] for t in range(T-9,T+1) if t in rate])*len(g)  # last 10 resolved years, scaled to at-risk n
        P["past 10y counts"]=np.round(r.choice(past,S)); 
        # past-year count with binomial noise
        P["last year +/-"]=np.round(np.maximum(past[-1]+r.choice(np.diff(np.array([rate[t] for t in range(T-14,T+1) if t in rate]))*len(g),S),0))
        for n,s in P.items():
            lo,hi=np.percentile(s,[5,95]); out.append((e,T+1,n,k,m,lo,hi,hi-lo,lo<=k<=hi,crps(s,k),logs(s,k),isc(s,k)))
    return e,sw,sr,phi,bias,pd.DataFrame(out,columns=["event","year","model","k","m","lo","hi","width","cov","crps","logs","isc"])
rows,_=E.read(); REG=rows[["unit","time","region"]]
if __name__=="__main__":
    with ProcessPoolExecutor(5) as x: R_=list(x.map(run,E.EVENTS))
    A=pd.concat([r[-1] for r in R_]); 
    for r in R_: print(r[0],"sw %.2f sr %.2f NB phi %.3f dev actual/forecast %.2f"%r[1:5])
    print(A.groupby("model")[["width","cov","crps","logs","isc"]].mean().round(2))
    print("excluding economy 2020\n",A[~((A.event=="economy")&(A.year==2020))].groupby("model")[["width","cov","crps","logs","isc"]].mean().round(2))
    print(A.pivot_table(index="event",columns="model",values=["cov","width","crps"]).round(2).to_string())
    print(A[A.model.isin(["mule","no mule"])&A.event.isin(["displacement","economy"])].pivot_table(index=["event","year","k","m"],columns="model",values=["lo","hi"]).round(1).to_string())
    D=A.pivot_table(index=["event","year"],columns="model",values="cov").astype(float); y=D.groupby("year").mean(); r=np.random.default_rng(0)
    print("coverage diff mule-no mule, year bootstrap",(D["mule"]-D["no mule"]).mean().round(3),np.percentile([ (lambda q:(q["mule"]-q["no mule"]).mean())(y.iloc[r.integers(0,len(y),len(y))]) for _ in range(2000)],[2.5,97.5]).round(3))
    for m in("crps","logs"):
        C=A.pivot_table(index=["event","year"],columns="model",values=m); 
        for alt in("no mule","NB phi(dev)","past 10y counts"):
            dd=(C["mule"]-C[alt]); yy=dd.groupby("year").mean(); print(m,"mule -",alt,dd.mean().round(3),np.percentile([yy.iloc[r.integers(0,len(yy),len(yy))].mean() for _ in range(2000)],[2.5,97.5]).round(3),"| ex displacement+economy",dd.drop(["displacement","economy"],level=0).mean().round(3))
