"""stronger opponents, dev only. usage b1.py ; writes b1.parquet in scratch"""
from common import *
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
ORI=[2001,2003,2005,2007,2009,2011,2013,2014,2015,2016]
CORE=["polyarchy","polyarchy_sq","log_imr","log_pop"]
def job(a):
    i,T=a; pin(i%5)
    import lightgbm as lgb
    from psychohistory import events as E
    from psychohistory.models import Logit
    rows,mags=E.read(); t=rows.time.to_numpy(); tr=(t<=T-1)&(t>=1960); now=rows[t==T]; out=[]
    RS=rows[tr]
    MID={"war":"deaths_last","violence":"violence_last","displacement":"displaced_rise","economy":"growth","coup":"coup_since","onset":"conflict_since","breakdown":"polyarchy"}
    for e in E.EVENTS:
        own=[c for c in E.OWN[e] if c not in CORE]
        sets={"spec_a10":(CORE+own,10),"spec_a2":(CORE+own,2),"mid_a10":(list(dict.fromkeys(CORE+own+["log_age","log_gdppc","conflict_hl10","conflict_region","coup_hl10","log_density","median_age","gdp_growth5","deaths_mean3","violence_mean3","displaced","growth"])),10),
              "full_a30":(E.FEATURES+["log_pop"],30),"full_a100":(E.FEATURES+["log_pop"],100)}
        for h in E.HORIZONS:
            if T+h>2018: continue
            for n in E.SIZES[e]:
                y=E.hit(np.where(t+h<=T,mags[e,h],np.nan)[tr],n); ok=~np.isnan(y)
                yn=E.hit(mags[e,h][t==T],n); on=~np.isnan(yn)
                if y[ok].sum()<10 or not on.any(): continue
                X=RS[ok]; m=X[["unit","time"]]; ps={}
                for k,(c,a) in sets.items():
                    if k.startswith("full") : c=[x for x in c if X[x].notna().any()]
                    ps[k]=Logit(c,15,a).fit(X,y[ok],m).predict(now,now[["unit","time"]])
                # lag-masked labels: outcomes of slow sources known only to T-1
                if e in("economy","displacement","breakdown"):
                    k2=ok&(t[tr]+h<=T-1); ps["spec_lagged_labels"]=Logit(CORE+own,15).fit(RS[k2],y[k2],RS[k2][["unit","time"]]).predict(now,now[["unit","time"]]) if y[k2].sum()>=1 else ps["spec_a10"]
                else: ps["spec_lagged_labels"]=ps["spec_a10"]
                w=0.5**((X.time.max()-X.time.to_numpy())/15); F=E.FEATURES+["log_pop"]
                g=lgb.train({"objective":"binary","learning_rate":.04,"num_leaves":8,"min_data_in_leaf":40,"lambda_l2":10,"feature_fraction":.3,"bagging_fraction":.7,"bagging_freq":1,"num_threads":1,"verbose":-1,"max_bin":63,"seed":0},lgb.Dataset(X[F].to_numpy(np.float32),y[ok],weight=w),100)
                ps["cell_trees"]=g.predict(now[F].to_numpy(np.float32),num_threads=1)
                # last-value lookup: weighted frequency in bins of the single last value
                x=X[MID[e]].fillna(0).to_numpy(); xn=now[MID[e]].fillna(0).to_numpy()
                q=np.unique(np.r_[-np.inf,np.log1p([1,25,100,1000,10000])]) if e in("war","violence") else np.unique(np.r_[-np.inf,np.quantile(x,[.2,.4,.6,.8,.9,.97])])
                b=np.digitize(x,q); bn=np.digitize(xn,q); base=(w@y[ok]+.5)/(w.sum()+1)
                fr={j:(w[b==j]@y[ok][b==j]+3*base)/(w[b==j].sum()+3) for j in range(len(q)+1)}
                ps["last_value"]=np.array([fr[j] for j in bn])
                out.append(pd.DataFrame({k:v[on] for k,v in ps.items()}).assign(event=e,h=h,n=0. if n is None else float(n),unit=now.unit.to_numpy()[on],time=T))
    return pd.concat(out)
if __name__=="__main__":
    with ProcessPoolExecutor(5,mp_context=get_context("spawn")) as ex_: r=pd.concat(ex_.map(job,enumerate(ORI)))
    r.to_parquet(os.path.dirname(os.path.abspath(__file__))+"/b1.parquet")
