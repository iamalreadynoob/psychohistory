from common import *
pin(3)
import lightgbm as lgb, e004
a=pd.read_parquet(R+"/data/e004/dev_main.parquet").astype({"event":str,"model":str}); o=lgb.train
def patched(par,ds,n): 
    F=len(par["monotone_constraints"]); return o({**par,"categorical_feature":[F-3]},ds,n)
def go(lab):
    for T in(2010,2012):
        _,_,b=e004.origin((T,["trees"],True)); z=a.merge(b.astype({"event":str}).drop(columns="y"),on=["model",*K]); z=cells(z); c=a[(a.model=="climatology")][[*K,"p"]].rename(columns={"p":"climatology"}); z=z.merge(c,on=K); print(lab,T,"max diff",(z.p_x-z.p_y).abs().max(),"skill stored/now",skills(z,["p_x","p_y"]).mean().round(1).to_dict())
go("current code"); lgb.train=patched; go("categorical restored")
