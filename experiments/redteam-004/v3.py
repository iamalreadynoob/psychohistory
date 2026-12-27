from common import *
pin(3)
import e004, inspect
a=pd.read_parquet(R+"/data/e004/dev_main.parquet").astype({"event":str,"model":str})
from psychohistory import seldon; print("categorical in current params:", "categorical_feature" in inspect.getsource(seldon.Trees))
for T in(2010,2012):
    _,took,b=e004.origin((T,["trees"],True)); z=a.merge(b.astype({"event":str}),on=["model",*K]); print(T,took,len(z),"max diff",(z.p_x-z.p_y).abs().max())
