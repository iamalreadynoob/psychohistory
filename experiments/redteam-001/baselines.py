"""4. Fairer baselines + ablation: tuned logit_h, small classic logits, history-only ensemble, more features. hl15 unless noted."""
from common import *
from concurrent.futures import ProcessPoolExecutor as _P
import multiprocessing as mp, sys
H=panel.HISTORY
CL={"coup":["polyarchy","polyarchy_sq","log_imr","coup_hl10","coup_since","coup_region"],
    "onset":["polyarchy","polyarchy_sq","log_imr","log_pop","conflict_region","conflict_since"],
    "breakdown":["polyarchy","log_gdppc","coup_hl10","log_dem_years","breakdown_region"]}
def job(a):
    name,h=a; d=dev(name,h); P=pred("hl15",name,h); y=P.y.to_numpy(); f=lambda mk:run(d,name,h,mk)
    M_={"logit_h a100":lambda:Logit(H,HL,100.),"logit_h a1000":lambda:Logit(H,HL,1000.),"logit_h a1":lambda:Logit(H,HL,1.),
        "classic":lambda:Logit(CL[name],HL),"classic flat":lambda:Logit(CL[name],None),"poly+imr":lambda:Logit(["polyarchy","log_imr"],HL),
        "own-kind H":lambda:Logit([c for c in H if c.startswith({"coup":"coup","onset":"conflict","breakdown":"breakdown"}[name])],HL),
        "boost_H":lambda:Boost(H,HL)}
    if name=="breakdown": M_["poly"]=lambda:Logit(["polyarchy"],HL)
    p={k:f(v) for k,v in M_.items()}
    p["pool(H,unit)"]=pool(P.logit_h,P.unit_rate); p["ens_H=pool(logit_h,boost_H)"]=pool(P.logit_h,p["boost_H"])
    p["pool(classic,logit_h)"]=pool(p["classic"],P.logit_h)
    L={k:M.brier(v,y) for k,v in p.items()}; cl=M.brier(P.climatology,y); e=M.brier(P.ensemble,y); lh=M.brier(P.logit_h,y)
    s=f"\n## {name} h={h}: ensemble vs clim {sk(e,cl):.1f}, vs logit_h {sk(e,lh):.1f}\n"
    for k,l in L.items(): s+=f"  {k:28s} vs clim {sk(l,cl):5.1f} | ensemble vs it {fmt(e,l,P)}\n"
    return s
if __name__=="__main__":
    n=sys.argv[1]; hs=[int(x) for x in sys.argv[2].split(",")]
    with _P(4,mp_context=mp.get_context("spawn")) as ex:
        for s in ex.map(job,[(n_,h) for n_ in n.split(",") for h in hs]): print(s,flush=True)
