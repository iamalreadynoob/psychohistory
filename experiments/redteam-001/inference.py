"""7. False-positive rate of the max-of-two p under a null with country, year and serial effects sized from the data; Holm with two-way p."""
from common import *
rng=np.random.default_rng(1)
def boot(d,idx,B=400):
    k=idx.max()+1; s=np.bincount(idx,d,k); w=rng.multinomial(k,np.full(k,1/k),B); return ((w@s<=0).sum()+1)/(B+1)
ps={}
for name in ["coup","onset","breakdown","deaths"]:
    for h in (1,2,5,10):
        P=pred("hl15",name,h); prim="forest" if name=="deaths" else "ensemble"; bs=["pooled","own","mixed"] if name=="deaths" else ["climatology","unit_rate","logit_h"]
        S=(lambda x:np.asarray(M.crps_ensemble(np.stack(x),P.y))) if name=="deaths" else (lambda x:np.asarray(M.brier(x,P.y)))
        L={c:S(P[c]) for c in bs}; b=min(bs,key=lambda c:L[c].mean()); d=L[b]-S(P[prim])
        ui=np.unique(P.unit,return_inverse=True)[1]; ti=np.unique(P.time,return_inverse=True)[1]; K,T=ui.max()+1,ti.max()+1
        # two-way cluster-robust variance (Cameron-Gelbach-Miller): V_unit + V_year - V_cell
        c=d-d.mean(); Vu=(np.bincount(ui,c,K)**2).sum()*K/(K-1); Vt=(np.bincount(ti,c,T)**2).sum()*T/(T-1); Vc=(c**2).sum(); V=max(Vu+Vt-Vc,Vu,Vt)
        # year-level sums with Newey-West to lag h (overlapping windows)
        st=np.bincount(ti,c,T); NW=(st**2).sum()+2*sum((1-l/(h+1))*(st[l:]*st[:-l]).sum() for l in range(1,min(h,T-1)+1)); V2=max(Vu+max(NW,0)-Vc,Vu,NW)
        from scipy.stats import t as tdist
        df=min(K,T)-1; z=d.sum()/np.sqrt(V); z2=d.sum()/np.sqrt(V2); ps[name,h]=(max(boot(d,ui,20000),boot(d,ti,20000)),tdist.sf(z,df),tdist.sf(z2,df))
        # null simulation: unit effect, AR(h) year effect, heavy-tailed residual resampled from the data
        su=np.sqrt(max(Vu-Vc,0)/ (np.bincount(ui)**2).sum()); stt=np.sqrt(max(Vt-Vc,0)/(np.bincount(ti)**2).sum()); fp=0; n=300
        for _ in range(n):
            e=rng.normal(size=T+h); ye=np.array([e[i:i+h].mean() for i in range(T)])*np.sqrt(h)
            x=su*rng.normal(size=K)[ui]+stt*ye[ti]+rng.permutation(c); fp+=max(boot(x,ui),boot(x,ti))<.025
        print(f"{name:9s} h={h:2d} max-of-two p={ps[name,h][0]:.4f} two-way p={ps[name,h][1]:.4f} two-way+serial p={ps[name,h][2]:.4f} | null rejection at nominal 2.5%: {fp/n:.3f}  years={T}",flush=True)
k=list(ps); 
for j,n in enumerate(("registered","two-way","two-way+serial")): print("Holm",n,{f"{a}{h}":round(float(p),3) for (a,h),p in zip(k,M.holm([ps[i][j] for i in k]))})
