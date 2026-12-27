"""5 + 7. Skill by decade/region/top-5 countries; tag choice; bootstrap checks. Uses saved dev predictions only."""
from common import *
reg=panel.read()[["unit","region","name"]].drop_duplicates("unit").set_index("unit")
RN={1:"EEur/CAsia",2:"LatAm",3:"MENA",4:"SSA",5:"West",6:"Asia-Pac"}
rng=np.random.default_rng(0)
def moving_block(la,lb,time,B=2000,ell=5):
    ys=np.unique(time); a=np.array([la[time==t].sum() for t in ys]); b=np.array([lb[time==t].sum() for t in ys]); n=len(ys); ell=min(ell,n)
    s=[]
    for _ in range(B):
        st=rng.integers(0,n,int(np.ceil(n/ell))); i=(st[:,None]+np.arange(ell)).ravel()[:n]%n; s.append(1-a[i].sum()/b[i].sum())
    return np.percentile(s,[2.5,97.5])*100
def twoway(la,lb,u,t,B=2000):
    ui=np.unique(u,return_inverse=True)[1]; ti=np.unique(t,return_inverse=True)[1]; K,T=ui.max()+1,ti.max()+1; s=[]
    for _ in range(B):
        w=rng.multinomial(K,np.full(K,1/K))[ui]*rng.multinomial(T,np.full(T,1/T))[ti]; s.append(1-(w@la)/(w@lb))
    s=np.array(s); return np.percentile(s,[2.5,97.5])*100,(s<=0).mean()
for name in ["coup","onset","breakdown","deaths"]:
    for h in (1,2,5,10):
        d=pred("hl15",name,h); f=pred("flat",name,h)
        prim="forest" if name=="deaths" else "ensemble"; bs=["pooled","own","mixed"] if name=="deaths" else ["climatology","unit_rate","logit_h"]
        S=(lambda x:M.crps_ensemble(np.stack(x),d.y)) if name=="deaths" else (lambda x:M.brier(x,d.y))
        assert (d.y.to_numpy()==f.y.to_numpy()).all()
        L={c:np.asarray(S(d[c])) for c in [prim,*bs]}; F={c:np.asarray(S(f[c])) for c in [prim,*bs]}
        b=min(bs,key=lambda c:L[c].mean()); la,lb=L[prim],L[b]; bf=min(bs,key=lambda c:F[c].mean())
        allb={("hl15",c):L[c] for c in bs}|{("flat",c):F[c] for c in bs}; bb=min(allb,key=lambda c:allb[c].mean())
        T=d.time.to_numpy(); U=d.unit.to_numpy(); R=reg.region.reindex(U).to_numpy()
        print(f"\n## {name} h={h}: vs {b} {sk(la,lb):.1f} | flat primary vs flat best({bf}) {sk(F[prim],F[bf]):.1f} | hl15 primary vs best baseline of either tag {bb}: {fmt(la,allb[bb],d)} | flat vs hl15 primary loss {sk(F[prim],la):.1f}")
        print("  decade:",{f"{int(k)}s":round(sk(la[T//10*10==k],lb[T//10*10==k]),1) for k in np.unique(T//10*10)})
        print("  region:",{RN[int(k)]:(round(sk(la[R==k],lb[R==k]),1),int((d.y[R==k]>0).sum())) for k in np.unique(R)})
        print("  drop region:",{RN[int(k)]:round(sk(la[R!=k],lb[R!=k]),1) for k in np.unique(R)})
        dec=np.unique(T//10*10); print("  drop decade:",{f"{int(k)}s":round(sk(la[T//10*10!=k],lb[T//10*10!=k]),1) for k in dec})
        g=pd.Series(lb-la).groupby(U).sum().sort_values(ascending=False); top=g.index[:5]; m=~np.isin(U,top)
        print("  top5:",[reg.name[u] for u in top],"share of gain %.2f"%(g.iloc[:5].sum()/g.sum()),"| dropped:",fmt(la[m],lb[m],d[m]),"| countries with gain>0: %.2f"%(g>0).mean())
        mb=moving_block(la,lb,T,ell=max(5,h)); tw,p2=twoway(la,lb,U,T)
        print(f"  intervals: block-{max(5,h)}yr [{mb[0]:.1f},{mb[1]:.1f}]  two-way country x year [{tw[0]:.1f},{tw[1]:.1f}] p={p2:.4f}")
        # non-overlapping origins
        if h>1:
            print("  every h-th origin:",[round(sk(la[(T-o)%h==0],lb[(T-o)%h==0]),1) for o in range(h)])
