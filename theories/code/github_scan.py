"""Parameter scan: for every theory, the parameter set closest to the data in SIX statistics: y, beta, C_0 at H=2 and 8 h.
distance = rms of (synthetic-data)/sqrt(se_data^2+sd_synth^2). Not a p-value: the statistics are correlated. Writes results/github_scan.txt"""
import io,contextlib,itertools,numpy as np,sys
import github_daily as gd
G={H:gd.setup(H) for H in (2,8)}
src=open('github_open.py').read();op=src[src.index("def openlist"):src.index("def sessions")]
g=G[2];exec(op,g)
def ystat(g,R): 
    y=[np.mean(r-d['s']<g['H']) for d,r in zip(g['D'],R)];n=[len(r) for r in R];return np.average(y,weights=n),y,n
def stats(R,real=False):
    v=[];s=[]
    for H in (2,8):
        C,sc,b,sb,y=gd.cov(G[H],R,real);_,yy,n=ystat(G[H],R);r=np.random.default_rng(0);bs=[np.average(np.array(yy)[w],weights=np.array(n)[w]) for w in r.integers(0,len(n),(300,len(n)))]
        v+=[y,b,C[0]];s+=[np.std(bs),sb,sc[0]]
    return np.array(v),np.array(s)
V,S=stats([d['r'] for d in g['D']],True);print('DATA  y2 b2 C2 y8 b8 C8',V.round(4),'se',S.round(4),flush=True)
def daily_open(L0,load): return g['openlist'](L0,load)
M={'independent, constant rates':[((),lambda:g['synth']('resample',0,0,0))],
 'independent, daily rates':[((q,),lambda q=q:g['synth']('resample',0,0,q)) for q in (.1,.2,.3,.4,.5,.6,.7,.8,1.)]}
for k,rho in (('random',0),('priority',.5),('priority',.9)):
    for nc in (1,2,3,5,8,16): M['closed, %s rho=%g, %d servers'%(k,rho,nc)]=[((l,dy),lambda k=k,rho=rho,nc=nc,l=l,dy=dy:g['multi'](k,rho,l,nc,dy)) for l in (1.2,1.6,2.2,3,4.5,7) for dy in (0,.5)]
for L0 in (2,5,20,50): M['open, L0=%d'%L0]=[((l,),lambda L0=L0,l=l:daily_open(L0,l)) for l in (.1,.2,.35,.5,.8,1.3)]
for nm,P in M.items():
    best=[]
    for par,f in P:
        w=np.array([stats(f())[0] for _ in range(2)]);m=w.mean(0);best.append((np.sqrt((((m-V)/np.maximum(S,1e-9))**2).mean()),par,m,f))
    best.sort(key=lambda z:z[0]);_,par,_,f=best[0]
    w=np.array([stats(f())[0] for _ in range(6)]);m=w.mean(0);z=(m-V)/np.sqrt(S**2+w.var(0,ddof=1));print('%-38s best %-12s dist %.2f  z: %s | %s'%(nm,par,np.sqrt((z**2).mean()),' '.join('%+.1f'%q for q in z),m.round(3)),flush=True)
