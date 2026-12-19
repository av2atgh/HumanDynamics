"""Parameter scan of the split test: range of D(s) over parameters, and closest approach to NHANES (rms difference over the five bins, systematic scale, not a p-value)."""
import numpy as np,io,contextlib
from split import *
with contextlib.redirect_stdout(io.StringIO()): import split_synth as ss
g=np.random.default_rng(5);N,n=2000,200
def Dof(T):
    T=np.minimum(np.maximum(1,np.ceil(T)),1e6).astype(int);p=np.repeat(np.arange(len(T)),T.shape[1]-1);return np.array([stat(T[:,:-1].ravel(),T[:,1:].ravel(),p,*B,2)[0] for B in BINS])
def rd(k): 
    l=next(z for z in open('../results/order_nhanes.txt') if z.startswith(k));import re;return np.array([float(v) for v in re.findall(r'([\d.]+)\(',l)])
A,I=rd('active   consecutive  '),rd('inactive consecutive  ');print('active',A,'inactive',I)
def rep(nm,rows):
    X=np.array([r[1] for r in rows]);print('%-34s range of D:'%nm,' '.join('%.2f-%.2f'%(np.nanmin(X[:,j]),np.nanmax(X[:,j])) for j in range(5)))
    for t,l in ((A,'active'),(I,'inactive')):
        e=[np.sqrt(np.nanmean((x-t)**2)) if np.isfinite(x).all() else 9 for x in X];j=int(np.argmin(e));print('    closest to %-9s %s rms %.3f  D %s'%(l,rows[j][0],e[j],X[j].round(2)),flush=True)
lam=lambda r,k,s:g.gamma(r,k/r,s) if np.isfinite(r) else np.full(s,k)
for who,sz in (('person',(N,1)),('bout',(N,n))):
    R=[((ga,r,ts),Dof((g.exponential(1,(N,n))/np.maximum(lam(r,ts**-ga,sz),1e-12))**(1/ga))) for ga in (1.2,1.5,1.86,2.2,3) for r in (.3,.5,1,2,np.inf) for ts in (.3,1,3,10,30,100)]
    rep('effort per %s (gamma,r,t*)'%who,R)
    if who=='bout': rep('   same, gamma>=1.5 and t*>=100',[x for x in R if x[0][0]>=1.5 and x[0][2]>=100])
R=[((r,m),Dof(g.geometric(np.clip(g.gamma(r,m/r,(N,n)),1e-4,1)))) for r in (.1,.2,.35,.5,1,2,5) for m in (.03,.1,.3,.6)];rep('constant rate per bout, gamma(r,m)',R)
def q(L,p,s,pair,st,T=20000,M=150):
    o=ss.queue(L,p,s,T,M,pair);A_=[];B_=[];P=[]
    for i in range(M):
        _,l,S=runs(o[i]);a,b=pairs(l,S,st);A_.append(a);B_.append(b);P.append(np.full(len(a),i))
    A_,B_,P=map(np.concatenate,(A_,B_,P));return np.array([stat(A_,B_,P,*B,2)[0] for B in BINS])
for st,l in ((1,'activity'),(0,'rest')):
    rep('priority queue (L,p,s) '+l,[((L,p,s),q(L,p,s,False,st)) for L in (2,3,5,10) for p in (.8,.9,.97,.99,.999) for s in (1,3)])
    rep('interacting pair (L,p) '+l,[((L,p),q(L,p,1,True,st)) for L in (2,3,5) for p in (.8,.9,.97,.99)])
