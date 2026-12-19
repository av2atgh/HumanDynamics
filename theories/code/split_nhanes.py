"""Split test on NHANES hip 2003-06 adults, 06:00-22:00, non-wear = >=60 consecutive zero minutes, days with >=10 h wear.
Pairs: consecutive complete bouts of one state within a wear segment. Controls: pair members taken from different days/random order (shuffle within person)."""
import sys,numpy as np,pandas as pd
from split import *
rng=np.random.default_rng(2)
def load(w):
    x=np.load('../data/nhanes/%s.npy'%w); d=pd.read_sas('../data/nhanes/DEMO_%s.xpt'%w); ad=set(d.SEQN[d.RIDAGEYR>=18].astype(int)); return x[np.isin(x[:,0],list(ad))]
def segs(x):
    cut=np.flatnonzero(np.diff(x[:,0]))+1
    for p in np.split(x,cut):
        if p[0,4]!=1 : continue
        c=p[:,3]; b,L,S=runs((c==0).astype(int)); nw=np.zeros(len(c),bool)
        for i in np.flatnonzero((S==1)&(L>=60)): nw[b[i]:b[i]+L[i]]=1
        day=(p[:,1]-1)//1440; ok=~nw&(p[:,2]>=360)&(p[:,2]<1320)
        for d in np.unique(day):
            m=(day==d); 
            if (ok&m).sum()<600: continue
            i=np.flatnonzero(ok&m)
            for s in np.split(i,np.flatnonzero(np.diff(i)>1)+1):
                if len(s)>30: yield p[0,0],c[s]
def collect(SG,thr,gap=0):
    R={0:[[],[],[]],1:[[],[],[]]}; W={0:{},1:{}}
    for pid,c in SG:
        st=(c>=thr).astype(int)
        if gap:
            b,L,S=runs(st)
            for i in range(1,len(b)-1):
                if S[i]==0 and L[i]<=gap: st[b[i]:b[i]+L[i]]=1
        _,L,S=runs(st)
        if len(L)<5: continue
        for k in (0,1):
            a,b2=pairs(L,S,k); R[k][0].append(a);R[k][1].append(b2);R[k][2].append(np.full(len(a),pid)); W[k].setdefault(pid,[]).append(L[1:-1][S[1:-1]==k])
    return {k:tuple(map(np.concatenate,v)) for k,v in R.items()},W
SG=[s for w in 'CD' for s in segs(load(w))]; print('segments',len(SG),'persons',len({s[0] for s in SG}))
print('%-34s'%'sum of pair',*['%-20s'%str(b) for b in BINS])
for thr,gap in ((2020,0),(2020,1),(2020,2),(760,0),(100,0)):
    P,W=collect(SG,thr,gap)
    for k,n in ((1,'active'),(0,'rest')):
        a,b,p=P[k]; print('%-34s'%('>=%d gap<=%d %s'%(thr,gap,n)),*['%.3f(%.3f) %-6d'%stat(a,b,p,*B,100) for B in BINS],flush=True)
        if thr==2020 and gap==0:
            A=[];B_=[];Q=[]
            for q,l in W[k].items():
                v=np.concatenate(l); v=rng.permutation(v); A.append(v[:-1]);B_.append(v[1:]);Q.append(np.full(len(v)-1,q))
            A,B_,Q=map(np.concatenate,(A,B_,Q)); print('%-34s'%'   shuffled within person',*['%.3f(%.3f) %-6d'%stat(A,B_,Q,*B,100) for B in BINS],flush=True)
