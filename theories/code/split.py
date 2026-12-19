"""Split test. For two spells T1,T2 ended at one common constant rate, T1 | T1+T2=s is uniform on 1..s-1 whatever the rate.
 D = <|2T1-s|/(s-2)> observed / expected under uniform. D<1 rising hazard, D=1 constant, D>1 falling hazard or rate changing between the two spells."""
import numpy as np
def expct(s):
    s=np.asarray(s); return np.array([np.abs(2*np.arange(1,k)-k).mean()/(k-2) for k in s])
EX=np.array([np.nan]*3+list(expct(np.arange(3,2001))))
def stat(t1,t2,pid,lo,hi,nb=300,rng=np.random.default_rng(1)):
    s=t1+t2; m=(s>=lo)&(s<=hi); t1,s,pid=t1[m],s[m],pid[m]
    if len(s)<30: return np.nan,np.nan,len(s)
    o=np.abs(2*t1-s)/(s-2); e=EX[s]; u,inv=np.unique(pid,return_inverse=True)
    O=np.bincount(inv,o);E=np.bincount(inv,e); r=O.sum()/E.sum()
    b=[(lambda w:(O*w).sum()/(E*w).sum())(np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u))) for _ in range(nb)]
    return r,np.std(b),len(s)
def runs(st):
    c=np.flatnonzero(np.diff(st))+1; b=np.r_[0,c]; return b,np.diff(np.r_[b,len(st)]),st[b]
BINS=[(3,4),(5,8),(9,16),(17,32),(33,60)]
def pairs(L,S,state):
    """complete consecutive spells of given state (drop first and last spell of segment)"""
    L=L[1:-1];S=S[1:-1]; k=L[S==state]; return k[:-1],k[1:]
