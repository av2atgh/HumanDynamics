"""Which theories does the split test separate? Each synthetic person has 400 spells of each kind."""
import numpy as np
from split import *
g=np.random.default_rng(0); N=3000; n=200
def rep(name,T):
    T=np.maximum(1,np.ceil(T)).astype(int); p=np.repeat(np.arange(len(T)),T.shape[1]-1)
    print('%-46s'%name,*['%.3f(%.3f)'%stat(T[:,:-1].ravel(),T[:,1:].ravel(),p,a,b,50)[:2] if 1 else 0 for a,b in BINS],flush=True)
print('%-46s'%'sum of pair',*['%-12s'%str(b) for b in BINS])
def geo(l,size): return g.geometric(np.clip(l,1e-4,1),size)
rep('constant rate, one per person (gamma)',geo(1-np.exp(-g.gamma(1.5,.2,(N,1))),(N,n)))
rep('constant rate, one per person (1/rate)',geo(np.exp(g.uniform(np.log(.005),0,(N,1))),(N,n)))
rep('constant rate redrawn each spell (1/rate)',geo(np.exp(g.uniform(np.log(.005),0,(N,n))),(N,n)))
k=.05
rep('effort a=1.86, sensitivity per person',(g.exponential(1,(N,n))/g.exponential(k,(N,1)))**(1/1.86))
rep('effort a=1.86, sensitivity per spell',(g.exponential(1,(N,n))/g.exponential(k,(N,n)))**(1/1.86))
# queues
def queue(L,p,s,T,M,pair=False):
    x=g.random((M,L)); out=np.zeros((M,T),np.int8); r=np.arange(M); I=g.random((M,2));O=g.random((M,2))**(1/(L-1))
    for t in range(T):
        if not pair:
            b=np.where(g.random(M)<p,x.argmax(1),g.integers(0,L,M)); u=g.random(M); x[r,b]=np.where(b==0,u**s,u); out[:,t]=b==0
        else:
            w=np.where(g.random((M,2))<p,I>O,g.random((M,2))*L<1); a=w.all(1); u=g.random((M,2))
            I=np.where(a[:,None],u,I); O=np.where(a[:,None],O,u**(1/(L-1))); out[:,t]=a
    return out
for nm,o in [('priority queue L=2 p=.99',queue(2,.99,1,20000,200)),('queue, effort lowers priority L=2 s=4',queue(2,.99,4,20000,200)),('pair L=3 p=.99',queue(3,.99,1,20000,200,True))]:
    for st,l in ((0,'rest'),(1,'active')):
        A=[];B=[];P=[]
        for i in range(len(o)):
            _,L_,S_=runs(o[i]); a,b=pairs(L_,S_,st); A.append(a);B.append(b);P.append(np.full(len(a),i))
        A,B,P=map(np.concatenate,(A,B,P)); print('%-46s'%(nm+' '+l),*['%.3f(%.3f)'%stat(A,B,P,a,b,50)[:2] for a,b in BINS],flush=True)
