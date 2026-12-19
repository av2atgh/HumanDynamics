"""Robustness of the split test: effort model over t*, between-person share of sensitivity, and the order effect (consecutive vs shuffled) in queues."""
import numpy as np
from split import *
g=np.random.default_rng(3); N,n=3000,200; F=[(3,4),(5,8),(9,16),(17,32),(33,60)]
def line(nm,a,b,p): print('%-50s'%nm,*['%.3f(%.3f)'%stat(a,b,p,*B,40)[:2] for B in F],flush=True)
def both(nm,T):
    p=np.repeat(np.arange(len(T)),T.shape[1]-1); line(nm,T[:,:-1].ravel(),T[:,1:].ravel(),p)
for ts in (.5,1,2,5,20,170):
    k=ts**-1.86
    for w,sz in (('person',(N,1)),('bout',(N,n))):
        both('effort a=1.86 t*=%g sensitivity per %s'%(ts,w),np.maximum(1,np.ceil((g.exponential(1,(N,n))/g.exponential(k,sz))**(1/1.86))).astype(int))
# the published law taken as iid bouts
t=np.arange(1,961)
for nm,k in (('active k=1.15',1.15),('inactive k=3.15e-5',3.15e-5)):
    q=1/t/(1+k*t**1.86); both('published law, iid bouts, '+nm,g.choice(t,(N,n),p=q/q.sum()))
import importlib.util,sys,io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import split_synth as ss
for nm,o in [('queue L=2 p=.99',ss.queue(2,.99,1,40000,200)),('queue L=5 p=.99',ss.queue(5,.99,1,40000,200)),('queue effort s=4',ss.queue(2,.99,4,40000,200)),('pair L=3',ss.queue(3,.99,1,40000,200,True))]:
    for st,l in ((0,'rest'),(1,'active')):
        X=[[],[],[]];Y=[[],[],[]]
        for i in range(len(o)):
            _,L,S=runs(o[i]); v=L[1:-1][S[1:-1]==st]
            if len(v)<2: continue
            for Z,u in ((X,v),(Y,g.permutation(v))): Z[0].append(u[:-1]);Z[1].append(u[1:]);Z[2].append(np.full(len(u)-1,i))
        line(nm+' '+l,*map(np.concatenate,X)); line('     shuffled',*map(np.concatenate,Y))
