import sys,csv,numpy as np
from scipy.optimize import least_squares
D={}
for r in csv.DictReader(open(sys.argv[1])):
    try: D.setdefault((r['Cohort'],r['Type']),[]).append((int(r['Length']),float(r['Probability'])))
    except ValueError: pass
def logbin(d):
    d=np.array(sorted(d)); e=1.2**np.arange(0,42); x=[];y=[];w=[]
    for a,b in zip(e[:-1],e[1:]):
        L=np.arange(np.ceil(a-1e-9),np.ceil(b-1e-9)); 
        if len(L)==0: continue
        m=np.isin(d[:,0],L); s=d[m,1].sum()
        if s>0: x.append(np.exp(np.log(L).mean())); y.append(s/len(L))
    return np.array(x),np.array(y)
M={
'paper 1/t*S (a in 1-3)':(lambda t,q:-np.log(t)-np.log1p(np.exp(q[0])*t**q[1]),[(-3,1.8),(-9,1.8)],([-25,1],[14,3])),
'paper, a free':(lambda t,q:-np.log(t)-np.log1p(np.exp(q[0])*t**q[1]),[(-3,1.8),(-9,1.8),(-3,.6)],([-40,.01],[14,8])),
'own hazard -dS/dt':(lambda t,q:q[0]+(q[1]-1)*np.log(t)-2*np.log1p(np.exp(q[0])*t**q[1]),[(-3,1.8),(-6,1.5)],([-25,1],[14,3])),
'power law':(lambda t,q:-q[0]*np.log(t),[(1.5,)],([0],[6])),
'power+exp cutoff':(lambda t,q:-q[0]*np.log(t)-np.exp(q[1])*t,[(1.2,-5),(2.5,-5)],([0,-25],[6,2])),
'Gamma mix const hazard':(lambda t,q:-q[0]*np.log1p(np.exp(q[1])*t),[(1.5,0),(2.5,0),(2,-3)],([.5,-15],[10,14])),
'1/rate mix const hazard':(lambda t,q:np.log(np.maximum(np.exp(-np.exp(q[0])*t)-np.exp(-np.exp(q[0])*(1+np.exp(q[1]))*t),1e-300))-np.log(t),[(-6,4),(-3,2),(-5,6)],([-15,-5],[2,14])),
'lognormal':(lambda t,q:-np.log(t)-(np.log(t)-q[0])**2/(2*q[1]**2),[(1,1.5),(0,1)],([-60,.1],[8,20])),
}
import collections
A=collections.defaultdict(list)
for key in sorted(D):
    x,y=logbin(D[key]); ly=np.log(y); n=len(x)
    h=[]
    d=dict(D[key]); tot=sum(d.values()); s=[sum(v for k,v in d.items() if k>=t) for t in (1,2,5,10,20,50,100,200)]
    print(key,'n',n,'maxlen',max(k for k,v in D[key] if v>0),'sum %.3f'%tot,'hazard@1,2,5,10,20,50,100,200',[round(d.get(t,0)/z,4) if z else None for t,z in zip((1,2,5,10,20,50,100,200),s)])
    for m,(f,p0,b) in M.items():
        best=None
        for p in p0:
            g=lambda q:ly-(lambda v:v+(ly-v).mean())(f(x,q))
            r=least_squares(g,p,bounds=b,x_scale='jac')
            if best is None or r.cost<best.cost: best=r
        ss=2*best.cost; R2=1-ss/((ly-ly.mean())**2).sum(); k=len(best.x)+2; aic=n*np.log(ss/n)+2*k+2*k*(k+1)/(n-k-1)
        A[key[1],m].append((aic,R2)); print('   %-26s R2=%.4f AICc=%7.1f'%(m,R2,aic),np.round(best.x,3))
for ty in ('REST','ACT'):
    ref=np.array(A[ty,'paper 1/t*S (a in 1-3)'])[:,0]
    for m in M:
        a=np.array(A[ty,m]); print(ty,'%-26s medR2 %.4f  median dAICc vs paper %.1f  better in %d/%d'%(m,np.median(a[:,1]),np.median(a[:,0]-ref),(a[:,0]<ref).sum(),len(ref)))
