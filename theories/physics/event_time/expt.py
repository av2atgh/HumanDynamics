"""Simulated experiment, one image per cycle. The occupied traps are known from the previous image; all depths are
lowered once, to midway between the two shallowest occupied traps. If no atom is missing the ramp is repeated deeper."""
import numpy as np,sys,os
here=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,here+'/..');sys.path.insert(0,here+'/../realizations/quantum')
from exact import wait
os.chdir(here+'/../realizations/quantum');from virtual import mix,alpha;os.chdir(here)
rng=np.random.default_rng(7)
def run(D,cycles,M=100,L=10,p=.97,R=np.log(10),jit=.02,eps=.001,h=.04):
    d=R/(M-1);mu=D.mean();occ={z:0 for z in range(L-1)};tau=[];im=n=dbl=wrong=0
    for t in range(-500,cycles):
        while len(occ)<L:
            z=int(rng.integers(M))
            if z not in occ:occ[z]=t
        zs=np.array(sorted(occ));lost=zs[rng.random(len(zs))<eps]
        if len(lost)==0:
            if rng.random()<min(1,p+L*eps):
                c=(zs[-1]+zs[-2])*d/2+mu;n+=1
                while True:
                    im+=1;out=zs[zs*d+D[rng.integers(len(D),size=len(zs))]+jit*rng.standard_normal(len(zs))>c]
                    if len(out):break
                    c-=h
                lost=out;dbl+=len(out)>1;wrong+=zs[-1] not in out
            else:lost=zs[[rng.integers(len(zs))]]
        for z in lost:
            b=occ.pop(int(z))
            if t>=0:tau.append(t-b+1)
    return np.array(tau),im/n,dbl/n,wrong/n
if __name__=='__main__':
    D,_=mix(.05,.2);s=np.hypot(D.std(),.02);print('sigma %.4f with 2%% jitter %.4f'%(D.std(),s))
    ideal=wait(100,10,.97,np.arange(1,100001))[0];F=np.cumsum(ideal)
    print('ideal P1 %.3f'%ideal[0])
    for name,kw in [('base',{}),('range 3',dict(R=np.log(3))),('range 5',dict(R=np.log(5))),('range 30',dict(R=np.log(30))),('eps 0',dict(eps=0)),('eps .003',dict(eps=.003)),('eps .01',dict(eps=.01)),('M=30',dict(M=30)),('M=300',dict(M=300))]:
        x,im,db,wr=run(D,200000,**kw);M=kw.get('M',100);P=ideal if M==100 else wait(M,10,.97,np.arange(1,100001))[0]
        n=len(x);c=np.array([(x<=k).mean() for k in range(1,300)]);ks=abs(c-np.cumsum(P)[:299]).max();R=kw.get('R',np.log(10))
        mid=((x>=3)&(x<=91)).mean()/P[2:91].sum()
        print(name,'Meff %.0f M/Meff %.2f | P1 %.3f (ideal %.3f) alpha %.2f mean %.2f KS %.3f ratio(3-91) %.2f images/ordered cycle %.2f double %.3f wrong %.3f'%(R/s,M*s/R,(x==1).mean(),P[0],alpha(x)[0],x.mean(),ks,mid,im,db,wr),flush=True)
        if name=='base':np.save('expt.npy',x)
    r=[];
    for k in range(40):
        x=run(D,6000)[0];r.append([(x==1).mean(),alpha(x)[0]])
    print('6000 cycles: P1 %.3f+-%.3f alpha %.2f+-%.2f'%tuple(q for a,b in zip(np.mean(r,0),np.std(r,0)) for q in (a,b)))
