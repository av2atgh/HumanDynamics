"""Simulated experiment, one image per cycle. The occupied traps are known from the previous image; all depths are
lowered once, to midway between the two shallowest occupied traps. If no atom is missing the ramp is repeated deeper."""
import numpy as np,sys,os
here=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,here+'/..');sys.path.insert(0,here+'/../realizations/quantum')
from exact import wait
os.chdir(here+'/../realizations/quantum');from virtual import mix,alpha;os.chdir(here)
rng=np.random.default_rng(7)
def run(D,cycles,M=100,L=10,p=.97,R=np.log(10),jit=.02,eps=.001,h=.02,k=None):
    d=R/(M-1);mu=D.mean();occ={z:0 for z in range(L-1)};tau=[];im=n=dbl=wrong=0
    for t in range(-500,cycles):
        while len(occ)<L:
            z=int(rng.integers(M))
            if z not in occ:occ[z]=t
        zs=np.array(sorted(occ));lost=zs[rng.random(len(zs))<eps]
        if len(lost)==0:
            if rng.random()<min(1,p+L*eps):
                c=(zs[-1]+zs[-2])*d/2+mu;n+=1
                if k is not None:c=max(c,zs[-1]*d+mu-k*np.hypot(D.std(),jit))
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
    from scipy.optimize import minimize_scalar
    D,_=mix(.05,.2);s=np.hypot(D.std(),.02);T=np.arange(1,100001)
    def peff(x,M):
        h=np.bincount(np.minimum(x,3000),minlength=3001)[1:]
        f=lambda p:-(h[:2999]@np.log(wait(M,10,p,np.arange(1,3000))[0]+1e-300))
        return minimize_scalar(f,bounds=(.5,.995),method='bounded',options=dict(xatol=1e-3)).x
    for name,kw in [('k=1',dict(k=1)),('k=0',dict(k=0)),('k=-1',dict(k=-1)),('k=0 R=ln5',dict(k=0,R=np.log(5))),('k=0 R=ln30',dict(k=0,R=np.log(30)))]:
        x,im,db,wr=run(D,100000,**kw);p=peff(x,100);P=wait(100,10,p,np.arange(1,300))[0];c=np.array([(x<=j).mean() for j in range(1,300)])
        I=wait(100,10,.97,np.arange(1,300))[0]
        print(name,'P1 %.3f mean %.2f KS ideal %.3f p_eff %.3f KS(p_eff) %.3f ramps/cycle %.2f double %.3f wrong %.3f alpha %.2f'%((x==1).mean(),x.mean(),abs(c-np.cumsum(I)).max(),p,abs(c-np.cumsum(P)).max(),im,db,wr,alpha(x)[0]),flush=True)
        if name=='k=0':np.save('expt_k0.npy',x)
