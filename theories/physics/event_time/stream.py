"""Simulated experiment loaded by a dilute stream. Each cycle: the stream is open until an arrival is detected, then closed.
Extra atoms arrive before it closes, Poisson with mean x. An atom that lands in an occupied trap is expelled with its partner.
Each atom is lost to the background gas with probability eps per cycle. While the array holds L atoms or more, all depths are
lowered together (release depths from the 3D quantum dynamics, 2% depth fluctuations) until an atom is missing."""
import numpy as np,subprocess,sys
from expt2 import mix,alpha,wait
def run(D,T,M=1000,L=10,R=np.log(10),jit=.02,eps=.003,x=.05,h=.02,seed=1):
    rng=np.random.default_rng(seed);d=R/(M-1);mu=D.mean();sg=np.hypot(D.std(),jit);occ={};tau=[];im=n=dbl=0
    for t in range(-1000,T):
        for z in [z for z in occ if rng.random()<eps]:
            b=occ.pop(z)
            if t>=0:tau.append(t-b)
        for _ in range(1+rng.poisson(x)):
            z=int(rng.integers(M))
            if z in occ:
                b=occ.pop(z)
                if t>=0:tau.append(t-b+1)
            else:occ[z]=t
        while len(occ)>=L:
            zs=np.array(sorted(occ));c=max((zs[-1]+zs[-2])*d/2+mu,zs[-1]*d+mu);n+=1
            while True:
                im+=1;out=zs[zs*d+D[rng.integers(len(D),size=len(zs))]+jit*rng.standard_normal(len(zs))>c]
                if len(out):break
                c-=h
            dbl+=len(out)>1
            for z in out:
                b=occ.pop(int(z))
                if t>=0:tau.append(t-b+1)
    tau=np.array(tau);return tau[tau>0],im/n,dbl/n
T_=np.arange(1,600)
def fit(x,M=1000,grid=None):
    h=np.bincount(np.minimum(x,600),minlength=601)[1:];best=None;res=[]
    for p in grid:
        P=wait(M,10,p,T_)[0];l=h[:599]@np.log(P)+h[599]*np.log(max(1-P.sum(),1e-12));res.append((l,p,P))
    l,p,P=max(res,key=lambda r:r[0]);c=np.array([(x<=j).mean() for j in T_]);return p,abs(c-np.cumsum(P)).max(),P
if __name__=='__main__':
    D,_=mix(.05,.2)
    x,im,db=run(D,100000);np.save('expt_stream.npy',x)
    print('base P1 %.3f mean %.2f alpha %.2f ramps %.2f double %.3f tail>500 %.4f'%((x==1).mean(),x.mean(),alpha(x)[0],im,db,(x>500).mean()),flush=True)
    r=np.array([[(y==1).mean(),alpha(y)[0]] for y in (run(D,6000,seed=100+i)[0] for i in range(24))]);print('6000 cycles',r.mean(0).round(3),r.std(0).round(3),flush=True)
    for R in (5,30):
        y=run(D,50000,R=np.log(R))[0];np.save(f'stream_R{R}.npy',y);print('ratio',R,'P1 %.3f'%(y==1).mean(),flush=True)
    import time;t0=time.time();p,k,P=fit(x,grid=np.arange(.90,.9651,.005));print('p_eff %.3f KS %.4f alpha(fit) %.2f'%(p,k,0),time.time()-t0,flush=True)
    for R in (5,30):
        p,k,_=fit(np.load(f'stream_R{R}.npy'),grid=np.arange(.89,.9651,.005));print('ratio',R,'p_eff %.3f KS %.4f'%(p,k),flush=True)
    e=np.array([1,2,3,5,8,13,22,36,60,100,170,300,10**9]);h=np.histogram(x,e)[0]+.5;h=h/h.sum()
    for W in (10,12,14,16,18,20,25):
        d=np.array([l.split() for l in subprocess.run(['./event','1000','10',str(W),'20000000','0'],capture_output=True,text=True).stdout.split('\n') if l],float)
        Q=np.histogram(d[:,0],e,weights=d[:,1])[0]+.5;Q/=Q.sum();np.savetxt(f'ev_s_{W}.txt',d,fmt='%d');print('W',W,'events for dlogL=10: %.0f'%(10/(h*np.log(h/Q)).sum()),flush=True)
    g=np.arange(3,92)
    for p in (.96,):
        P=wait(1000,10,p,np.arange(1,92))[0];a=np.linspace(.5,3,501);q=P[2:]/P[2:].sum();print('exact p',p,'P1 %.3f alpha %.2f'%(P[0],a[np.argmin([s*(q@np.log(g))+np.log((g**-s).sum()) for s in a])]))
