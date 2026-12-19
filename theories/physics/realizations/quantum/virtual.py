"""Virtual experiment: tweezer array with quantum escape distributions (3D TDSE, Rb, 3 T/m, 30 e-folds/s)."""
import numpy as np,sys
sys.path.insert(0,'../..');from exact import wait
rng=np.random.default_rng(5)
A=np.load('q3d_Rb87_3_30_10_.npy');B=np.load('q3d_Rb87_3_30_10_1-1.npy');C=np.load('q3d_Rb87_3_30_10_-11.npy')
# (nx,ny,na) -> survival curve. x-excited state is the 4th even state; tower in na from sectors
cur={(0,0,0):A[:,[0,1]],(0,0,2):A[:,[0,2]],(0,0,4):A[:,[0,3]],(1,0,0):A[:,[0,4]],(0,0,1):B[:,[0,1]],(0,0,3):B[:,[0,2]],(0,1,0):C[:,[0,1]],(0,1,2):C[:,[0,2]]}
def mix(nr,na):
    W={k:(nr/(1+nr))**(k[0]+k[1])*(na/(1+na))**k[2] for k in cur};s=sum(W.values())
    xs=[];
    for k,w in W.items():
        l,P=cur[k].T;cdf=1-P;n=int(round(200000*w/s));xs.append(np.interp(rng.random(n),cdf,l))
    return np.concatenate(xs),sum(W.values())/((1+nr)**2*(1+na))
def experiment(D,cycles,M=100,L=10,p=.97,R=np.log(10),jit=.02,eps=.001,h=.045,Pi=None):
    d=R/(M-1);mu=D.mean();sg=np.hypot(D.std(),jit);occ={z:0 for z in range(L-1)};tau=[];im=0;n=0;dbl=0;tr=[]
    draw=lambda k:D[rng.integers(len(D),size=k)]+jit*rng.standard_normal(k)
    for t in range(-500,cycles):
        while len(occ)<L:
            z=int(rng.integers(M))
            if z not in occ: occ[z]=t
        zs=np.array(sorted(occ));lost=zs[rng.random(len(zs))<eps]
        if len(lost)==0:
            if rng.random()<max(0,1-(1-p-L*eps)): # ordered removal
                c=zs[-1]*d+mu+2*sg
                while True:
                    c-=h;n+=1;out=zs[zs*d+draw(len(zs))>c]
                    if len(out):break
                lost=out;dbl+=len(out)>1;im+=1
            else: lost=zs[[rng.integers(len(zs))]]
        for z in lost:
            b=occ.pop(int(z))
            if t>=0: tau.append(t-b+1)
    return np.array(tau),n/max(im,1),dbl/max(im,1)
def alpha(t,lo=3,hi=91):
    t=t[(t>=lo)&(t<=hi)];g=np.arange(lo,hi+1);a=np.linspace(.5,3,501);m=np.log(t).mean();return a[np.argmin([x*m+np.log((g**-x).sum()) for x in a])],len(t)
if __name__=='__main__':
    for nr,na in [(0,0),(.05,.2),(.1,.5)]:
        D,w=mix(nr,na);print('nbar',nr,na,'weight %.3f sigma %.4f M_eff(jit 2%%) %.0f'%(w,D.std(),np.log(10)/np.hypot(D.std(),.02)))
    g=np.arange(1,92);P=wait(100,10,.97,g)[0];
    def ideal_alpha():
        a=np.linspace(.5,3,501);q=P[2:]/P[2:].sum();l=np.log(g[2:]);return a[np.argmin([x*(q@l)+np.log((g[2:]**-x).sum()) for x in a])]
    print('ideal: P1 %.4f P2 %.4f alpha %.2f'%(P[0],P[1],ideal_alpha()))
    for nr,na,jit in [(0,0,0.),(.05,.2,.02),(.1,.5,.05)]:
        D,_=mix(nr,na);r=[];
        for k in range(40):
            t,im,db=experiment(D,6000,jit=jit);a,nn=alpha(t);r.append((np.mean(t==1),t.mean(),a,nn,im,db))
        r=np.array(r);print('nbar',nr,na,'jitter',jit,'| P1 %.3f+-%.3f  <tau> %.2f+-%.2f  alpha %.2f+-%.2f  events %.0f images/cycle %.2f double %.3f'%(*[q for i in range(3) for q in (r[:,i].mean(),r[:,i].std())],*r[:,3:].mean(0)),flush=True)
        np.save('virt_%g_%g_%g.npy'%(nr,na,jit),experiment(D,200000,jit=jit)[0])
