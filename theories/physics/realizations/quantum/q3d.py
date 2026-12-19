"""Full 3D time-dependent Schroedinger equation for one atom in a Gaussian-beam tweezer plus uniform force.
V=-U exp(-2(x^2+y^2)/W^2)/(1+z^2/zR^2)-F x, W^2=W0^2(1+z^2/zR^2); lnU lowered at constant speed.
x: 8th-order finite differences + absorbing potential; y,z: Gauss-Hermite DVR. Crank-Nicolson."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl, sys, time
hb=1.054571817e-34;kB=1.380649e-23;muB=9.274e-24
mass=dict(Rb87=1.44316e-25,Li6=9.98834e-27,Cs133=2.20695e-25)
def ghdvr(n,a):
    X=np.diag(np.sqrt(np.arange(1,n)/2),1);X=X+X.T;x,C=np.linalg.eigh(X);C=C*np.sign(C[0])  # fixed signs: |y_i> -> |-y_i> under parity
    # kinetic p^2/2 in HO basis (units hbar^2/(m a^2))
    k=np.arange(n);T=np.diag((2*k+1)/4.)-np.diag(np.sqrt((k[:-2]+1.)*(k[:-2]+2))/4,2)-np.diag(np.sqrt((k[:-2]+1.)*(k[:-2]+2))/4,-2)
    return x*a,C.T@T@C
def sector(n,a,par):
    """DVR restricted to parity par=+1/-1: V is even, hence diagonal in (|y>+par|-y>)/sqrt2"""
    x,T=ghdvr(n,a);h=n//2;i=np.arange(h+1,n) if n%2 else np.arange(h,n);R=np.zeros((n,len(i)))
    for j,q in enumerate(i):R[q,j]=1/np.sqrt(2);R[n-1-q,j]=par/np.sqrt(2)
    X=x[i]
    if n%2 and par>0:
        R=np.hstack([np.eye(n)[:,[h]],R]);X=np.concatenate([[0.],X])
    return X,R.T@T@R
class Trap:
    def __init__(s,atom,W0,lam,F,nx=112,ny=9,nz=11,xr=(-1.7,3.6),py=1,pz=1):
        m=mass[atom];s.m=m;s.Uc=F*W0*np.exp(.5)/2;U=1.6*s.Uc
        zR=np.pi*W0**2/lam;wr=2*np.sqrt(U/m)/W0;wa=np.sqrt(2*U/m)/zR;s.wr=wr;s.wa=wa
        s.x=np.linspace(xr[0]*W0,xr[1]*W0,nx);dx=s.x[1]-s.x[0]
        c=[-205/72,8/5,-1/5,8/315,-1/560]
        Tx=sp.diags([c[abs(k)]*np.ones(nx-abs(k)) for k in range(-4,5)],range(-4,5))*(-hb**2/(2*m*dx*dx))
        y,Ty=sector(ny,np.sqrt(hb/(m*wr)),py);z,Tz=sector(nz,np.sqrt(hb/(m*wa)),pz);ny=len(y);nz=len(z);s.y=y/np.sqrt(hb/(m*wr));s.z=z/np.sqrt(hb/(m*wa))
        Ty=Ty*hb*wr;Tz=Tz*hb*wa
        I=sp.identity
        s.T=sp.kron(Tx,I(ny*nz))+sp.kron(I(nx),sp.kron(Ty,I(nz)))+sp.kron(I(nx*ny),Tz)
        X,Y,Z=np.meshgrid(s.x,y,z,indexing='ij');q=1+Z**2/zR**2
        s.g=(np.exp(-2*(X**2+Y**2)/(W0**2*q))/q).ravel();s.lin=(-F*X).ravel()
        xa=2.1*W0;s.cap=(np.where(X>xa,((X-xa)/(s.x[-1]-xa))**2,0)*1.5*F*W0).ravel()
        s.inside=(X<xa).ravel()
    def H(s,U,cap=True): return (s.T+sp.diags(-U*s.g+s.lin-(1j*s.cap if cap else 0))).tocsc()
    def bound(s,U,k):
        wall=sp.diags(np.where(s.inside,0,0)); i=s.x[np.newaxis]
        # bound-like states: shift-invert just above the bottom
        Vmin=(-U*s.g+s.lin)[np.repeat(s.x,len(s.g)//len(s.x))<1.0*s.x[-1]/3.6].min()
        e,v=sl.eigs(s.H(U),k=k,sigma=Vmin+.5*hb*s.wr*np.sqrt(U/(1.6*s.Uc)),which='LM')
        o=np.argsort(e.real);return e[o],v[:,o]
def labels(tr,e,v):
    """<x>,<y^2>,<z^2> type information through node expectation is not needed: states are listed by energy"""
    return e
def ramp(tr,psi,l0,l1,speed,dt,every,E0):
    n=int(round((l0-l1)/speed/dt));psi=psi.astype(complex);out=[];lu=None
    Id=sp.identity(len(tr.g),format='csc')
    for i in range(n):
        if i%every==0:
            U=tr.Uc*np.exp(l0-speed*dt*(i+every/2));A=(tr.H(U))
            # energy reference follows the first state
            p=psi[:,0];nn=np.vdot(p,p).real
            if nn>1e-3: E0=np.vdot(p,A@p).real/nn
            K=(A-E0*Id)*(.5j*dt/hb);lu=sl.splu((Id+K).tocsc(),permc_spec='NATURAL',diag_pivot_thresh=0.1);B=(Id-K).tocsr()
        psi=lu.solve(B@psi)
        if i%every==every-1: out.append((l0-speed*dt*(i+1),)+tuple((abs(psi)**2).sum(0)))
    return np.array(out)
def stats(l,P):
    P=np.concatenate([[1],P]);d=-np.diff(P);left=P[-1];c=l;mu=(d@c)/d.sum();return mu,np.sqrt(d@(c-mu)**2/d.sum()),left
if __name__=='__main__':
    atom,B,speed,k=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]);dt=float(sys.argv[5])*1e-6 if len(sys.argv)>5 else 1e-5
    kw=eval('dict(%s)'%sys.argv[6]) if len(sys.argv)>6 else {}
    t0=time.time();tr=Trap(atom,.8e-6,.85e-6,muB*B,**kw);l0=1.3 if atom!='Li6' and B>.5 else 2.2
    e,v=tr.bound(tr.Uc*np.exp(l0),k);v=v/np.sqrt((abs(v)**2).sum(0))
    print('#',sys.argv[1:],'Uc/kB uK %.3f'%(tr.Uc/kB*1e6),'E-E0 (kHz)',((e.real-e.real[0])/hb/2/np.pi/1e3).round(2),'ImE/hb',(e.imag/hb).round(3),flush=True)
    o=ramp(tr,v,l0,-.25,speed,dt,10,e[0].real)
    for j in range(k): print('state',j,'mean lnU*/Uc %.4f sd %.4f left %.1e'%stats(o[:,0],o[:,j+1]))
    nx=len(tr.x);q=(abs(v)**2).reshape(nx,len(tr.y),len(tr.z),k);print('2<y2>,2<z2>:',(2*np.einsum('abcd,b->d',q,tr.y**2)).round(1),(2*np.einsum('abcd,c->d',q,tr.z**2)).round(1),'2<E-like> x rms um',np.sqrt(np.einsum('abcd,a->d',q,tr.x**2)-np.einsum('abcd,a->d',q,tr.x)**2).round(9)*1e6)
    np.save('q3d_%s_%g_%g_%g_%s.npy'%(atom,B,speed,dt*1e6,''.join(map(str,kw.values()))),o);print('time',time.time()-t0)
