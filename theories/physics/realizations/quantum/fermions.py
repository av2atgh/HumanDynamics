"""N spin-polarized 6Li atoms in one tilted trap: exact many-body dynamics of identical non-interacting fermions.
Orbitals evolve by the 1D TDSE; number statistics from det[1+(z-1)M], M_ij=<phi_i|inside|phi_j>."""
import numpy as np
hb=1.054571817e-34;muB=9.274e-24;m=9.98834e-27;W=1.8e-6;F=.189*muB;Uc=F*W*np.exp(.5)/2
Nx=256;x=np.linspace(-2.6*W,4.6*W,Nx,endpoint=False);dx=x[1]-x[0];kx=2*np.pi*np.fft.fftfreq(Nx,dx);g=np.exp(-2*x*x/W**2);xa=2.6*W
cap=np.where(x>xa,((x-xa)/(x[-1]-xa))**2,0)*1.5*F*W
T=np.fft.ifft(np.diag(hb**2*kx**2/(2*m))@np.fft.fft(np.eye(Nx),axis=0),axis=0).real
def eig(U,n):
    xb=x[(x>.3*W)&(x<2.6*W)];b=xb[np.argmax(-U*np.exp(-2*xb**2/W**2)-F*xb)]
    e,v=np.linalg.eigh(T+np.diag(np.where(x<b,-U*g-F*x,3*U)));return v[:,:n].T.astype(complex)
def counts(M):
    n=len(M);z=np.exp(2j*np.pi*np.arange(n+1)/(n+1));d=np.array([np.linalg.det(np.eye(n)+(q-1)*M) for q in z]);return (np.fft.fft(d)/(n+1)).real
def run(sets,speed,l0=3.2,l1=.6,dt=5e-6,nm=8):
    psi=eig(Uc*np.exp(l0),nm);K=np.exp(-1j*hb*kx**2/(2*m)*dt);best={s:(0,0,0) for s in sets};n=int((l0-l1)/speed/dt)
    for i in range(n):
        l=l0-speed*dt*(i+.5);h=np.exp(-.5j*(-Uc*np.exp(l)*g-F*x)*dt/hb-.5*cap*dt/hb)
        psi=h*np.fft.ifft(K*np.fft.fft(h*psi,axis=1),axis=1)
        if i%200==0:
            M=psi.conj()@psi.T
            for s in sets:
                A=M[np.ix_(s,s)];c=counts(A)[len(s)-1]
                # highest gone and all others present (inclusion-exclusion for the determinantal state)
                lo=M[np.ix_(s[:-1],s[:-1])];q=(np.linalg.det(lo)-np.linalg.det(A)).real
                if q>best[s][0]:best[s]=(q,c,l)
    return best
sets=[(0,),(0,1),(0,1,2),(0,1,2,3),(0,1,2,3,4),(0,1,2,3,4,5),(0,1,2,5),(0,2),(1,3)]
for sp in (10.,30.,100.):
    print('speed',sp)
    for s,b in run(sets,sp).items():print('  occupied',s,'max P(highest out, others in) %.5f  P(exactly one out) %.5f at lnU/Uc %.3f'%b,flush=True)
