"""one level driven through the Fermi energy of a lead: exact unitary evolution (discretized lead) vs rate equation."""
import numpy as np
STEP=.03
def f(e):return 1/(1+np.exp(np.clip(e,-500,500)))   # energies in k_BT, hbar=1
def exact(Gam,r,L=20.,N=None):  # r=v/Gam in kT ; E from -12 to 12
    D=25.;N=N or int(max(500,1.3*24/(r*Gam)*2*D/(2*np.pi)));ek=np.linspace(-D,D,N);de=ek[1]-ek[0];V=np.sqrt(Gam*de/2/np.pi)
    v=r*Gam;t1=24/v;steps=int(t1/STEP);dt=t1/steps
    # correlation-matrix evolution via orbitals weighted by occupations
    H=np.diag(np.concatenate([[0.],ek]));H[0,1:]=H[1:,0]=V
    n0=np.concatenate([[1.],f(ek)]);a=np.zeros(N+1,complex);a[0]=1   # Heisenberg: backward row <d|U(t,0)
    out=[];E_end=np.linspace(-4,8,13)
    ph=np.exp(-1j*ek*dt/2)
    for Ee in E_end:
        a[:]=0;a[0]=1;n=int(round((Ee+12)/v/dt));sV=V*np.sqrt(N)
        c,s=np.cos(sV*dt),np.sin(sV*dt)
        for i in range(n):
            E=Ee-v*dt*(i+.5);p0=np.exp(-.5j*E*dt);a[0]*=p0;a[1:]*=ph
            b=a[1:].sum()/np.sqrt(N);d=a[0];a[0]=c*d-1j*s*b;a[1:]+=((c-1)*b-1j*s*d)/np.sqrt(N)
            a[0]*=p0;a[1:]*=ph
        out.append((abs(a)**2)@n0)
    return E_end,np.array(out)
def rate(r,Ee):
    e=np.linspace(-12,Ee[-1],40001);de=e[1]-e[0];n=np.empty(len(e));n[0]=1;d=np.exp(-de/r)
    for i in range(1,len(e)):n[i]=f(e[i]-de/2)+(n[i-1]-f(e[i]-de/2))*d
    return np.interp(Ee,e,n)
for G in (1.,.5,.2,.1,.05):
    STEP=.03;Ee,n=exact(G,1.);STEP=.015;n2=exact(G,1.)[1] if G>.15 else n;print('step error %.1e'%abs(n-n2).max(),'hbar Gamma/kT=%g  max |n_exact-n_rate| = %.4f'%(G,abs(n-rate(1.,Ee)).max()),flush=True)
