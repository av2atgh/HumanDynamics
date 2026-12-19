"""1D quantum dynamics along the tilt with fluctuating depth U(1+eps(t)); white relative-intensity noise of
one-sided density S (1/Hz) up to 50 kHz, plus position noise. Split-operator, many realizations at once."""
import numpy as np,sys
hb=1.054571817e-34;kB=1.380649e-23;muB=9.274e-24;m=1.44316e-25;W=.8e-6;F=3*muB;Uc=F*W*np.exp(.5)/2
N=160;x=np.linspace(-1.7*W,3.6*W,N,endpoint=False);dx=x[1]-x[0];kx=2*np.pi*np.fft.fftfreq(N,dx);g=np.exp(-2*x*x/W**2);xa=2.1*W
cap=np.where(x>xa,((x-xa)/(x[-1]-xa))**2,0)*1.5*F*W
def run(S,Sx,speed=10.,R=48,dt=5e-6,l0=1.3,l1=-.3,seed=0):
    rng=np.random.default_rng(seed);U=Uc*np.exp(l0)
    T=np.fft.ifft(np.diag(hb**2*kx**2/(2*m))@np.fft.fft(np.eye(N),axis=0),axis=0).real
    e,v=np.linalg.eigh(T+np.diag(np.where(x<1.3*W,-U*g-F*x,5*U)));psi=np.tile(v[:,0].astype(complex),(R,1))
    n=int((l0-l1)/speed/dt);K=np.exp(-1j*hb*kx**2/(2*m)*dt);P=[]
    hold=2 # noise held 10 us -> Nyquist 50 kHz
    for i in range(n):
        if i%hold==0: eps=rng.standard_normal((R,1))*np.sqrt(S/(2*hold*dt)); xi=rng.standard_normal((R,1))*np.sqrt(Sx/(2*hold*dt))
        l=l0-speed*dt*(i+.5);Ut=Uc*np.exp(l)*(1+eps)
        V=-Ut*(np.exp(-2*(x-xi)**2/W**2) if Sx else g)-F*x;h=np.exp(-.5j*V*dt/hb-.5*cap*dt/hb)
        psi=h*np.fft.ifft(K*np.fft.fft(h*psi,axis=1),axis=1)
        if i%40==39:P.append((l,(abs(psi)**2).sum(1).mean()))
    P=np.array(P);d=-np.diff(np.concatenate([[1],P[:,1]]));mu=d@P[:,0]/d.sum();return mu,np.sqrt(d@(P[:,0]-mu)**2/d.sum())
for S,Sx in [(0,0),(1e-10,0),(1e-9,0),(1e-8,0),(1e-7,0),(0,1e-24),(0,1e-22),(0,1e-20)]:
    print('S=%g /Hz (%s dBc/Hz) Sx=%g m2/Hz mean %.4f sd %.4f'%((S,'%.0f'%(10*np.log10(S)) if S else '-inf',Sx)+run(S,Sx,R=48 if S or Sx else 1)),flush=True)
print('dt/2 check mean %.4f sd %.4f'%run(0,0,R=1,dt=2.5e-6)); print('speed 100: %.4f %.4f'%run(0,0,R=1,speed=100.))
# parametric heating during the fast part of the ramp and at holding depth
for d in (-120,-110,-100):
    S=10**(d/10);w=lambda U:2*np.sqrt(U/m)/W/(2*np.pi);U0=kB*1e-3
    r=np.pi**2*w(U0)**2*S;print('RIN %d dBc/Hz: energy e-fold rate at 1 mK %.3g /s (nu_r=%.0f kHz)'%(d,r,w(U0)/1e3))
