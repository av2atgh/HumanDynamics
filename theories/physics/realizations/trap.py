"""WKB escape from a tilted optical tweezer during an adiabatic lowering of the depth.
V(x) = -U g + [(ny+1/2) hw_r + (na+1/2) hw_a] sqrt(g) - F x,  g=exp(-2x^2/w^2). Escape depends on the
instantaneous U only, so a ramp at constant d lnU/dt gives a distribution of ln U* common to all sites."""
import numpy as np
hb=1.054571817e-34; kB=1.380649e-23; muB=9.274e-24; G=9.80665
mass=dict(Li6=9.98834e-27,Rb87=1.44316e-25,Cs133=2.20695e-25)
def rate(U,n,ny,na,m,w,lam,F,N=4000):
    wr=2*np.sqrt(U/m)/w; zR=np.pi*w*w/lam; wa=np.sqrt(2*U/m)/zR
    x=np.linspace(-2.5*w,4*w,N); g=np.exp(-2*x*x/w**2)
    V=-U*g+hb*((ny+.5)*wr+(na+.5)*wa)*np.sqrt(g)-F*x; dx=x[1]-x[0]
    d=np.diff(V); mn=np.where((d[:-1]<0)&(d[1:]>=0))[0]; mx=np.where((d[:-1]>0)&(d[1:]<=0))[0]
    f0=wr/(2*np.pi)
    if len(mn)==0 or len(mx)==0: return f0
    i0=mn[0]+1; mx=mx[mx>i0]
    if len(mx)==0: return f0
    ib=mx[0]+1; a=V[:ib+1]; Vm,Vb=V[i0],V[ib]
    act=lambda E: np.sqrt(2*m*np.clip(E-a,0,None)).sum()*dx
    J=(n+.5)*np.pi*hb
    if act(Vb)<=J: return f0
    lo,hi=Vm,Vb
    for _ in range(45):
        mid=(lo+hi)/2
        if act(mid)<J: lo=mid
        else: hi=mid
    E=(lo+hi)/2; right=V[ib:]; k=np.argmax(right<E) if (right<E).any() else len(right)
    S=(np.sqrt(2*m*np.clip(V[i0:ib+k]-E,0,None)).sum())*dx/hb
    k0=np.sqrt(2*m*np.clip(E-a,1e-40,None)); per=2*m*(dx/k0)[a<E].sum()
    return (1/per)/(1+np.exp(2*S))
def escape(n,ny,na,m,w,lam,F,speed,Uc,pts=260,lo=-.4,hi=2.2):
    """mean, sd of ln(U*/Uc) when ln U decreases at 'speed' (1/s)"""
    l=np.linspace(hi,lo,pts); r=np.array([rate(Uc*np.exp(y),n,ny,na,m,w,lam,F) for y in l])
    H=np.concatenate([[0],np.cumsum((r[1:]+r[:-1])/2*np.abs(np.diff(l)))])/speed
    P=-np.diff(np.exp(-H)); c=(l[1:]+l[:-1])/2; P=P/P.sum(); mu=P@c
    return mu,np.sqrt(P@(c-mu)**2)
def Ucrit(F,w): return F*w*np.exp(.5)/2     # classical: max trapping force 2U/(w sqrt e) = F
