import numpy as np
from trap import *
print('B. 6Li in one trap: depth U*_n at which level n is spilled')
for w,B in [(1.8e-6,.189),(1.8e-6,.4),(1.0e-6,.189)]:
    m=mass['Li6'];F=muB*B;Uc=Ucrit(F,w)
    r=[escape(n,0,0,m,w,1.064e-6,F,10.,Uc,pts=400,lo=-.5,hi=3.4) for n in range(9 if w>1.5e-6 else 4)]
    mu=np.array([a[0] for a in r]);sd=np.array([a[1] for a in r])
    print('w=%.1f B=%.3g T/m Uc/kB=%.3f uK'%(w*1e6,B,Uc/kB*1e6)); print('  ln U*/Uc',mu.round(3)); print('  sd      ',sd.round(4)); print('  gap/sd  ',(np.diff(mu)/np.hypot(sd[1:],sd[:-1])).round(1))
    # best hold-time spill: level n+1 out, n kept, 20 ms hold
    Us=Uc*np.exp(np.linspace(-.3,3.3,500))
    f=[]
    for n in range(8 if w>1.5e-6 else 2):
        a=np.array([rate(U,n,0,0,m,w,1.064e-6,F,2000) for U in Us[::2]]);b=np.array([rate(U,n+1,0,0,m,w,1.064e-6,F,2000) for U in Us[::2]])
        f.append((np.exp(-a*.02)*(1-np.exp(-b*.02))).max())
    print('  best spill fidelity n+1 out / n kept',np.round(f,4))
