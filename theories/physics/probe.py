import numpy as np,time
from exact import wait,occupation
for M,L,p in [(1000,100,.6),(1000,100,.9),(2000,100,.99),(400,200,.6)]:
    t0=time.time(); ts=np.unique(np.round(np.logspace(0,4.5,19)).astype(int))
    P,n,me=wait(M,L,p,ts); s=np.diff(np.log(P+1e-300))/np.diff(np.log(ts))
    print(M,L,p,'mean',me,'norm',n,'t',time.time()-t0); print('  ',' '.join('%d:%.2f'%a for a in zip(ts[1:],s)))
    nk=occupation(M,L,p); rho=L/M; eF=1-p*(1-rho)
    print('  eF',eF,'n0 pred',rho/eF,'n at .2,.5,.9,1.1 eF',[round(nk[min(M-1,int(f*eF*M))],4) for f in(.2,.5,.9,1.1)])
