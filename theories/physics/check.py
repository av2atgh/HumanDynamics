import numpy as np, subprocess
from exact import *
ts=[1,2,3,5,10,30,100]
for M,L,p in [(20,2,.9),(20,5,.9),(50,10,.99),(30,25,.95)]:
    P,n,me=wait(M,L,p,ts)
    mc=subprocess.run(['./mc',str(M),str(L),str(p),'40000000']+[str(t) for t in ts],capture_output=True,text=True).stdout.split()[1::2]
    print(M,L,p,'norm %.8f mean %.6f'%(n,me)); print(' exact',' '.join('%.4e'%x for x in P)); print(' mc   ',' '.join(mc))
    if L==2:
        c,r=L2(M,p,ts); print(' closed',' '.join('%.4e'%x for x in c),'occ err',abs(r-occupation(M,2,p)).max())
    print(' occ sum',occupation(M,L,p).sum())
print('tau*P/[(1-p)(L-1)/L], and local slope')
ts=np.unique(np.round(np.logspace(0,6,25)).astype(int))
for M,L,p in [(1000,2,.9999),(1000,10,.9999),(100,10,.9999),(100,10,.999999),(1000,10,.99),(1000,10,.9),(1000,30,.9),(1000,10,.5)]:
    P,n,me=wait(M,L,p,ts); print(M,L,p,'m',M-L+1,'L/(1-p) %.3g'%(L/(1-p)),'mean %.4f'%me)
    a=(1-p)*(L-1)/L
    for t,x in zip(ts,P): print('   %d:%.3g'%(t,t*x/a),end='')
    print()
