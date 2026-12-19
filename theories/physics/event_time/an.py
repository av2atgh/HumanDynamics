import numpy as np,glob,sys;sys.path.insert(0,'..')
from exact import wait,occupation
from scipy.optimize import brentq
def alpha(g,P):
    a=np.linspace(.3,3,541);q=P/P.sum();m=q@np.log(g);return a[np.argmin([x*m+np.log((g**-x).sum()) for x in a])]
for f in sorted(glob.glob('ev_*.txt')):
    d=np.loadtxt(f,ndmin=2);n=d[:,1].sum();P=dict(zip(d[:,0].astype(int),d[:,1]/n));s=f[3:-4]
    g=np.arange(3,92);v=np.array([P.get(i,0) for i in g])
    print(s,'mean %.2f P1 %.3f'%(d[:,0]@d[:,1]/n,P[1]),open(f[:-3]+'log').read().strip(),'tauP',[round(t*P.get(t,0),4) for t in (2,5,10,20,30,60,90)],'alpha(3..91) %.2f'%alpha(g,v) if v.sum()>0 else '')
for W in (2,14):
    n=np.loadtxt(f'occ_{W}.txt')[:,1];lam=np.exp(-W*(1-np.arange(1000)/999));a=brentq(lambda x:(1/(1+lam/np.exp(x))).sum()-300,-60,20);fd=1/(1+lam/np.exp(a));print('FD W',W,'max diff %.3f'%abs(n-fd).max(),'n at j/M=.05,.3,.5:',n[50],n[300],n[500])
print('ideal queue effective alpha:')
for M,L,p in [(100,10,.97),(1000,10,.97),(1000,10,.99),(1000,10,.999),(1000,2,.999)]:
    g=np.arange(3,92);P=wait(M,L,p,g)[0];print(M,L,p,'alpha tau %.2f'%alpha(g,P),'alpha (tau-1) %.2f'%alpha(g-1.,P),'weight tau>=2 %.4f'%(1-wait(M,L,p,[1])[0][0]))
