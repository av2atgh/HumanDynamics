"""Random removal by one-body loss only. Each atom is lost with probability eps=1-exp(-T_c/T_vac) per cycle; if an image
shows a loss the depths are not lowered. p=1-(1-p)-L*eps in run() vanishes for p+L*eps>=1, so the operator removes nothing."""
import numpy as np
from expt2 import run,mix,alpha,wait
from scipy.optimize import minimize_scalar
D,_=mix(.05,.2);ideal=np.zeros(4)+D.mean()
def peff(x,M=100,L=10):
    h=np.bincount(np.minimum(x,1500),minlength=1501)[1:1500];t=np.arange(1,1500)
    return minimize_scalar(lambda p:-(h@np.log(wait(M,L,p,t)[0]+1e-300)),bounds=(.8,.999),method='bounded',options=dict(xatol=1e-3)).x
for name,DD,jit,eps,k,p in [('perfect release, loss .003',ideal,0.,.003,None,1.),('perfect release, loss .01',ideal,0.,.01,None,1.),
        ('real release, operator (loss .001)',D,.02,.001,0,.97),('real release, loss .003 only',D,.02,.003,0,1.),('real release, loss .001 only',D,.02,.001,0,1.)]:
    x,im,db,wr=run(DD,60000,p=p,jit=jit,eps=eps,k=k);q=peff(x);t=np.arange(1,300);c=np.array([(x<=j).mean() for j in t])
    print(name,'| target p %.3f'%(1-10*eps if p==1 else p),'P1 %.3f mean %.2f alpha %.2f p_eff %.3f KS %.3f'%((x==1).mean(),x.mean(),alpha(x)[0],q,abs(c-np.cumsum(wait(100,10,q,t)[0])).max()),flush=True)
