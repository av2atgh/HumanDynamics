"""Final runs: random removal by background-gas loss only, 0.003 per atom and cycle."""
import numpy as np,subprocess
from expt2 import run,mix,alpha
from loss_fit import peff,ks
D,_=mix(.05,.2);kw=dict(p=1.,eps=.003,k=0)
x,im,db,wr=run(D,100000,**kw);np.save('expt_loss.npy',x);q=peff(x)
print('base P1 %.3f mean %.2f alpha %.2f p_eff %.3f KS %.3f ramps %.2f double %.3f'%((x==1).mean(),x.mean(),alpha(x)[0],q,ks(x,q),im,db),flush=True)
print('tail fraction >500 %.4f'%(x>500).mean())
r=[]
for i in range(24):
    y=run(D,6000,**kw)[0];r.append([(y==1).mean(),alpha(y)[0]])
print('6000 cycles P1, alpha',np.mean(r,0).round(3),np.std(r,0).round(3),flush=True)
for R in (5,30):
    y=run(D,50000,R=np.log(R),**kw)[0];print('ratio',R,'p_eff %.3f'%peff(y),flush=True)
e=np.array([1,2,3,5,8,13,22,36,60,100,170,300,10**9]);h=np.histogram(x,e)[0]+.5;h=h/h.sum()
for W in (12,14,16,18,20):
    d=np.array([l.split() for l in subprocess.run(['./event','100','10',str(W),'20000000','0'],capture_output=True,text=True).stdout.split('\n') if l],float)
    P=np.histogram(d[:,0],e,weights=d[:,1])[0]+.5;P/=P.sum();print('W',W,'events for dlogL=10: %.0f'%(10/(h*np.log(h/P)).sum()),flush=True)
