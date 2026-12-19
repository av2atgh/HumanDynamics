import numpy as np,subprocess
from expt2 import run,mix,alpha
D,_=mix(.05,.2);r=[]
for i in range(24):
    x=run(D,6000,k=0)[0];r.append([(x==1).mean(),alpha(x)[0],x.mean()])
print('6000 cycles, k=0: P1, alpha, mean',np.mean(r,0).round(3),np.std(r,0).round(3))
e=np.array([1,2,3,5,8,13,22,36,60,100,170,300,10**9]);q=np.histogram(np.load('expt_k0.npy'),e)[0]+.5;q=q/q.sum()
for W in (10,12,14,16,18,20,25):
    d=np.array([l.split() for l in subprocess.run(['./event','100','10',str(W),'20000000','0'],capture_output=True,text=True).stdout.split('\n') if l],float)
    P=np.histogram(d[:,0],e,weights=d[:,1])[0]+.5;P/=P.sum();k=(q*np.log(q/P)).sum();print('W',W,'KL %.4f events for dlogL=10: %.0f'%(k,10/k))
    if W==16:np.savetxt('ev_100_10_16.txt',d,fmt='%d')
