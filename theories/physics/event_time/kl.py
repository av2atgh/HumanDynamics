# independent escape in event time vs the simulated queue, M=100 L=10: closest W/kT
import numpy as np,subprocess
e=np.array([1,2,3,5,8,13,22,36,60,100,170,300,10**9]);q=np.histogram(np.load('expt.npy'),e)[0]+.5;q=q/q.sum()
for W in (2,4,7,10,14,20,25,30,40,60):
    r=subprocess.run(['./event','100','10',str(W),'10000000','0'],capture_output=True,text=True);d=np.array([l.split() for l in r.stdout.split('\n') if l],float)
    P=np.histogram(d[:,0],e,weights=d[:,1])[0]+.5;P/=P.sum();g=(d[:,0]>=3)&(d[:,0]<=91);lam=np.linspace(.3,3,541);k=np.arange(3,92.);w=d[g,1]/d[g,1].sum();a=lam[np.argmin([x*(w@np.log(d[g,0]))+np.log((k**-x).sum()) for x in lam])]
    print('W/kT',W,'P1 %.3f alpha %.2f KL(queue||escape) %.4f -> events for dlogL=10: %.0f'%(d[0,1]/d[:,1].sum(),a,(q*np.log(q/P)).sum(),10/(q*np.log(q/P)).sum()))
