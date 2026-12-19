"""cycles for a given precision of the exponent, window tau=3..tmax, ideal queue"""
import sys; sys.path.insert(0,'..')
import numpy as np
from exact import wait,L2
for M,L,p in [(100,2,.9),(100,2,.97),(100,2,.99),(100,5,.97),(100,10,.97),(100,10,.99),(100,10,.9),(400,10,.99),(57,2,.97)]:
    tm=int(min(M-L+1,L/(1-p))); t=np.arange(3,tm+1); P=wait(M,L,p,t)[0]; W=P.sum(); q=P/W; l=np.log(t); v=q@l**2-(q@l)**2
    # fitted exponent (ML power law on window) and events
    a=np.linspace(.3,3,2701); nl=[A*(q@l)+np.log((t**-A).sum()) for A in a]
    print('M',M,'L',L,'p',p,'window 3..',tm,'fraction %.4f'%W,'alpha_ML %.2f'%a[np.argmin(nl)],'cycles for d_alpha=0.05: %.2g'%(1/(W*v*.05**2)))
for M,L in [(4,2),(9,2),(9,3),(9,4)]:
    print('M',M,'L',L,'P(1):',{p:round(float(wait(M,L,p,[1])[0][0]),3) for p in (.001,.5,.9,.99)})
