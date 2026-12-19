"""p->1: isolated holes in the sea + slow ejection of sea particles"""
import numpy as np
from exact import wait
def asym(M,L,p,t):
    m=M-L+1; j=np.arange(1,m+1); a=(1-p)*(L-1)/L
    return a*np.array([(j/(j+1)/m*(1-j/m)**(x-2.)).sum()+(1-p)/L*np.exp(-(1-p)*x/L) for x in t])
ts=[2,3,10,30,100,300,1000,10000,100000,1000000]
for M,L,p in [(100,10,.999999),(100,10,.9999),(1000,30,.99999),(40,30,.9999),(1000,10,.99)]:
    P=wait(M,L,p,ts)[0]; print(M,L,p,' '.join('%.3f'%r for r in asym(M,L,p,ts)/P))
