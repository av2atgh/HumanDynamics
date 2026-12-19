"""stepwise ramp with imaging: images per cycle and probability that two atoms leave in one step"""
import numpy as np
rng=np.random.default_rng(1)
def run(M,L,p,sr,h,T=60000):
    occ=list(range(L-1)); im=0; dbl=0; n=0
    for t in range(T):
        e=[z for z in range(M) if z not in occ]; occ.append(int(rng.choice(e)))
        if rng.random()>p: occ.pop(rng.integers(len(occ))); continue
        X=np.array(occ)+sr*rng.standard_normal(L); o=np.sort(X)[::-1]
        k=np.floor((max(occ)+3*sr-o)/h); im+=max(k[0],0)+1; n+=1
        dbl+= (max(k[1],0)==max(k[0],0)); occ.pop(int(X.argmax()))
    return im/n,dbl/n
for L in (2,5,10):
    for h in (1,2,4): print('L',L,'M=100 sig/d=1.7 p=.97 step',h,'levels: images %.1f double %.3f'%run(100,L,.97,1.7,h))
