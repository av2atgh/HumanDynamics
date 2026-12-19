"""Loading by a dilute flux, no placed atoms. Time is counted in arrivals. Arrivals per cycle: 1 + Poisson(x), x = rate * cycle time
(atoms that arrive while the cycle runs). An atom that lands in an occupied trap expels both (pair loss) or only itself (reject).
Ideal release: while N>=L the shallowest leaves. Each atom is lost to the gas with probability eps per cycle."""
import numpy as np
from loss_fit import peff,ks
from expt2 import alpha
rng=np.random.default_rng(3)
def run(T,M,L=10,x=0.,eps=.003,pair=True,w=None):
    occ={};tau=[];n=0
    cdf=None if w is None else np.cumsum(w)/np.sum(w)
    for t in range(-2000,T):
        lost=[z for z in occ if rng.random()<eps]
        for z in lost:
            b=occ.pop(z)
            if t>=0:tau.append(t-b)
        for _ in range(1+rng.poisson(x)):
            z=int(rng.integers(M)) if cdf is None else int(np.searchsorted(cdf,rng.random()))
            if z in occ:
                if pair:
                    b=occ.pop(z)
                    if t>=0:tau.append(t-b+1)
            else:occ[z]=t
        while len(occ)>=L:
            z=max(occ);b=occ.pop(z)
            if t>=0:tau.append(t-b+1)
    tau=np.array(tau);return tau[tau>0]
g=np.linspace(0,1,1000)
for name,kw in [('placed-like: M=1000, reject',dict(M=1000,pair=False)),('M=1000 pair loss',dict(M=1000)),('M=1000 pair loss, 5% double arrivals',dict(M=1000,x=.05)),
                ('M=1000 pair, deeper traps load 3x more',dict(M=1000,w=3-2*g)),('M=100 pair loss',dict(M=100)),('M=100 reject',dict(M=100,pair=False))]:
    y=run(100000,**kw);M=kw['M'];q=peff(y,M=M);print(name,'| P1 %.3f mean %.2f alpha %.2f p_eff %.3f KS %.3f'%((y==1).mean(),y.mean(),alpha(y)[0],q,ks(y,q,M=M)),flush=True)
