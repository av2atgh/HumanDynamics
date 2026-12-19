import numpy as np, itertools
from trap import *
lam=.85e-6
print('A. tweezer array: spread sigma of ln U* (tilted ramp, 10 e-folds/s)')
for at,w,B in [('Rb87',.8e-6,1.),('Rb87',.8e-6,3.),('Cs133',.8e-6,3.),('Li6',.8e-6,3.)]:
    m=mass[at]; F=muB*B; Uc=Ucrit(F,w); wr=2*np.sqrt(Uc/m)/w
    tab={}
    for q in itertools.product(range(3),range(3),range(3)): tab[q]=escape(*q,m,w,lam,F,10.,Uc,pts=130)
    out=[]
    for nr,na in [(0,0),(.05,.2),(.2,1.)]:
        W=[];X=[];S=[]
        for (a,b,c),(mu,sd) in tab.items():
            pr=lambda n,nb:(1/(1+nb))*(nb/(1+nb))**n if nb>0 else float(n==0)
            W.append(pr(a,nr)*pr(b,nr)*pr(c,na));X.append(mu);S.append(sd)
        W=np.array(W);cov=W.sum();W/=W.sum();X=np.array(X);mu=W@X
        out.append('nbar=(%.2g,%.2g): sig=%.4f (weight %.2f)'%(nr,na,np.sqrt(W@(np.array(S)**2+(X-mu)**2)),cov))
    print(at,'w=%.1fum B=%gT/m Uc/kB=%.2f uK  hw/Uc=%.2f | ground-state lnU*/Uc=%.3f'%(w*1e6,B,Uc/kB*1e6,hb*wr/Uc,tab[0,0,0][0])); print('    '+'; '.join(out))
from scipy.special import polygamma
print('no tilt, thermal atom, harmonic: s*=(E/U)^2 -> sd ln s* =',2*np.sqrt(polygamma(1,3)),'per ln U: ',np.sqrt(polygamma(1,3)))
