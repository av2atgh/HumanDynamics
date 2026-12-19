from trap import *
lam=.85e-6;w=.8e-6
for at,B in [('Rb87',3.)]:
    m=mass[at];F=muB*B;Uc=Ucrit(F,w)
    for sp in (1,10,100): print(at,'speed',sp,[tuple(round(x,4) for x in escape(0,0,0,m,w,lam,F,sp,Uc,pts=P)) for P in (130,400,900)])
