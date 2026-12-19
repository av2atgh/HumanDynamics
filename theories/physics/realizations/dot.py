"""C. quantum dot: levels pushed through the lead Fermi energy at speed v (energy/time), tunnel rate Gam.
Escape hazard Gam*(1-f). Compute P(upper of two electrons leaves first) vs splitting D, and loading/relaxation budget."""
import numpy as np
kBe=8.617e-5
def wrong(D,kT,vG):      # energies in ueV, vG=v/Gam in ueV; prob that lower electron leaves first
    e=np.linspace(-40*kT-20*vG,D+40*kT+60*vG,200001);de=e[1]-e[0]
    h=lambda x:1/(1+np.exp(-np.clip(x/kT,-500,500)))/vG   # hazard per ueV
    hu=h(e);hl=h(e-D);S=np.exp(-np.cumsum(hu+hl)*de)
    return (hl*S).sum()*de/((hu+hl)*S).sum()/de
for T in ((.05,.1,.3) if __name__=="__main__" else ()):
    kT=kBe*T*1e6
    for D,l in [(50,'50 ueV'),(214,'Zeeman 1.85 T, g=2'),(1000,'1 meV')]:
        print('T=%.2f K kT=%.1f ueV D=%s  wrong-order prob:'%(T,kT,l),['v/Gam=%g ueV: %.1e'%(x,wrong(D,kT,x)) for x in (1,10,50)])
