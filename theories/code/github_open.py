"""Controls for GitHub: (a) open list: pull requests compete with L0 other tasks always present, priorities redrawn when done; (b) independent service in sessions."""
import sys
src=open('github_queue.py').read();exec(src[:src.index("if __name__")])
def openlist(L0,load,rho=.5,p=.98,closed=False):
    R=[]
    for d in D:
        s=d['s'];n=len(s);keep=np.isfinite(d['r']);r=np.full(n,np.inf);u=s-s[0];ix=np.flatnonzero(keep)
        # e-mail-like items get priority uniform with rank correlation to the score
        z=rho*(d['rk']-.5)*3.46+np.sqrt(1-rho**2)*rng.normal(size=n);pr=(np.argsort(np.argsort(z))+.5)/n
        mu=load*keep.sum()/u[-1]*(1+L0);x=rng.random(L0);pend={};i=0;now=0.;end=u[-1]+500
        while now<end and (i<len(ix) or pend):
            while i<len(ix) and u[ix[i]]<=now: pend[ix[i]]=pr[ix[i]];i+=1
            now+=rng.exponential(1/mu)
            if rng.random()<p:
                b=max(pend,key=pend.get) if pend else -1
                if pend and pend[b]>x.max(): r[b]=now+s[0];del pend[b]
                else: x[x.argmax()]=rng.random()
            else:
                q=rng.integers(L0+len(pend))
                if q<L0: x[q]=rng.random()
                else: b=list(pend)[q-L0];r[b]=now+s[0];del pend[b]
        R.append(np.maximum(r,s+1e-6))
    return R
def sessions(gap):
    """independent resampled waits, but service only at session times (Poisson, mean gap in operational hours)"""
    R=[]
    for d,r in zip(D,synth('resample',0,0,0)):
        s=d['s'];S=np.cumsum(rng.exponential(gap,int((s[-1]-s[0]+3000)/gap)+50))+s[0];k=np.searchsorted(S,np.where(np.isfinite(r),np.maximum(r-gap/2,s),s));R.append(np.where(np.isfinite(r),S[np.minimum(k,len(S)-1)],np.inf))
    return R
run('DATA',lambda:[d['r'] for d in D],real=True)
run('independent',lambda:synth('resample',0,0,0),M=10)
for L0,ld in ((5,.5),(5,1),(20,.1),(20,.3),(20,1)): run('open list L0=%d rate=%g'%(L0,ld),lambda:openlist(L0,ld),M=5)
for g in (1,2,4): run('independent, sessions every %g h'%g,lambda:sessions(g),M=5)
