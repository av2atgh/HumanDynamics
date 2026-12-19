"""Interference in e-mail. Synthetic lists in which one reply answers all waiting messages of the correspondent, as in the data.
Usage: enron_review.py PKL H WIN [rep]   rep: only outgoing messages with a reply subject (Re:) count as execution, only for incoming with any subject."""
import sys
REP=len(sys.argv)>4
src=open('enron_interf.py').read();src=src[:src.index("v=slope({e:d['r']")]
if REP: src=src.replace("to=v['t'][v['d']>0]","to=v['t'][(v['d']>0)&v['rep']]")
src=src.replace('NN.append(nn)','NN.append(np.log1p(nn))').replace('NN.mean()','np.expm1(NN).mean()')   # slope per unit of ln(1+n)
exec(src)
def warp(d,day):
    s=d['s'];nd=int((s[-1]-s[0])/8)+200;act=np.exp(rng.normal(0,day,nd)) if day else np.ones(nd);ca=np.r_[0,np.cumsum(act)]*8;g=np.arange(nd+1)*8
    return np.interp(s-s[0],g,ca),lambda q:np.interp(q,ca,g)+s[0]
def finish(d,r):
    """a message is answered at the first write to its sender after arrival"""
    s,a=d['s'],d['a'];o=np.full(len(s),np.inf)
    for k in np.unique(a):
        j=np.flatnonzero(a==k);w=np.sort(r[j][np.isfinite(r[j])])
        if len(w): q=np.searchsorted(w,s[j],'right');o[j]=np.where(q<len(w),w[np.minimum(q,len(w)-1)],np.inf)
    return o
def perm(day):
    R={}
    for e,d in E.items():
        u,inv=warp(d,day);w=d['r']-d['s'];o=np.lexsort((rng.random(len(w)),d['a']));q=np.argsort(d['a'],kind='stable');v=np.empty_like(w);v[q]=w[o]
        r=np.full(len(w),np.inf);m=np.isfinite(v);r[m]=inv(u[m]+v[m]) if day else d['s'][m]+v[m];R[e]=np.maximum(r,d['s']+1e-6)
    return R
def lists(kind,load,keep=.3,L0=0,p=1.,day=0):
    """one server; list of correspondents with waiting messages plus L0 other tasks; priority uniform, per message (the highest of the correspondent counts)"""
    R={}
    for e,d in E.items():
        n=len(d['s']);u,inv=warp(d,day);r=np.full(n,np.inf);ix=np.flatnonzero(rng.random(n)<keep);mu=load*len(ix)/(u[-1]-u[0])*(1+L0);pr=rng.random(n);x=rng.random(L0);pend={};i=0;now=u[0];end=u[-1]+100;a=d['a']
        while now<end:
            if not pend and not L0:
                if i>=len(ix): break
                now=max(now,u[ix[i]])
            while i<len(ix) and u[ix[i]]<=now:
                j=ix[i];k=a[j];i+=1
                if k in pend: pend[k][0]=max(pend[k][0],pr[j]);pend[k][1].append(j)
                else: pend[k]=[pr[j],[j]]
            # choice, then service
            if kind=='priority' and rng.random()<p:
                b=max(pend,key=lambda z:pend[z][0]) if pend else None
                if b is None or (L0 and x.max()>pend[b][0]): x[x.argmax()]=rng.random();b=None
            else:
                q=rng.integers(L0+len(pend))
                if q<L0: x[q]=rng.random();b=None
                else: b=list(pend)[q-L0]
            now+=rng.exponential(1/mu)
            if b is not None:
                for j in pend[b][1]: r[j]=inv(now)
                del pend[b]
        R[e]=np.maximum(finish(d,r),d['s']+1e-6)
    return R
def rep(nm,f,M=5):
    w=np.array([slope(f()) for _ in range(M)]);print('%-44s %+.3f (%.3f) y=%.2f n=%.1f'%(nm,w[:,0].mean(),w[:,0].std(ddof=1),w[:,2].mean(),w[:,3].mean()),flush=True)
print('H',H,'replies only' if REP else 'any message');print('%-44s %+.3f (%.3f) y=%.2f n=%.1f'%(('DATA',)+slope({e:d['r'] for e,d in E.items()})))
for dy in (0,.4,.8): rep('independent, daily sd=%g'%dy,lambda:perm(dy),10)
for keep,caps in ((.3,(4,6,8)),(.6,(2,3,5))):
    for k in ('random','priority'):
        for ld in caps: rep('closed %s keep=%g cap=%g'%(k,keep,ld),lambda:lists(k,ld,keep),10)
rep('closed random keep=0.3 cap=6, daily sd=0.8',lambda:lists('random',6,.3,day=.8),10)
for L0,ld in ((5,1.5),(5,4),(20,.6),(20,1)): rep('open L0=%d cap=%g'%(L0,ld),lambda:lists('priority',ld,L0=L0,p=.95),10)
