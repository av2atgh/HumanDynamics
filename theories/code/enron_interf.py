"""Interference test on e-mail. Item = message alter->ego; y = ego writes back to that alter within H units of ego operational time.
Slope of y on n = number of OTHER alters awaiting a reply at arrival (last WIN hours), relative to mean y. Fixed effects: ego-alter, ego-week, ego-hour.
Shared server among e-mails: slope<0. Independent replies: ~0 (the exact null is given by the synthetic controls, not by zero).
A split of n by alter rank was tried to separate priority from random order: it failed on synthetic data and is not used."""
import pickle,sys,numpy as np
D=pickle.load(open(sys.argv[1],'rb')); rng=np.random.default_rng(0)
H=float(sys.argv[2]) if len(sys.argv)>2 else 2.; WIN=float(sys.argv[3]) if len(sys.argv)>3 else 20.   # operational hours
egos={}
for (e,a),v in D['dyads'].items(): egos.setdefault(e,{})[a]=v
E={}
for e,dy in egos.items():
    out=np.sort(np.concatenate([v['t'][v['d']>0] for v in dy.values()])); 
    if len(out)<200: continue
    how=((out//3600)%168).astype(int); pr=np.bincount(how,minlength=168)+0.; pr=(pr+.02*pr.mean()); 
    pr=pr/np.sort(pr)[-40:].mean(); cum=np.r_[0,np.cumsum(pr)]      # ~1 in the 40 busiest hours of the week
    def op(t,cum=cum,pr=pr): 
        h=np.asarray(t)/3600; w=np.floor(h/168); r=h-168*w; i=np.minimum(r.astype(int),167); return w*cum[-1]+cum[i]+(r-i)*pr[i]
    al=sorted(dy); ar=[];
    for j,a in enumerate(al):
        v=dy[a]; tin=v['t'][v['d']<0]; to=v['t'][v['d']>0]
        for t in tin: 
            k=np.searchsorted(to,t,'right'); ar.append((t,j,to[k] if k<len(to) else np.inf))
    ar=np.array(sorted(ar)); 
    if len(ar)<200: continue
    E[e]=dict(t=ar[:,0],s=op(ar[:,0]),a=ar[:,1].astype(int),r=np.where(np.isfinite(ar[:,2]),op(np.where(np.isfinite(ar[:,2]),ar[:,2],0)),np.inf),n=len(al))
print('egos',len(E),'items',sum(len(d['s']) for d in E.values()),'replied<%g h'%H,np.mean(np.concatenate([d['r']-d['s']<H for d in E.values()])).round(3))
def synth(kind,day=0.,load=1.15):
    """reply times in operational time; day: sd of a common log-rate per ~day of operational time"""
    R={}
    for e,d in E.items():
        s=d['s'];n=len(s);lam=np.exp(rng.normal(0,1.2,d['n'])); r=np.full(n,np.inf)
        nd=int((s[-1]-s[0])/8)+60; act=np.exp(rng.normal(0,day,nd)) if day else np.ones(nd); ca=np.r_[0,np.cumsum(act)]*8
        f=lambda x:np.interp(x-s[0],np.arange(nd+1)*8,ca); fi=lambda y:np.interp(y,ca,np.arange(nd+1)*8)+s[0]
        if kind=='indep':
            r=fi(f(s)+rng.exponential(1,n)/(.12*lam[d['a']])); r[rng.random(n)<.4]=np.inf
        else:
            keep=rng.random(n)<.6; u=f(s); mu=load*keep.sum()/(u[-1]-u[0]); pend=[];i=0;now=u[0];ix=np.flatnonzero(keep);pr=lam+0
            while i<len(ix) or pend:
                if not pend: now=max(now,u[ix[i]])
                while i<len(ix) and u[ix[i]]<=now: pend.append(ix[i]);i+=1
                # abandon after WIN*3
                pend=[q for q in pend if now-u[q]<60]
                if not pend: continue
                q=pend[rng.integers(len(pend))] if kind=='random' else max(pend,key=lambda z:(pr[d['a'][z]],z))
                now+=rng.exponential(1/mu); r[q]=fi(now); pend.remove(q)
        R[e]=np.maximum(r,s+1e-6)
    return R
def dem(X,fs,it=60):
    X=X.copy()
    for _ in range(it):
        for f,c in fs: 
            for k in range(X.shape[1]): X[:,k]-=(np.bincount(f,X[:,k],len(c))/c)[f]
    return X

def mixed(day,L0=20,mu=12.,p=.95):
    """priority list with L0 other tasks always present (priority redrawn when done); e-mails get a random priority and compete with them"""
    R={}
    for e,d in E.items():
        s=d['s'];n=len(s);r=np.full(n,np.inf);nd=int((s[-1]-s[0])/8)+60;act=np.exp(rng.normal(0,day,nd)) if day else np.ones(nd);ca=np.r_[0,np.cumsum(act)]*8
        g=np.arange(nd+1)*8; u=np.interp(s-s[0],g,ca); x=rng.random(L0); ix=np.flatnonzero(rng.random(n)<.6); pend={};i=0;now=u[0];end=u[-1]+60
        while now<end:
            while i<len(ix) and u[ix[i]]<=now: pend[ix[i]]=rng.random();i+=1
            now+=rng.exponential(1/mu); k=len(pend)
            if rng.random()<p:
                b=max(pend,key=pend.get) if pend else -1
                if pend and pend[b]>x.max(): r[b]=np.interp(now,ca,g)+s[0]; del pend[b]
                else: x[x.argmax()]=rng.random()
            else:
                q=rng.integers(L0+k)
                if q<L0: x[q]=rng.random()
                else: b=list(pend)[q-L0]; r[b]=np.interp(now,ca,g)+s[0]; del pend[b]
        R[e]=np.maximum(r,s+1e-6)
    return R
def slope(R):
    Y=[];NN=[];F1=[];F2=[];F3=[];C=[];o1=0
    for c,(e,d) in enumerate(E.items()):
        s,a,r=d['s'],d['a'],R[e];n=len(s);nn=np.zeros(n)
        for i in range(n):
            J=np.arange(np.searchsorted(s,s[i]-WIN),i);J=J[(r[J]>s[i])&(a[J]!=a[i])];nn[i]=len(np.unique(a[J]))
        Y.append((r-s<H)*1.);NN.append(nn);F1.append(a+o1);o1+=d['n'];C.append(np.full(n,c));F2.append(c*1000+((d['t']-d['t'][0])//(7*86400)).astype(int));F3.append(c*24+((d['t']//3600)%24).astype(int))
    Y,NN,C=map(np.concatenate,(Y,NN,C));fs=[]
    for F in (F1,F2,F3): _,f=np.unique(np.concatenate(F),return_inverse=True);fs.append((f,np.bincount(f)*1.))
    Z=dem(np.stack([Y,NN],1),fs);x=Z[:,1];b=x@Z[:,0]/(x@x);u=np.bincount(C,x*(Z[:,0]-b*x));return b/Y.mean(),np.sqrt((u**2).sum())/(x@x)/Y.mean(),Y.mean(),NN.mean()
v=slope({e:d['r'] for e,d in E.items()});print('%-40s slope/y %+.3f (cluster se %.3f)  y=%.2f n=%.1f'%(('DATA',)+v),flush=True)
M=5
for nm,f in [('independent',lambda dy:synth('indep',dy))]+[('%s server, capacity x%g'%(k,l),lambda dy,k=k,l=l:synth(k,dy,l)) for l in (3,10) for k in ('random','priority')]+[('priority list, 20 other tasks',mixed)]:
    for dy in (0,.8):
        w=np.array([slope(f(dy)) for _ in range(M)]);print('%-40s slope/y %+.3f (sd of %d runs %.3f)  y=%.2f n=%.1f'%(nm+(' + daily' if dy else ''),w[:,0].mean(),M,w[:,0].std(ddof=1),w[:,2].mean(),w[:,3].mean()),flush=True)
