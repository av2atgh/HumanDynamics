"""M levels, L fermions. Each step: load one into a uniform empty level (L-1 residents -> L),
then remove the highest (prob p) or a uniformly random one (prob 1-p).
Waiting time tau = steps from loading to removal (removed in the loading step: tau=1)."""
import numpy as np

def occupation(M,L,p):
    """exact <n_k> of the L-1 residents from the birth-death chains N_k"""
    n=L-1; m=M-n; mean=[0.]
    for k in range(1,M+1):
        lo,hi=max(0,k-m),min(k,n); Ks=np.arange(lo,hi+1)
        up=(k-Ks)/m*(p+(1-p)*(L-Ks-1)/L)
        dn=(m-k+Ks)/m*(1-p)*Ks/L
        lw=np.zeros(len(Ks))
        for i in range(1,len(Ks)):
            lw[i]=lw[i-1]+np.log(up[i-1])-np.log(dn[i])
        w=np.exp(lw-lw.max()); w/=w.sum(); mean.append(w@Ks)
    return np.diff(mean)

def wait(M,L,p,taus):
    """exact P(tau): pair chain (J=# residents below k, s=occupancy of k)"""
    n=L-1; m=M-n; taus=np.asarray(taus); P=np.zeros(len(taus)); e=(1-p)/L
    norm=0; mean=0
    for k in range(1,M+1):
        st=[(J,s) for J in range(0,min(k-1,n)+1) for s in (0,1)
            if J+s<=n and n-J-s<=M-k]
        ix={a:i for i,a in enumerate(st)}; T=np.zeros((len(st),)*2)
        S=[a[0] for a in st if a[1]]; si={J:i for i,J in enumerate(S)}
        Q=np.zeros((len(S),)*2)          # tagged particle at k survives
        ent=np.zeros((len(st),len(S))); P1=np.zeros(len(st))
        for (J,s),i in ix.items():
            for tgt,pr in (('b',(k-1-J)/m),('k',(1-s)/m),('a',(M-k-(n-J-s))/m)):
                if pr<=0: continue
                j,t=J+(tgt=='b'),s+(tgt=='k'); a=L-j-t
                r=dict(b=e*j,k=e*t,a=e*a); r['a' if a else ('k' if t else 'b')]+=p
                for x,q in r.items():
                    if q<=0: continue
                    f=(j-(x=='b'),t-(x=='k')); T[i,ix[f]]+=pr*q
                    if t and x!='k':
                        if s: Q[si[J],si[f[0]]]+=pr*q
                        else: ent[i,si[f[0]]]+=pr*q
                    if t and x=='k' and not s: P1[i]+=pr*q
        A=np.vstack([T.T-np.eye(len(st)),np.ones(len(st))])
        pi=np.linalg.lstsq(A,np.r_[np.zeros(len(st)),1],rcond=None)[0]
        p1=pi@P1; norm+=p1; mean+=p1; P[taus==1]+=p1
        if not S: continue
        v=pi@ent; ex=1-Q.sum(1); R=np.linalg.inv(np.eye(len(S))-Q)
        norm+=v@R@ex; mean+=v@(R@R@ex+R@ex)
        for c,t in enumerate(taus):
            if t>=2: P[c]+=v@np.linalg.matrix_power(Q,int(t)-2)@ex
    return P,norm,mean

def L2(M,p,taus):
    """closed form, L=2"""
    q=(1-p)/2; z=np.arange(1,M+1); b=lambda z:M*q+(z-1)*p
    r=M*q*(1-q)/(b(z)*b(z+1)); lam=(b(z)-q)/(M-1)
    return np.array([1-(r*lam).sum() if t==1 else (r*lam**2*(1-lam)**(t-2.)).sum() for t in taus]),r
