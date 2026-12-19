"""Pull requests: is first response a shared server, and is it ordered by priority? Unit = repo x era (May-Sep). Item = human, non-draft PR;
service = first action by a human other than the author with maintainer status (review, comment, merge, close).
Score = predicted speed from attributes known at opening (size, files, author status, author's earlier PRs), fitted on OTHER repos.
y = served within H operational hours. n_hi, n_lo = waiting PRs (opened <14 d before) with higher / lower score. Middle-score items only for
the hi/lo contrast, so that both kinds are available. Fixed effects: unit-week, unit-hour of day; controls: own score (decile dummies)."""
import sys,glob,json,collections,numpy as np,datetime as dt
H=float(sys.argv[1]);MODE=sys.argv[2] if len(sys.argv)>2 else 'all'
rng=np.random.default_rng(0);MA={'OWNER','MEMBER','COLLABORATOR'}
ts=lambda s:dt.datetime.fromisoformat(s.replace('Z','+00:00')).timestamp()
bot=lambda a:a is None or a.get('__typename')=='Bot' or a['login'].lower().endswith(('[bot]','-bot','bot'))
U={}
for fn in glob.glob('../data/prs/*.jsonl'):
    seen=set()
    for l in open(fn):
        p=json.loads(l);k=(p['repo'],p['number'])
        if k in seen: continue
        seen.add(k);a=p['author']
        if bot(a) or p['isDraft']: continue
        me=a['login'];R=[]
        for q,f in (('reviews','submittedAt'),('comments','createdAt')):
            for r in p[q]['nodes']:
                if not bot(r['author']) and r['author']['login']!=me and r['authorAssociation'] in MA and r[f]: R.append((ts(r[f]),r['author']['login']))
        if p['mergedAt'] and p['mergedBy'] and not bot({'login':p['mergedBy']['login']}) and p['mergedBy']['login']!=me: R.append((ts(p['mergedAt']),p['mergedBy']['login']))
        for e in p['timelineItems']['nodes']:
            c=e and e.get('actor')
            if c and not bot(c) and c['login']!=me: R.append((ts(e['createdAt']),c['login']))
        end=ts(p['closedAt']) if p['closedAt'] else np.inf; r=min(R) if R else (np.inf,'')
        U.setdefault((p['repo'],p['month'][:4]),[]).append((ts(p['createdAt']),r[0],end,np.log1p((p['additions'] or 0)+(p['deletions'] or 0)),np.log1p(p['changedFiles'] or 0),p['authorAssociation'],me,r[1]))
D=[]
for k,v in U.items():
    v.sort(key=lambda z:z[0]); t=np.array([z[0] for z in v]);r=np.array([z[1] for z in v]);end=np.array([z[2] for z in v]); ok=np.isfinite(r)
    if len(v)<150 or ok.sum()<80: continue
    cnt=collections.Counter();prev=[]
    for z in v: prev.append(cnt[z[6]]);cnt[z[6]]+=1
    who=collections.Counter(z[7] for z in v if z[7]);top=who.most_common(1)[0][1]/ok.sum()
    how=((r[ok]//3600)%168).astype(int);pr=np.bincount(how,minlength=168)+.3;pr/=np.sort(pr)[-40:].mean();cum=np.r_[0,np.cumsum(pr)]
    def op(x):
        h=x/3600;w=np.floor(h/168);q=h-168*w;i=np.minimum(q.astype(int),167);return w*cum[-1]+cum[i]+(q-i)*pr[i]
    fin=lambda x:np.where(np.isfinite(x),op(np.where(np.isfinite(x),x,0)),np.inf)
    As=np.array([z[5] for z in v]);X=np.column_stack([[z[3] for z in v],[z[4] for z in v],np.log1p(prev)]+[As==q for q in ('OWNER','MEMBER','COLLABORATOR','CONTRIBUTOR')]).astype(float)
    # window in operational time equal to 14 days
    D.append(dict(k=k,au=np.array([z[6] for z in v]),t=t,s=op(t),r=fin(r),end=fin(end),X=X,top=top,W=2*cum[-1]))
if MODE=='one': D=[d for d in D if d['top']>=.7]
rp=sorted({d['k'][0] for d in D});ro=rng.permutation(len(rp));fold=np.array([ro[rp.index(d['k'][0])]%5 for d in D])   # by repository, both periods together
def prep(d): y=(d['r']-d['s']<H)*1.;return y-y.mean(),np.column_stack([d['X']-d['X'].mean(0),d['X'][:,:1]**2-(d['X'][:,:1]**2).mean()])
Q=[prep(d) for d in D]
for f in range(5):
    Y=np.concatenate([q[0] for q,g in zip(Q,fold) if g!=f]);X=np.concatenate([q[1] for q,g in zip(Q,fold) if g!=f]);b=np.linalg.lstsq(X,Y,rcond=None)[0]
    for d,q,g in zip(D,Q,fold):
        if g==f: z=q[1]@b;d['z']=z+1e-9*rng.random(len(z));d['rk']=np.argsort(np.argsort(d['z']))/len(z)
print('H',H,MODE,'units',len(D),'repos',len({d['k'][0] for d in D}),'items',sum(len(d['s']) for d in D),'median top-responder share %.2f'%np.median([d['top'] for d in D]))
def synth(kind,rho,load,day):
    R=[]
    for d in D:
        s=d['s'];n=len(s);nd=int((s[-1]-s[0])/8)+200;act=np.exp(rng.normal(0,day,nd)) if day else np.ones(nd);ca=np.r_[0,np.cumsum(act)]*8;g=np.arange(nd+1)*8
        u=np.interp(s-s[0],g,ca);x=rho*(d['rk']-.5)*3.46+np.sqrt(1-rho**2)*rng.normal(size=n);keep=np.isfinite(d['r']);r=np.full(n,np.inf);inv=lambda q:np.interp(q,ca,g)+s[0]
        if kind=='resample':      # independent service: waits drawn from the same unit and score quintile
            w=d['r']-s;g5=np.minimum((d['rk']*5).astype(int),4);r=np.full(n,np.inf)
            for h in range(5):
                m=np.flatnonzero((g5==h)&keep);r[m]=inv(u[m]+w[rng.permutation(m)]) if day else s[m]+w[rng.permutation(m)]   # day>0: common daily speed
        else:
            mu=load*keep.sum()/(u[-1]-u[0]);ix=np.flatnonzero(keep);pend=[];i=0;now=u[0]
            while i<len(ix) or pend:
                if not pend: now=max(now,u[ix[i]])
                while i<len(ix) and u[ix[i]]<=now: pend.append(ix[i]);i+=1
                q=max(pend,key=lambda j:x[j]) if kind=='priority' else pend[rng.integers(len(pend))]
                now+=rng.exponential(1/mu);r[q]=inv(now);pend.remove(q)
                # a server that finishes when nothing waits idles
        r[~keep]=np.inf;R.append(np.maximum(r,s+1e-6))
    return R
def multi(kind,rho,load,nc,day=0):
    """closed list, nc servers in parallel, total capacity load x demand"""
    import heapq
    R=[]
    for d in D:
        s=d['s'];n=len(s);nd=int((s[-1]-s[0])/8)+200;act=np.exp(rng.normal(0,day,nd)) if day else np.ones(nd);ca=np.r_[0,np.cumsum(act)]*8;g=np.arange(nd+1)*8
        u=np.interp(s-s[0],g,ca);x=rho*(d['rk']-.5)*3.46+np.sqrt(1-rho**2)*rng.normal(size=n);keep=np.isfinite(d['r']);r=np.full(n,np.inf);ix=np.flatnonzero(keep);mu=load*len(ix)/(u[-1]-u[0])/nc
        free=[u[0]]*nc;heapq.heapify(free);pend=[];i=0
        while i<len(ix) or pend:
            now=heapq.heappop(free)
            if not pend and i<len(ix): now=max(now,u[ix[i]])
            while i<len(ix) and u[ix[i]]<=now: pend.append(ix[i]);i+=1
            if not pend: break
            q=max(pend,key=lambda j:x[j]) if kind=='priority' else pend[rng.integers(len(pend))]
            e=now+rng.exponential(1/mu);r[q]=np.interp(e,ca,g)+s[0];pend.remove(q);heapq.heappush(free,e)
        R.append(np.maximum(r,s+1e-6))
    return R
def dem(Z,fs,it=40):
    Z=Z.copy()
    for _ in range(it):
        for f,c in fs:
            for k in range(Z.shape[1]): Z[:,k]-=(np.bincount(f,Z[:,k],len(c))/c)[f]
    return Z
def design(R,real):
    out=[]
    for c,(d,r) in enumerate(zip(D,R)):
        s,z=d['s'],d['z'];n=len(s);gone=np.minimum(r,d['end']) if real else np.where(np.isfinite(r),r,d['end']);hi=np.zeros(n);lo=np.zeros(n)
        for i in range(n):
            J=np.arange(np.searchsorted(s,s[i]-d['W']),i);J=J[gone[J]>s[i]];hi[i]=(z[J]>z[i]).sum();lo[i]=len(J)-hi[i]
        m=d['t']>d['t'][0]+14*86400; wk=((d['t']-d['t'][0])//(7*86400)).astype(int)
        out.append(np.column_stack([(r-s<H)*1.,hi,lo,np.full(n,c),c*1000+wk,c*24+((d['t']//3600)%24),c*10+np.minimum(d['rk']*10,9).astype(int),d['rk']])[m])
    return np.concatenate(out)
def ols(A,cols):
    fs=[];
    for j in (4,5,6): _,f=np.unique(A[:,j],return_inverse=True);fs.append((f,np.bincount(f)*1.))
    Z=dem(np.column_stack([A[:,0]]+cols),fs);X=Z[:,1:];V=np.linalg.inv(X.T@X);b=V@X.T@Z[:,0];e=(Z[:,0]-X@b)[:,None]*X
    G=np.stack([np.bincount(A[:,3].astype(int),e[:,k]) for k in range(X.shape[1])],1);C=V@(G.T@G)@V;return b,C
def run(nm,f,M=1,real=False):
    w=[]
    for _ in range(M):
        A=design(f(),real);y=A[:,0].mean();b,C=ols(A,[np.log1p(A[:,1]+A[:,2])]);m=(A[:,7]>.25)&(A[:,7]<.75);B=A[m];b2,C2=ols(B,[B[:,1],B[:,2]])
        gr=A[A[:,7]>.8,0].mean()-A[A[:,7]<.2,0].mean();yb=B[:,0].mean()
        w.append([y,gr,(A[:,1]+A[:,2]).mean(),b[0]/y,b2[0]/yb,b2[1]/yb,(b2[0]-b2[1])/yb]);se=[np.sqrt(C[0,0])/y,np.sqrt(C2[0,0])/yb,np.sqrt(C2[1,1])/yb,np.sqrt(C2[0,0]+C2[1,1]-2*C2[0,1])/yb]
    w=np.array(w);a=w.mean(0)
    if M>1: se=w[:,3:].std(0,ddof=1)
    print('%-34s y=%.2f top-bottom=%.2f n=%.0f | load(log n) %+.3f(%.3f) | per item hi %+.4f(%.4f) lo %+.4f(%.4f) hi-lo %+.4f(%.4f)'%(nm,*a[:3],a[3],se[0],a[4],se[1],a[5],se[2],a[6],se[3]),flush=True)
if __name__=='__main__':
    run('DATA',lambda:[d['r'] for d in D],real=True)
    run('independent (resampled waits)',lambda:synth('resample',0,0,0),M=20)
    for day in (0,.8):
        for k,rho,ld in (('random',0,1.5),('random',0,2.5),('random',0,4),('priority',.5,1.5),('priority',.5,2.5),('priority',.5,4),('priority',.9,2.5)):
            run('%s rho=%g cap=%g day=%g'%(k,rho,ld,day),lambda:synth(k,rho,ld,day),M=5)
    for day in (.4,.8,1.2): run('independent, daily speed sd=%g'%day,lambda:synth('resample',0,0,day),M=10)
    for nc in (3,8):
        for k,rho in (('random',0),('priority',.5)):
            for ld in (1.5,3): run('%s %d servers cap=%g'%(k,nc,ld),lambda:multi(k,rho,ld,nc),M=5)
