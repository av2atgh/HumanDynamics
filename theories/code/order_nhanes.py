"""T2: what makes consecutive bouts alike? D for pairs: consecutive; shuffled within person-day-hour; within person & clock hour (any day); within person."""
import io,contextlib,numpy as np
src=open('split_nhanes.py').read(); exec(src[:src.index("SG=[")])
SG=[]
for w in 'CD':
    x=load(w); cut=np.flatnonzero(np.diff(x[:,0]))+1
    y=x.copy(); 
    for pid,c in segs(np.column_stack([x[:,:3],x[:,3],x[:,4:]])): SG.append((pid,c))
# recover clock: rerun segs with time packed instead of counts
def segt(x):
    cut=np.flatnonzero(np.diff(x[:,0]))+1
    for p in np.split(x,cut):
        if p[0,4]!=1: continue
        c=p[:,3]; b,L,S=runs((c==0).astype(int)); nw=np.zeros(len(c),bool)
        for i in np.flatnonzero((S==1)&(L>=60)): nw[b[i]:b[i]+L[i]]=1
        day=(p[:,1]-1)//1440; ok=~nw&(p[:,2]>=360)&(p[:,2]<1320)
        for d in np.unique(day):
            m=day==d
            if (ok&m).sum()<600: continue
            i=np.flatnonzero(ok&m)
            for s in np.split(i,np.flatnonzero(np.diff(i)>1)+1):
                if len(s)>30: yield p[0,0],c[s],d,p[s[0],2]
for k,n in ((1,'active'),(0,'inactive')):
    T=[];P=[];DY=[];HR=[];SEG=[];j=0
    for w in 'CD':
        for pid,c,d,m0 in segt(load(w)):
            b,L,S=runs((c>=2020).astype(int)); b,L,S=b[1:-1],L[1:-1],S[1:-1]; q=S==k
            T.append(L[q]);P.append(np.full(q.sum(),pid));DY.append(np.full(q.sum(),d));HR.append((m0+b[q])//60);SEG.append(np.full(q.sum(),j));j+=1
    T,P,DY,HR,SEG=map(np.concatenate,(T,P,DY,HR,SEG)); g=P.astype(np.int64)
    def sh(key):
        o=np.lexsort((rng.random(len(T)),key)); t,kk,p=T[o],key[o],P[o]; m=kk[1:]==kk[:-1]; return t[:-1][m],t[1:][m],p[:-1][m]
    m=(SEG[1:]==SEG[:-1]); m2=m&(HR[1:]==HR[:-1])
    for nm,v in (('consecutive',(T[:-1][m],T[1:][m],P[1:][m])),('consecutive, same hour',(T[:-1][m2],T[1:][m2],P[1:][m2])),('shuffled in person-day-hour',sh((g*10+DY)*24+HR)),('shuffled in person-clock hour',sh(g*24+HR)),('shuffled in person-day',sh(g*10+DY)),('shuffled in person',sh(g))):
        print('%-9s%-32s'%(n,nm),*['%.3f(%.3f)'%stat(*v,*B,100)[:2] for B in BINS],flush=True)
