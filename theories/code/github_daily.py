"""Direct measure of a common daily rate: residual covariance of y between requests of DIFFERENT authors that arrive in the same project on the same day.
 C_k = <e_i e_j>/ybar^2 for arrival days k apart, e = residual of y after unit-week, unit-hour and unit-score-decile effects.
 The daily spread sigma is calibrated on C_0 alone; beta is then predicted, not fitted."""
import sys,io,contextlib
src=open('github_queue.py').read()
def setup(H):
    g={};sys.argv=['x',str(H),'all']
    with contextlib.redirect_stdout(io.StringIO()): exec(src[:src.index("if __name__")],g)
    return g
import numpy as np
K=4
def cov(g,R,real):
    A=g['design'](R,real);fs=[]
    for j in (4,5,6): _,f=np.unique(A[:,j],return_inverse=True);fs.append((f,np.bincount(f)*1.))
    e=g['dem'](A[:,[0]],fs)[:,0];y=A[:,0].mean();out=np.zeros((len(g['D']),K));cnt=np.zeros_like(out);p=0
    for c,d in enumerate(g['D']):
        m=d['t']>d['t'][0]+14*86400;n=m.sum();E=e[p:p+n];p+=n;day=((d['t'][m]-5*3600)//86400).astype(int);au=d['au'][m]
        o=np.argsort(day,kind='stable');E,day,au=E[o],day[o],au[o]
        for i in range(n):
            j=np.arange(i+1,np.searchsorted(day,day[i]+K));j=j[au[j]!=au[i]];k=day[j]-day[i]
            out[c]+=np.bincount(k,E[i]*E[j],K);cnt[c]+=np.bincount(k,minlength=K)
    C=out.sum(0)/cnt.sum(0)/y**2
    r=np.random.default_rng(1);b=[]
    for _ in range(300): w=r.integers(0,len(out),len(out));b.append(out[w].sum(0)/cnt[w].sum(0)/y**2)
    bt,V=g['ols'](A,[np.log1p(A[:,1]+A[:,2])]);return C,np.std(b,0),bt[0]/y,np.sqrt(V[0,0])/y,y
if __name__=='__main__':
    for H in (2,8,24):
        g=setup(H);f=lambda v:' '.join('%+.4f'%x for x in v)
        C,s,b,sb,y=cov(g,[d['r'] for d in g['D']],True);print('H',H,'DATA C_0..3',f(C),'(se %s)'%f(s),'beta %+.3f (%.3f) y=%.2f'%(b,sb,y),flush=True)
        M=[('sigma=%g'%q,lambda q=q:g['synth']('resample',0,0,q)) for q in (0,.3,.5,.7,.9,1.2)]
        M+=[('1 server priority cap=2.5',lambda:g['synth']('priority',.5,2.5,0)),('3 servers random cap=3',lambda:g['multi']('random',0,3,3)),('8 servers random cap=4',lambda:g['multi']('random',0,4,8))]
        for nm,q in M:
            w=[cov(g,q(),False) for _ in range(6)];print('  %-28s C'%nm,f(np.mean([z[0] for z in w],0)),'(sd %.4f)'%np.std([z[0][0] for z in w],ddof=1),'beta %+.3f (%.3f) y=%.2f'%(np.mean([z[2] for z in w]),np.std([z[2] for z in w],ddof=1),np.mean([z[4] for z in w])),flush=True)
