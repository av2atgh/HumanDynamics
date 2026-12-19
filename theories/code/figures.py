import re,csv,numpy as np,matplotlib as mpl
mpl.use('Agg');import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from split import *
mpl.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix','font.size':10,'axes.labelsize':10.5,'legend.fontsize':8.5,'xtick.labelsize':9,'ytick.labelsize':9,'legend.frameon':False,'axes.titlesize':10.5})
B,O,G,P,K='#0072B2','#D55E00','#009E73','#CC79A7','0.35'
def ttl(a,t): a.set_title(t,loc='left',fontweight='bold')
# ---- Fig 1: several theories fit one distribution (pooled NHANES hip, Chastin et al. deposit)
D={'ACT':{},'REST':{}}
for r in csv.DictReader(open('../data/chastin/distribution_all_cohorts.csv')):
    if r['Cohort']=='NHANES_HIP': D[r['Type']][int(r['Length'])]=float(r['Probability'])
def lb(d):
    e=np.unique(np.round(1.3**np.arange(0,28)).astype(int));x=[];y=[]
    for a,b in zip(e[:-1],e[1:]):
        s=sum(d.get(i,0) for i in range(a,b))
        if s>0:x.append(np.exp(np.log(np.arange(a,b)).mean()));y.append(s/(b-a))
    return np.array(x),np.array(y)
law=lambda t,q:-np.log(t)-np.log1p(np.exp(q[0])*t**1.96)   # exponent published for this cohort
gam=lambda t,q:-q[0]*np.log1p(np.exp(q[1])*t)
inv=lambda t,q:np.log(np.maximum(np.exp(-np.exp(q[0])*t)-np.exp(-np.exp(q[0])*(1+np.exp(q[1]))*t),1e-300))-np.log(t)
cut=lambda t,q:-q[0]*np.log(t)-np.exp(q[1])*t
fig,ax=plt.subplots(1,2,figsize=(7.0,2.9))
S={'REST':[(law,(-9,),'effort law, Eq. (3)',O,'-'),(inv,(-6,5),'constant rates, $1/\\lambda$',B,'--'),(cut,(1,-5),'power law, cutoff',G,':')],'ACT':[(law,(-3,),'effort law, Eq. (3)',O,'-'),(gam,(2.5,0),'constant rates, gamma',B,'--'),(cut,(2.5,-5),'power law, cutoff',G,':')]}
for a,k,t in ((ax[0],'REST','(a) Inactive bouts'),(ax[1],'ACT','(b) Active bouts')):
    x,y=lb(D[k]);a.loglog(x,y,'o',color='k',ms=4,mfc='none')
    T=np.logspace(0,np.log10(x[-1]),200)
    for f,p,l,c,ls in S[k]:
        g=lambda q:np.log(y)-(lambda v:v+(np.log(y)-v).mean())(f(x,q))
        q=least_squares(g,p,x_scale='jac').x;c0=(np.log(y)-f(x,q)).mean();a.loglog(T,np.exp(f(T,q)+c0),color=c,ls=ls,lw=1.6,label=l);r=g(q);print(k,l,q,'R2 %.4f'%(1-(r**2).sum()/((np.log(y)-np.log(y).mean())**2).sum()))
    a.set(xlabel='duration $t$ (min)',ylabel='$P(t)$');ttl(a,t);a.legend(loc='lower left',handlelength=1.8,borderaxespad=.2)
fig.tight_layout(pad=.3,w_pad=1.2);fig.savefig('../figs/fig1.pdf');plt.close()
# ---- Fig 2: split test
X=[np.sqrt(a*b) for a,b in BINS]
def rd(fn):
    R={}
    for l in open(fn):
        v=re.findall(r'(-?\d+\.\d+|nan)\((\d+\.\d+|nan)\)',l)
        if len(v)==5: R[l[:re.search(r'(-?\d+\.\d+|nan)\(',l).start()].strip()]=np.array(v,float)
    return R
s1=rd('../results/split_synthetic.txt');s2=rd('../results/split_synthetic_checks.txt');o=rd('../results/order_nhanes.txt')
fig,ax=plt.subplots(2,2,figsize=(7.0,5.4),sharex=True);ax=ax.ravel()
def ln(a,v,c,m,l,ls='-',**k): a.errorbar(X,v[:,0],v[:,1],color=c,marker=m,ls=ls,ms=4.5,lw=1.4,label=l,**k)
for a in ax: a.axhline(1,color='0.6',lw=.8);a.set_xscale('log')
ln(ax[0],s1['constant rate, one per person (1/rate)'],K,'o','rate fixed per person')
ln(ax[0],s1['constant rate redrawn each spell (1/rate)'],B,'s','rate redrawn, $1/\\lambda$')
ln(ax[0],s1['priority queue L=2 p=.99 rest'],G,'^','priority queue, $L=2$','--')
ln(ax[0],s1['pair L=3 p=.99 active'],P,'D','interacting pair, active','--')
ln(ax[1],s2['effort a=1.86 t*=5 sensitivity per person'],K,'o','per person, $t^*=5$')
ln(ax[1],s2['effort a=1.86 t*=170 sensitivity per bout'],O,'s','per bout, $t^*=170$')
ln(ax[1],s2['effort a=1.86 t*=5 sensitivity per bout'],O,'^','per bout, $t^*=5$','--')
ln(ax[1],s2['effort a=1.86 t*=1 sensitivity per bout'],O,'D','per bout, $t^*=1$',':')
ax[1].axhline(.7742,color='k',lw=1,ls='--')
for a,n in ((ax[2],'active'),(ax[3],'inactive')):
    g=lambda k:next(v for q,v in o.items() if q.split()[0]==n and q.split(None,1)[1]==k)
    ln(a,g('consecutive'),'k','o','consecutive');ln(a,g('shuffled in person-day-hour'),B,'s','shuffled: day and hour','--')
    ln(a,g('shuffled in person-clock hour'),G,'^','shuffled: clock hour','--');ln(a,g('shuffled in person'),O,'D','shuffled: person','--')
for a,t in zip(ax,['(a) Constant rates','(b) Effort','(c) Data, active','(d) Data, inactive']): ttl(a,t);a.legend(loc='upper left',handlelength=1.8,borderaxespad=.2)
for a in ax[2:]: a.set_xlabel('$s=t_1+t_2$ (min)')
for a in ax: a.set_xticks([3,10,30]);a.set_xticklabels(['3','10','30']);a.minorticks_off()
for a in ax[::2]: a.set_ylabel('$D(s)$')
fig.tight_layout(pad=.3,w_pad=1.2,h_pad=.8);fig.savefig('../figs/fig2.pdf');plt.close()
# ---- Fig 3: interference. Synthetic lists: smallest simulated capacity with y above the data (conservative: less interference)
def sec(fn,h): return next(z for z in re.split(r'(?m)^H ',open(fn).read()) if z.startswith(h))
def val(t,k): return tuple(map(float,re.search('(?m)^'+re.escape(k)+r'\s+([+-][\d.]+) \(([\d.]+)\)',t).groups()))
def gh(t,k):
    l=next(z for z in t.split('\n') if z.startswith(k));return [tuple(map(float,z)) for z in re.findall(r'([+-][\d.]+)\(([\d.]+)\)',l)]
t=sec('../results/enron_review.txt','2.0')
E=[('data',val(t,'DATA'),'k','o'),('independent',val(t,'independent, daily sd=0'),B,'s'),('independent, daily',val(t,'independent, daily sd=0.8'),B,'s'),('open, $L_0=5$',val(t,'open L0=5 cap=4'),G,'^'),('open, $L_0=20$',val(t,'open L0=20 cap=1'),G,'^'),
 ('closed, $f=0.3$',val(t,'closed priority keep=0.3 cap=6'),O,'D'),('closed, $f=0.6$',val(t,'closed priority keep=0.6 cap=3'),O,'D')]
def rows(h):
    a=sec('../results/github_open.txt',h+' all');b=sec('../results/github_queue.txt',h+' all');e=h=='8.0';c='1.5' if e else '2.5'
    return [('data',gh(b,'DATA'),'k','o'),('independent',gh(b,'independent (res'),B,'s'),('independent, daily',gh(b,'independent, daily speed sd=0.8'),B,'s'),('open, $L_0=5$',gh(a,'open list L0=5 rate=%s '%('0.5' if e else '1')),G,'^'),('open, $L_0=20$',gh(a,'open list L0=20 rate=0.3'),G,'^'),
     ('closed, 3 servers',gh(b,'priority 3 servers cap=3'),O,'D'),('closed, priority',gh(b,'priority rho=0.5 cap=%s day=0 '%c),O,'D'),('closed, random',gh(b,'random rho=0 cap=%s day=0 '%('2.5')),O,'D')]
fig,ax=plt.subplots(2,2,figsize=(7.0,5.2));ax=ax.ravel()
def dots(a,R,xl):
    a.axvspan(R[0][1][0]-R[0][1][1],R[0][1][0]+R[0][1][1],color='0.9',lw=0);a.axvline(0,color='0.6',lw=.8)
    for i,(n,v,c,m) in enumerate(R): a.errorbar(v[0],-i,xerr=v[1],color=c,marker=m,ms=5,lw=1.4)
    a.set_yticks([-i for i in range(len(R))]);a.set_yticklabels([r[0] for r in R]);a.set_xlabel(xl);a.set_ylim(-len(R)+.4,.6)
dots(ax[0],E,'$\\beta$');ttl(ax[0],'(a) E-mail, $H=2$ h')
for a,h,t in ((ax[1],'8.0','(b) Pull requests, $H=8$ h'),(ax[2],'2.0','(c) Pull requests, $H=2$ h')): dots(a,[(n,v[0],c,m) for n,v,c,m in rows(h)],'$\\beta$');ttl(a,t)
R=rows('8.0');a=ax[3];ttl(a,'(d) Pull requests, $H=8$ h');a.axvline(0,color='0.6',lw=.8)
for i,(n,v,c,m) in enumerate(R):
    a.errorbar(v[1][0],-i+.14,xerr=v[1][1],color=c,marker=m,ms=5,lw=1.4);a.errorbar(v[2][0],-i-.14,xerr=v[2][1],color=c,marker=m,ms=5,mfc='w',lw=1.4)
a.set_yticks([-i for i in range(len(R))]);a.set_yticklabels([r[0] for r in R]);a.set_xlabel('$\\beta_+$ (filled), $\\beta_-$ (empty)')
fig.tight_layout(pad=.3,w_pad=1.,h_pad=.8);fig.savefig('../figs/fig3.pdf');plt.close()
for n,v,c,m in E: print(n,v)
for h in ('8.0','2.0'):
    for r in rows(h): print(h,r[0],r[1][0],r[1][3])
