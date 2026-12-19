import numpy as np, subprocess, matplotlib as mpl
mpl.use('Agg'); import matplotlib.pyplot as plt
from exact import wait, L2, occupation
mpl.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix','font.size':10,
 'axes.labelsize':10.5,'legend.fontsize':8.5,'xtick.labelsize':9,'ytick.labelsize':9,'legend.frameon':False,'axes.titlesize':10.5})
B,O,G,K='#0072B2','#D55E00','#009E73','0.35'
# ---- Fig 1: schematic. Traps ordered by depth, shallowest = highest level
def well(x,U,tilt=0): return sum(-u*np.exp(-((x-i)/.17)**2) for i,u in enumerate(U))
U=np.array([6,5,4.1,3.3,2.6,2.0])/2.;x=np.linspace(-.6,5.6,1500)
fig,ax=plt.subplots(2,1,figsize=(3.4,3.7))
for a,t in zip(ax,['(a) Independent escape: constant depth','(b) Priority queue: depths lowered together']):
    a.set_title(t,loc='left',fontsize=9.5,fontweight='bold');a.axis('off');a.set_xlim(-.6,5.6);a.set_ylim(-3.3,1.45)
ax[0].plot(x,well(x,U),color='0.35',lw=1.3)
for i,l in [(0,.35),(2,.65),(4,1.05)]:
    ax[0].plot(i,-U[i]+.22,'o',color=B,ms=8);ax[0].annotate('',(i,.12+l),(i,.12),arrowprops=dict(arrowstyle='->',color=B,lw=1.4))
ax[0].text(5.5,.95,r'rate $\lambda_j$',ha='right',fontsize=9.5)
ax[1].plot(x,well(x,U),color='0.75',lw=1);s_=.42;ax[1].plot(x,well(x,s_*U),color='0.2',lw=1.3)
for i in (0,1,2): ax[1].plot(i,-s_*U[i]+.2,'o',color=O,ms=8)
ax[1].plot(4,.28,'o',color=O,ms=8);ax[1].annotate('',(4.75,1.1),(4.12,.4),arrowprops=dict(arrowstyle='->',color=O,lw=1.5));ax[1].text(4.2,.95,'$p$',fontsize=10.5)
ax[1].annotate('',(1.6,.95),(1.08,-.6),arrowprops=dict(arrowstyle='->',color=O,lw=1.2,ls=':'));ax[1].text(1.65,.8,'$1-p$',fontsize=9.5)
for a in ax: a.annotate('',(5.5,-3.15),(-.4,-3.15),arrowprops=dict(arrowstyle='->',color='k',lw=.8))
ax[1].text(2.5,-3.02,'trap $j$ (higher priority to the right)',ha='center',va='bottom',fontsize=9,bbox=dict(fc='w',ec='none',pad=1))
ax[0].text(2.5,-3.02,'trap $j$ (shallower to the right)',ha='center',va='bottom',fontsize=9,bbox=dict(fc='w',ec='none',pad=1))
fig.subplots_adjust(0.01,0.01,.99,.94,hspace=.16);fig.savefig('figs/fig1.pdf');fig.savefig('figs/fig1.png',dpi=200);plt.close()
# ---- Fig 2
def mc(M,L,p,T):
    d=np.loadtxt(subprocess.run(['./mc',str(M),str(L),str(p),str(T)],capture_output=True,text=True).stdout.split('\n')[:-1],dtype=float)
    n=d[:,1].sum(); e=np.unique(np.round(np.logspace(0,5,26)).astype(int)); x=[];y=[]
    for a,b in zip(e[:-1],e[1:]):
        s=(d[:,0]>=a)&(d[:,0]<b); c=d[s,1].sum()
        if c>=20: x.append(a if b-a==1 else np.sqrt(a*(b-1))); y.append(c/n/(b-a))
    return np.array(x),np.array(y)
fig,ax=plt.subplots(2,2,figsize=(7.0,4.7)); ax=ax.ravel()
for a,t in zip(ax,['(a) Independent escape','(b) Priority queue','(c) Independent escape, in events','(d) Occupation of the traps']): a.set_title(t,loc='left',fontweight='bold')
t=np.logspace(-1,7,400)
for W,c in [(2,K),(8,G),(14,B)]:
    ax[0].loglog(t,(np.exp(-t*np.exp(-W))-np.exp(-t))/(W*t),color=c,lw=1.6,label=f'$W/k_BT={W}$')
ax[0].loglog([3e1,1e5],[.25/3e1,.25/1e5],'k--',lw=1); ax[0].text(3e2,2.5e-3,r'$t^{-1}$')
ax[0].set(xlabel=r'waiting time $\nu t$',ylabel=r'$P(t)/\nu$',ylim=(1e-11,3),xlim=(.1,1e7)); ax[0].legend(loc='lower left',handlelength=1.2,borderaxespad=.3)
ts=np.unique(np.round(np.logspace(0,5.2,70)).astype(int))
for M,L,c,m in [(1000,2,B,'o'),(1000,10,O,'s'),(30,10,G,'^')]:
    P=wait(M,L,.999,ts)[0]; ax[1].loglog(ts,P,color=c,lw=1.5,label=f'$L={L}$, $M={M}$')
    x,y=mc(M,L,.999,400000000); ax[1].loglog(x,y,m,color=c,ms=4,mfc='none')
ax[1].loglog([5,800],[3e-3/5,3e-3/800],'k--',lw=1); ax[1].text(30,5e-4,r'$\tau^{-1}$')
ax[1].plot([1],[1],'k*',ms=9,label='$L=1$',ls='none')
ax[1].set(xlabel=r'waiting time $\tau$',ylabel=r'$P(\tau)$',ylim=(1e-11,3),xlim=(.8,1.5e5)); 
def logbin(d):
    n=d[:,1].sum(); e=np.unique(np.round(np.logspace(0,6.2,45)).astype(int)); x=[];y=[]
    for a,b in zip(e[:-1],e[1:]):
        c=d[(d[:,0]>=a)&(d[:,0]<b),1].sum()
        if c>=20: x.append(a if b-a==1 else np.sqrt(a*(b-1))); y.append(c/n/(b-a))
    return x,y
for W,c in [(2,K),(8,G),(14,B)]:
    ax[2].loglog(*logbin(np.loadtxt(f'event_time/ev_1000_10_{W}.txt')),color=c,lw=1.6,label=f'$W/k_BT={W}$')
ax[2].loglog([5,500],[.35/5,.35/500],'k--',lw=1); ax[2].text(60,1.2e-2,r'$\tau^{-1}$')
ax[2].set(xlabel=r'waiting time $\tau$',ylabel=r'$P(\tau)$',ylim=(1e-9,2),xlim=(.8,2e3)); ax[2].legend(loc='lower left',handlelength=1.2,borderaxespad=.3)
M,L=1000,300
for p,c in [(.999,B),(.9,O),(.5,G)]:
    ax[3].plot(np.arange(1,M+1)/M,occupation(M,L,p),color=c,lw=1.6,label=f'$p={p}$')
    r=L/M; e=1-p*(1-r); ax[3].plot([0,e,e],[r/e,r/e,0],'k:',lw=1)
from scipy.optimize import brentq
lam=np.exp(-14*(1-np.arange(M)/(M-1)));mu=brentq(lambda v:(1/(1+lam*np.exp(-v))).sum()-L,-60,20)
ax[3].plot(np.arange(1,M+1)/M,1/(1+lam*np.exp(-mu)),color=K,lw=1.6,ls='--',label='escape')
ax[3].set(xlabel='trap $j/M$',ylabel=r'occupation $n_j$',ylim=(0,1.05),xlim=(0,1)); ax[3].legend(loc='upper right')
fig.tight_layout(pad=.15,w_pad=2,h_pad=1.2); fig.savefig('figs/fig2.pdf'); fig.savefig('figs/fig2.png',dpi=150)

# ---- Fig 3: release of atoms (quantum dynamics in realizations/quantum)
Q='realizations/quantum/'
A=np.load(Q+'q3d_Rb87_3_10_10_.npy');Bm=np.load(Q+'q3d_Rb87_3_10_10_1-1.npy');C=np.load(Q+'q3d_Rb87_3_10_10_-11.npy')
cur={(0,0,0):(A,1),(0,0,2):(A,2),(0,0,4):(A,3),(1,0,0):(A,4),(0,0,1):(Bm,1),(0,0,3):(Bm,2),(0,1,0):(C,1),(0,1,2):(C,2)}
l=np.linspace(1.3,-.25,400);c=(l[1:]+l[:-1])/2
def pdf(q):
    a,j=cur[q];return -np.diff(np.interp(-l,-np.concatenate([[1.3],a[:,0]]),np.concatenate([[1],a[:,j]])))/(l[0]-l[1])
fig,ax=plt.subplots(2,1,figsize=(3.4,4.5))
for a,t in zip(ax,['(a) Depth at release','(b) Simulated experiment']):a.set_title(t,loc='left',fontweight='bold')
w=lambda q:(.05/1.05)**(q[0]+q[1])*(.2/1.2)**q[2];W=sum(w(q)*pdf(q) for q in cur)/sum(w(q) for q in cur)
for d,cc,lab in [(pdf((0,0,0)),B,'ground state'),(W,O,'excitations')]:
    mu=(c*d).sum()/d.sum();ax[0].plot(c-mu,d,color=cc,lw=1.6,label=lab)
y=np.linspace(-6,6,1200);z=np.exp(y/2);f=z**3*np.exp(-z)/2;f/=f.sum()*(y[1]-y[0]);ax[0].plot(y-(y*f).sum()*(y[1]-y[0]),f,color=K,lw=1.6,label='no force')
ax[0].set(xlim=(-1.5,1.5),ylim=(0,12),xlabel=r'$\ln U^*-\langle\ln U^*\rangle$',ylabel='probability density');ax[0].legend(loc='upper right',handlelength=1.2)
t=np.unique(np.round(np.logspace(0,3.2,60)).astype(int));ax[1].loglog(t,wait(1000,10,.915,t)[0],color=K,lw=1.6,label='queue')
d=np.loadtxt('event_time/ev_s_14.txt');n_=d[:,1].sum();e=np.unique(np.round(np.logspace(0,3.5,24)).astype(int))
h=np.histogram(d[:,0],e,weights=d[:,1])[0]/n_/np.diff(e);ax[1].loglog(np.where(np.diff(e)==1,e[:-1],np.sqrt(e[:-1]*(e[1:]-1.))),h,color=B,lw=1.4,ls='--',label='independent escape')
x=np.load('event_time/expt_stream.npy');e=np.unique(np.round(np.logspace(0,3.5,24)).astype(int));X=[];Y=[]
for a,b in zip(e[:-1],e[1:]):
    n=((x>=a)&(x<b)).sum()
    if n>4:X.append(a if b-a==1 else np.sqrt(a*(b-1)));Y.append(n/len(x)/(b-a))
ax[1].loglog(X,Y,'o',color=O,ms=4.5,mfc='none',label='simulated experiment')
ax[1].set(xlabel=r'waiting time $\tau$',ylabel=r'$P(\tau)$',ylim=(1e-7,2),xlim=(.9,2.5e3));ax[1].legend(loc='lower left',handlelength=1.2)
fig.align_ylabels(ax);fig.subplots_adjust(left=.165,right=.975,bottom=.092,top=.955,hspace=.42);fig.savefig('figs/fig3.pdf');fig.savefig('figs/fig3.png',dpi=140)
