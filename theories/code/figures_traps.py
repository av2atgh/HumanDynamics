"""Fig. 2 of the paper: one array of traps, two mechanisms. Uses exact.py and mc from ../physics; copies the release figure made by ../physics/figures.py."""
import os,sys,subprocess,numpy as np,matplotlib as mpl
mpl.use('Agg');import matplotlib.pyplot as plt
out=os.path.abspath('../figs/fig_traps.pdf');os.chdir('../physics');sys.path.insert(0,'.');sys.dont_write_bytecode=True
from exact import wait
src=open('figures.py').read();exec(src[src.index('def mc('):src.index('fig,ax=plt.subplots(2,2')])
mpl.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix','font.size':9.5,'axes.labelsize':10,'legend.fontsize':8.5,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.frameon':False})
B,O,G,K='#0072B2','#D55E00','#009E73','0.35'
fig,ax=plt.subplots(2,2,figsize=(7.0,4.6),gridspec_kw=dict(height_ratios=[.8,1]));ax=ax.ravel()
for a,t in zip(ax,['(a) Independent escape','(b) Priority queue','(c) Independent escape','(d) Priority queue']):a.set_title(t,loc='left',fontweight='bold',fontsize=10)
U=np.array([6,5,4.1,3.3,2.6,2.0])/2.;x=np.linspace(-.6,5.6,1500);well=lambda U:sum(-u*np.exp(-((x-i)/.17)**2) for i,u in enumerate(U))
for a in ax[:2]:
    a.axis('off');a.set_xlim(-.6,5.6);a.set_ylim(-3.9,1.5);a.annotate('',(5.5,-3.25),(-.4,-3.25),arrowprops=dict(arrowstyle='->',lw=.8))
ax[0].text(2.5,-3.85,'trap $j$ (shallower to the right)',ha='center',fontsize=9);ax[1].text(2.5,-3.85,'trap $j$ (higher priority to the right)',ha='center',fontsize=9)
ax[0].plot(x,well(U),color='0.35',lw=1.3)
for i,l in [(0,.35),(2,.65),(4,1.05)]:
    ax[0].plot(i,-U[i]+.22,'o',color=B,ms=7);ax[0].annotate('',(i,.12+l),(i,.12),arrowprops=dict(arrowstyle='->',color=B,lw=1.4))
ax[0].text(4.2,.8,r'rate $\lambda_j$');s=.42
ax[1].plot(x,well(U),color='0.75',lw=1);ax[1].plot(x,well(s*U),color='0.2',lw=1.3)
for i in (0,1,2):ax[1].plot(i,-s*U[i]+.2,'o',color=O,ms=7)
ax[1].plot(4,.28,'o',color=O,ms=7);ax[1].annotate('',(4.75,1.1),(4.12,.4),arrowprops=dict(arrowstyle='->',color=O,lw=1.5));ax[1].text(4.1,.95,'$p$')
ax[1].annotate('',(1.6,.95),(1.08,-.6),arrowprops=dict(arrowstyle='->',color=O,lw=1.2,ls=':'));ax[1].text(1.65,.8,'$1-p$')
t=np.logspace(-1,7,400)
for W,c in [(2,K),(8,G),(14,B)]:ax[2].loglog(t,(np.exp(-t*np.exp(-W))-np.exp(-t))/(W*t),color=c,lw=1.6,label=f'$W/k_BT={W}$')
ax[2].loglog([3e1,1e5],[.25/3e1,.25/1e5],'k--',lw=1);ax[2].text(3e2,2.5e-3,r'$t^{-1}$')
ax[2].set(xlabel=r'waiting time $\nu t$',ylabel=r'$P(t)/\nu$',ylim=(1e-11,3),xlim=(.1,1e7));ax[2].legend(loc='lower left',handlelength=1.2)
ts=np.unique(np.round(np.logspace(0,5.2,70)).astype(int))
for M,L,c,m in [(1000,2,B,'o'),(1000,10,O,'s'),(30,10,G,'^')]:
    ax[3].loglog(ts,wait(M,L,.999,ts)[0],color=c,lw=1.5);X,Y=mc(M,L,.999,400000000);ax[3].loglog(X,Y,m,color=c,ms=4,mfc='none',label=f'$L={L}$, $M={M}$')
ax[3].loglog([5,800],[3e-3/5,3e-3/800],'k--',lw=1);ax[3].text(30,5e-4,r'$\tau^{-1}$');ax[3].plot([1],[1],'k*',ms=9,label='$L=1$',ls='none')
ax[3].set(xlabel=r'waiting time $\tau$ (cycles)',ylabel=r'$P(\tau)$',ylim=(1e-11,3),xlim=(.8,1.5e5));ax[3].legend(loc='lower left',handlelength=1)
fig.tight_layout(pad=.3,w_pad=1.5,h_pad=.8);fig.savefig(out)
import shutil;shutil.copy('figs/fig3.pdf',os.path.join(os.path.dirname(out),'fig_release.pdf'))
