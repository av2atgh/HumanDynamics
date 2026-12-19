import re,matplotlib as mpl;mpl.use('Agg');import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix','font.size':9.5,'axes.labelsize':10,'legend.frameon':False,'legend.fontsize':8.5})
t=open('../results/atus_interaction.txt').read();a,b=t.split('== joint with anyone')[1].split('== joint without children')
K=['eating','shopping','television','housework','food prep.','travel']
v=lambda s,k:tuple(map(float,re.search('(?m)^'+re.escape(k)+r' +persons +\d+ +mean ln\(joint/alone\) ([+-][\d.]+) \(([\d.]+)\)',s).groups()))
m=[float(z) for z in re.findall(r'ln ratio ([+-][\d.]+)',b)];f=lambda s:v(s,'')
fig,ax=plt.subplots(figsize=(3.4,2.6));ax.axvline(0,color='0.6',lw=.8)
for i,k in enumerate(K):
    for s,d,mf,l in ((a,.13,'k','with anyone'),(b,-.13,'w','without children')):
        x,e=v(s,k);ax.errorbar(x,-i+d,xerr=e,color='k',marker='o',ms=5,mfc=mf,label=l if i==0 else None);print(k,l,x,e)
ax.axvspan(min(m),max(m),color='#D55E00',alpha=.25,lw=0);ax.text(-1.8,-2.5,'interacting\npair',ha='center',va='center',color='#D55E00')
ax.set_yticks([-i for i in range(len(K))]);ax.set_yticklabels([k if k[-1]!='.' else 'food preparation' for k in K]);ax.set_xlabel('$\\langle\\ln(t_{\\rm joint}/t_{\\rm alone})\\rangle$');ax.set_xlim(-3,.9);ax.set_ylim(-5.6,.6);ax.legend(loc='lower left',handlelength=1,borderaxespad=.2)
fig.tight_layout(pad=.2);fig.savefig('../figs/fig_diaries.pdf');print(min(m),max(m))
