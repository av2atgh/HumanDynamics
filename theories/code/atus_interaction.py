"""Interaction test on the American Time Use Survey 2010-2019 (one diary day per person).
Model: a joint activity needs both persons, so it stops when either stops: shorter than the same activity alone, all else equal.
Data: within a person-day, same activity code, one episode alone and one joint with adults -> sign and log-ratio of the durations.
Person and activity are controlled; order is controlled by averaging alone-first and joint-first; time of day by a matched variant."""
import pandas as pd,numpy as np,contextlib,io
D='../data/atus/'
KIDS=[22,27,40,52,57]
# official BLS multi-year files: atusact-0325.zip and atuswho-0325.zip from https://www.bls.gov/tus/data.htm, unpacked in data/atus/bls
A=pd.read_csv(D+'bls/atusact-0325/atusact_0325.dat',usecols=['TUCASEID','TUACTIVITY_N','TUACTDUR24','TRCODEP','TUSTARTTIM'],dtype={'TRCODEP':str}).rename(columns={'TRCODEP':'TRCODE'});A['TRCODE']=A.TRCODE.str.zfill(6)
W=pd.read_csv(D+'bls/atuswho-0325/atuswho_0325.dat',usecols=['TUCASEID','TUACTIVITY_N','TUWHO_CODE'])
A['year']=A.TUCASEID//10**10;W['year']=W.TUCASEID//10**10;F=[]
for y in range(2010,2020):
    a=A[A.year==y];w=W[W.year==y].copy()
    w['al']=w.TUWHO_CODE.isin([18,19]);w['jo']=w.TUWHO_CODE>=20;w['ki']=w.TUWHO_CODE.isin(KIDS)
    s=w.groupby(['TUCASEID','TUACTIVITY_N']).agg(alone=('al','all'),joint=('jo','any'),kids=('ki','any')).reset_index()
    m=a.merge(s,on=['TUCASEID','TUACTIVITY_N']);F.append(m)
    print(y,'persons',a.TUCASEID.nunique(),'episodes',len(a),'alone %.2f joint %.2f'%(m.alone.mean(),m.joint.mean()),flush=True)
d=pd.concat(F)
d['h']=d.TUSTARTTIM.str[:2].astype(int);last=d.groupby('TUCASEID').TUACTIVITY_N.transform('max');d=d[(d.TUACTIVITY_N>1)&(d.TUACTIVITY_N<last)]  # complete episodes
d=d[(d.alone|d.joint)]
GR={'all':'','eating':'1101','television':'120303','housework':'02','food prep.':'0202','shopping':'07','work':'05','travel':'18','leisure':'12','socializing/relaxing':'1203','sports':'13'}
def test(x,hmax=None):
    """all alone/joint pairs of same code within a person-day; equal weight per person"""
    x=x[['TUCASEID','TRCODE','TUACTIVITY_N','TUACTDUR24','h','joint']];A=x[~x.joint];J=x[x.joint];p=A.merge(J,on=['TUCASEID','TRCODE'],suffixes=('a','j'))
    if hmax is not None: p=p[(p.ha-p.hj).abs()<=hmax]
    p['lr']=np.log(p.TUACTDUR24j/p.TUACTDUR24a);p['sg']=np.sign(p.lr);p['f']=p.TUACTIVITY_Na<p.TUACTIVITY_Nj
    q=p.groupby(['f','TUCASEID'])[['lr','sg']].mean();out=[]
    for c in ('lr','sg'):
        e=[q.loc[f][c] for f in (True,False)];out+=[np.mean([v.mean() for v in e]),.5*np.sqrt(sum(v.var()/len(v) for v in e))]
    return p.TUCASEID.nunique(),out
for nm,sub in (('joint with anyone',d),('joint without children',d[~d.kids])):
    print('==',nm)
    for k,c in GR.items():
        x=sub[sub.TRCODE.str.startswith(c)]
        for hm in (None,3):
            n,o=test(x,hm);print('%-22s %-8s persons %6d  mean ln(joint/alone) %+.3f (%.3f)   P(longer)-P(shorter) %+.3f (%.3f)'%(k,'' if hm is None else '<=3 h',n,*o))
with contextlib.redirect_stdout(io.StringIO()): import split_synth as ss
from split import runs
print('== model: mean duration of the interacting task, pair vs single')
for L in (2,3,5):
    for p in (.8,.9,.97,.99):
        m=[]
        for pair in (False,True):
            o=ss.queue(L,p,1,20000,100,pair);v=np.concatenate([(lambda r:r[1][r[2]==1])(runs(z)) for z in o]);m.append(v.mean())
        print('L=%d p=%g single %.2f pair %.2f ln ratio %+.2f'%(L,p,*m,np.log(m[1]/m[0])))
