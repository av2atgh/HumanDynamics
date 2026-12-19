"""Pooled bout distribution of this analysis (NHANES hip 2003-06) against the one deposited by Chastin et al. for the same cohort."""
import csv,numpy as np
src=open('split_nhanes.py').read();exec(src[:src.index("SG=[")])
A={0:[],1:[]}
for w in 'CD':
    for _,c in segs(load(w)):
        _,L,S=runs((c>=2020).astype(int))
        for k in (0,1): A[k].append(L[S==k])
for k,t in ((1,'ACT'),(0,'REST')):
    v=np.concatenate(A[k]);p={int(r['Length']):float(r['Probability']) for r in csv.DictReader(open('../data/chastin/distribution_all_cohorts.csv')) if r['Cohort']=='NHANES_HIP' and r['Type']==t}
    print(t,'n',len(v));print('  bin   here     deposit')
    for a,b in ((1,1),(2,2),(3,4),(5,8),(9,16),(17,32),(33,60)): print('  %d-%d  %.4f  %.4f'%(a,b,((v>=a)&(v<=b)).mean(),sum(p.get(i,0) for i in range(a,b+1))))
