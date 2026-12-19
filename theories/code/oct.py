import sys,csv,math
D={}
for r in csv.DictReader(open(sys.argv[1])):
    try:D.setdefault((r['Type'],r['Cohort']),{})[int(r['Length'])]=float(r['Probability'])
    except ValueError:pass
for k in sorted(D):
    e=[2**j for j in range(10)];w=[sum(D[k].get(i,0) for i in range(a,b))/(b-a) for a,b in zip(e,e[1:])]
    print(k,*['%.2f'%math.log2(a/b) if b>0 and a>0 else '-' for a,b in zip(w,w[1:])],'P1=%.2f'%D[k][1])
