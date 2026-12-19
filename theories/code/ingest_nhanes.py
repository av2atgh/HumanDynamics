"""Stream NHANES PAXRAW xpt from zip -> per-person minute counts (npz: seqn, start index, counts, hour, minute, day, ok)."""
import sys,zipfile,struct,numpy as np
src,dst=sys.argv[1:3]
z=zipfile.ZipFile(src); f=z.open(z.namelist()[0])
h=f.read(800)
ns=None
buf=h
while b'NAMESTR HEADER' not in buf: buf+=f.read(80)
i=buf.index(b'HEADER RECORD*******NAMESTR'); nv=int(buf[i+54:i+58]); 
need=i+80+((nv*140+79)//80)*80+80
buf+=f.read(need-len(buf)); p=i+80; V=[]
for j in range(nv):
    r=buf[p+140*j:p+140*(j+1)]; V.append((r[8:16].decode().strip(),struct.unpack('>h',r[4:6])[0],struct.unpack('>i',r[84:88])[0]))
assert b'OBS' in buf[need-80:need],buf[need-80:need]
R=sum(v[1] for v in V); print(V,R,flush=True)
off={n:(o,l) for n,l,o in V}
def num(a,n):
    o,l=off[n]; b=a[:,o:o+l].astype(np.int64); m=np.zeros(len(a))
    for k in range(1,l): m+=b[:,k]*256.0**(-k)
    e=(b[:,0]&127)-64; v=m*16.0**e; v[b[:,0]&128>0]*=-1; return v
out=[];rest=b''
while True:
    c=f.read(R*2_000_000-len(rest)); 
    if not c: break
    c=rest+c; n=len(c)//R; rest=c[n*R:]; a=np.frombuffer(c,np.uint8,n*R).reshape(n,R)
    a=a[a[:,off['SEQN'][0]]!=32]
    out.append(np.stack([num(a,'SEQN').astype(np.int32),num(a,'PAXN').astype(np.int32),(num(a,'PAXHOUR')*60+num(a,'PAXMINUT')).astype(np.int32),np.clip(num(a,'PAXINTEN'),0,40000).astype(np.int32),((num(a,'PAXSTAT')==1)&(num(a,'PAXCAL')==1)).astype(np.int32),num(a,'PAXDAY').astype(np.int32)],1))
x=np.concatenate(out); print(x.shape,x[:3],len(np.unique(x[:,0])),np.percentile(x[:,3],[50,90,99,99.9]))
np.save(dst,x)
