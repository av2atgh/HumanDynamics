import re
src=open('noise1d.py').read().split("for S,Sx in")[0];exec(src)
for sp in (10.,30.,100.):
    for S,Sx in [(0,0),(1e-10,0),(1e-9,0),(0,1e-24),(0,1e-23),(0,1e-22)]:
        print('speed %g S=%g Sx=%g mean %.4f sd %.4f'%((sp,S,Sx)+run(S,Sx,speed=sp,R=96 if S or Sx else 1,seed=3)),flush=True)
