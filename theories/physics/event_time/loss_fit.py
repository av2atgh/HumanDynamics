import numpy as np
from expt2 import wait
from scipy.optimize import minimize_scalar
def peff(x,M=100,L=10):
    h=np.bincount(np.minimum(x,1500),minlength=1501)[1:1500];t=np.arange(1,1500)
    return minimize_scalar(lambda p:-(h@np.log(wait(M,L,p,t)[0]+1e-300)),bounds=(.8,.999),method='bounded',options=dict(xatol=1e-3)).x
def ks(x,q,M=100,L=10):
    t=np.arange(1,300);return abs(np.array([(x<=j).mean() for j in t])-np.cumsum(wait(M,L,q,t)[0])).max()
