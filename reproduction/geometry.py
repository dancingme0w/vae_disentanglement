"""Image geometry and local decoder sensitivity for axis-aligned ellipses."""

import numpy as np
from scipy.special import expit

from .numpy_model import decode

y, x = np.indices((64, 64), dtype=np.float32)


def targets(factors):
    sy,sx,ty,tx=factors.T
    return np.column_stack([tx,.2*(sx-sy),ty,.2*(sx+sy)])


def decode_images(z,weights):
    return np.concatenate([expit(decode(z[i:i+32],weights)) for i in range(0,len(z),32)])


def shapes(p):
    mass=p.sum(axis=(-2,-1))
    cx=(p*x).sum(axis=(-2,-1))/mass
    cy=(p*y).sum(axis=(-2,-1))/mass
    vx=(p*(x-cx[...,None,None])**2).sum(axis=(-2,-1))/mass
    vy=(p*(y-cy[...,None,None])**2).sum(axis=(-2,-1))/mass
    return np.stack([(cx-32)/6.4,.5*np.log(vx/vy),(cy-32)/6.4,.5*np.log(vx*vy/625)],axis=-1)


def jacobians(z,weights,standardization,step):
    offsets=(np.eye(5,dtype=np.float32)*standardization*step)[None,:,:]
    endpoints=np.stack((z[:,None,:]+offsets,z[:,None,:]-offsets),axis=2)
    measurements=shapes(decode_images(endpoints.reshape(-1,5).astype(np.float32),weights)).reshape(len(z),5,2,4)
    return np.transpose((measurements[:,:,0]-measurements[:,:,1])/(2*step),(0,2,1))


def projection(fit_jac,test_jac,cols,n_axis):
    a=fit_jac[:,cols,:]
    b=test_jac[:,cols,:]
    factor_rms=(np.mean(np.sum(a*a,axis=-1),axis=0)**.5)[None,:,None]
    a=(a/factor_rms).reshape(-1,5)
    b=(b/factor_rms).reshape(-1,5)
    _,singular,axes=np.linalg.svd(a,full_matrices=False)
    plane=axes[:n_axis].T
    coverage=float(np.sum((b@plane)**2)/np.sum(b**2))
    return plane,coverage,(singular**2/np.sum(singular**2)).tolist()
