"""Fixed-radius rendering and axial-angle evaluation on Gaussian checkpoints."""

import numpy as np
from scipy.special import expit

from .numpy_model import decode, encode
from .rbf import rb

ANGLE_RANGE = np.float32(np.pi / 2)
RATIO_MIN = 1.5
Y, X = np.indices((64, 64), dtype=np.float32)


def factors(rng, count):
    output = rng.standard_normal((count,4), dtype=np.float32)
    output[:,1] = 0
    angle = rng.random(count, dtype=np.float32) * ANGLE_RANGE
    return np.column_stack([output, angle])


def render(f):
    scale_y, _, pos_y, pos_x, angle = f.T[:, :, None, None]
    dy = Y - (32 + 6.4*pos_y)
    dx = X - (32 + 6.4*pos_x)
    local_y = np.cos(angle)*dy - np.sin(angle)*dx
    local_x = np.sin(angle)*dy + np.cos(angle)*dx
    return (((local_y/(10*np.exp(.2*scale_y)))**2 + (local_x/10)**2) <= 1).astype(np.float32)[:,None]


def draw_clear(seed, n):
    f = factors(np.random.default_rng(seed), 40*n)
    return f[np.exp(.2*np.abs(f[:,0])) >= RATIO_MIN][:n]


def phase(f):
    return np.remainder(f[:,4] + (f[:,0] > 0)*ANGLE_RANGE, np.pi)


def target(f):
    a = phase(f)
    return np.column_stack([np.cos(2*a), np.sin(2*a)])


def angular_mae(output, f):
    estimate = .5*np.arctan2(output[:,1], output[:,0])
    return float(np.rad2deg(np.abs((estimate-phase(f)+np.pi/2)%np.pi-np.pi/2)).mean())


def posterior_draw(images, weights, noise):
    loc, logvar = encode(images, weights)
    return loc + np.exp(.5*logvar)*noise


def fit_predict(fit, test, y, cols, *, nonlinear):
    fit = fit[:, cols]
    test = test[:, cols]
    center, scale = fit.mean(axis=0), fit.std(axis=0)
    fit, test = (fit-center)/scale, (test-center)/scale
    if nonlinear:
        return rb(fit, test, y)
    a = np.column_stack([np.ones(len(fit)), fit])
    b = np.column_stack([np.ones(len(test)), test])
    return b @ np.linalg.lstsq(a, y, rcond=None)[0]


def batched_decode(z, weights):
    return np.concatenate([expit(decode(z[i:i+32], weights)) for i in range(0,len(z),32)])


def geometry(probabilities):
    mask=probabilities>=.5
    area=mask.sum(axis=(-2,-1))
    x=(mask*X).sum(axis=(-2,-1))/np.maximum(area,1)
    y=(mask*Y).sum(axis=(-2,-1))/np.maximum(area,1)
    dx=X-x[:,None,None]
    dy=Y-y[:,None,None]
    vx=(mask*dx**2).sum(axis=(-2,-1))
    vy=(mask*dy**2).sum(axis=(-2,-1))
    cov=(mask*dx*dy).sum(axis=(-2,-1))
    gap=np.hypot(vx-vy,2*cov)
    return .5*np.arctan2(2*cov,vx-vy), (area>=6)&(gap/np.maximum(vx+vy,1e-12)>=.15)
