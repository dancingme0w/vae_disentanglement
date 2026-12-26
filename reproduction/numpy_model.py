"""Frozen Gaussian checkpoint inference on NumPy."""

from collections import OrderedDict
import io
import pickle
import zipfile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class StateReader(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ('collections', 'OrderedDict'): OrderedDict,
            ('torch', 'FloatStorage'): np.dtype('<f4'),
            ('torch', 'ByteStorage'): np.dtype('u1'),
            ('torch._utils', '_rebuild_tensor_v2'): self.tensor_record,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f'Unexpected checkpoint global: {module}.{name}')
        return allowed[module, name]

    @staticmethod
    def tensor_record(storage, offset, shape, strides, requires_grad, hooks):
        return storage, offset, shape, strides

    def persistent_load(self, record):
        kind, dtype, storage_id, _, length = record
        if kind != 'storage' or not str(storage_id).isdigit():
            raise pickle.UnpicklingError('Unexpected storage identifier')
        return dtype, storage_id, length


def load_model(path, alpha, beta, gamma, seed, *, steps=20_000):
    with zipfile.ZipFile(path/'latest.pt') as archive:
        descriptor = next(name for name in archive.namelist() if name.endswith('/data.pkl'))
        prefix = descriptor.removesuffix('data.pkl')
        state = StateReader(io.BytesIO(archive.read(descriptor))).load()
        c = state['config']
        assert (state['step'], c['architecture'], c['ccvae_alpha'],
                c['ccvae_kl_weight'], c['tc_weight'], c['seed']) == (
                    steps, 'ccvae_manuscript', alpha, beta, gamma, seed)
        out = {}
        for name, (record, offset, shape, strides) in state['model'].items():
            dtype, storage_id, length = record
            raw = archive.read(f'{prefix}data/{storage_id}')
            assert len(raw) == length*dtype.itemsize
            out[name] = np.ndarray(
                shape, dtype=dtype, buffer=raw, offset=offset*dtype.itemsize,
                strides=tuple(s*dtype.itemsize for s in strides),
            ).copy()
        return out


def render(seed, count):
    rng = np.random.default_rng(seed)
    factors = rng.standard_normal((count,4), dtype=np.float32)
    sy,sx,ty,tx = factors.T[:,:,None,None]
    axis = np.arange(64, dtype=np.float32)
    dy = axis[None,:,None] - (32 + 6.4*ty)
    dx = axis[None,None,:] - (32 + 6.4*tx)
    return (((dy/(10*np.exp(.2*sy)))**2+(dx/(10*np.exp(.2*sx)))**2)<=1).astype(np.float32)[:,None], factors


def encode(x, params):
    kernels = []
    for i in (0,2,4,6):
        w = params[f'encoder.{i}.weight']
        kernels.append((w.reshape(len(w),-1).T.copy(),params[f'encoder.{i}.bias']))
    w5, b5 = params['encoder.9.weight'], params['encoder.9.bias']
    w6, b6 = params['blocks.0.mean.weight'], params['blocks.0.mean.bias']
    w7, b7 = params['blocks.0.log_variance.weight'], params['blocks.0.log_variance.bias']
    result = []
    for start in range(0,len(x),64):
        features = x[start:start+64]
        for weight,bias in kernels:
            padded = np.pad(features,((0,0),(0,0),(1,1),(1,1)))
            windows = sliding_window_view(padded,(4,4),axis=(2,3))[:,:,::2,::2]
            n, c, h, w, _, _ = windows.shape
            cols = windows.transpose(0,2,3,1,4,5).reshape(n*h*w,c*16)
            features = np.maximum(cols @ weight + bias, 0).reshape(n,h,w,len(bias)).transpose(0,3,1,2)
        features = np.maximum(features.reshape(len(features),-1)@w5.T+b5,0)
        result.append(np.concatenate((features@w6.T+b6,features@w7.T+b7),axis=1))
    return np.split(np.concatenate(result),2,axis=1)


def decode(code,p):
    w,b=p['decoder.0.weight'],p['decoder.0.bias']
    features=np.maximum(code@w.T+b,0)
    w,b=p['decoder.2.weight'],p['decoder.2.bias']
    features=np.maximum(features@w.T+b,0).reshape(-1,64,4,4).transpose(0,2,3,1)
    for layer in (5,7,9,11):
        w,b=p[f'decoder.{layer}.weight'],p[f'decoder.{layer}.bias']
        n,h,l,in_channels=features.shape
        canvas=np.zeros((n,2*h+2,2*l+2,len(b)),dtype=np.float32)
        flat=features.reshape(-1,in_channels)
        for i in range(4):
            for j in range(4):
                project=(flat @ np.ascontiguousarray(w[:,:,i,j])).reshape(n,h,l,len(b))
                canvas[:,i:i+2*h:2,j:j+2*l:2]+=project
        features=canvas[:,1:-1,1:-1]+b
        if layer!=11: np.maximum(features,0,out=features)
    return features[...,0]
