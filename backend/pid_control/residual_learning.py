"""Causal small-data output-residual forecasting; no actuator or model authority."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import numpy as np


class ResidualHistory:
    def __init__(self):
        self.rows=deque(maxlen=4);self.ema=None

    def add(self,timestamp,residual):
        if (not math.isfinite(timestamp) or not math.isfinite(residual)
                or self.rows and timestamp<=self.rows[-1][0]):
            raise ValueError('finite causal residual observations required')
        self.rows.append((float(timestamp),float(residual)))
        self.ema=float(residual) if self.ema is None else .7*self.ema+.3*residual

    def features(self,*,nominal_change=0.,horizon_s=10.):
        if len(self.rows)<3 or not all(math.isfinite(v) for v in (nominal_change,horizon_s)) or horizon_s<=0:
            raise ValueError('three past residuals and a finite positive horizon required')
        times=np.array([r[0] for r in self.rows]);values=np.array([r[1] for r in self.rows])
        slopes=np.diff(values)/np.diff(times)*10.
        return np.array([values[-1],self.ema,slopes[-1],slopes[-2],np.std(values),nominal_change,horizon_s/10.])


@dataclass
class LearnedResidual:
    mean: np.ndarray
    scale: np.ndarray
    y_mean: float
    y_scale: float
    coefficients: np.ndarray
    hidden_weights: np.ndarray | None = None
    hidden_bias: np.ndarray | None = None
    output_weights: np.ndarray | None = None
    output_bias: float = 0.
    nominal_kind: str = 'unspecified'

    def predict_increment(self,x):
        x=np.asarray(x,float)
        if x.shape[-1]!=7 or not np.isfinite(x).all():raise ValueError('finite seven-feature query required')
        z=(x-self.mean)/self.scale
        y=z@self.coefficients
        if self.hidden_weights is not None:
            y+=np.tanh(z@self.hidden_weights.T+self.hidden_bias)@self.output_weights+self.output_bias
        return self.y_mean+self.y_scale*y

    def to_dict(self):
        return dict(schema='causal-output-residual-v1',mean=self.mean.tolist(),scale=self.scale.tolist(),
            y_mean=self.y_mean,y_scale=self.y_scale,coefficients=self.coefficients.tolist(),
            hidden_weights=None if self.hidden_weights is None else self.hidden_weights.tolist(),
            hidden_bias=None if self.hidden_bias is None else self.hidden_bias.tolist(),
            output_weights=None if self.output_weights is None else self.output_weights.tolist(),
            output_bias=self.output_bias,nominal_kind=self.nominal_kind,
            output_unit='conditional_diameter_um',control_authorized=False)

    @classmethod
    def from_dict(cls,data):
        if (data.get('schema')!='causal-output-residual-v1' or data.get('control_authorized') is not False
                or data.get('output_unit')!='conditional_diameter_um'):
            raise ValueError('unsupported residual model')
        arrays={k:None if data[k] is None else np.asarray(data[k],float)
                for k in ('mean','scale','coefficients','hidden_weights','hidden_bias','output_weights')}
        if (any(arrays[k].shape!=(7,) for k in ('mean','scale','coefficients'))
                or any(not np.isfinite(v).all() for v in arrays.values() if v is not None)
                or np.any(arrays['scale']<=0)
                or not all(math.isfinite(data[k]) for k in ('y_mean','y_scale','output_bias')) or data['y_scale']<=0):
            raise ValueError('invalid residual model coefficients or scaling')
        if arrays['hidden_weights'] is not None:
            h=arrays['hidden_weights']
            if h.ndim!=2 or not 1<=len(h)<=8 or h.shape[1]!=7 or arrays['hidden_bias'] is None or arrays['output_weights'] is None or arrays['hidden_bias'].shape!=(len(h),) or arrays['output_weights'].shape!=(len(h),):
                raise ValueError('invalid residual network shape')
        elif arrays['hidden_bias'] is not None or arrays['output_weights'] is not None:
            raise ValueError('incomplete residual network')
        return cls(**arrays,y_mean=data['y_mean'],y_scale=data['y_scale'],output_bias=data['output_bias'],
            nominal_kind=str(data.get('nominal_kind','unspecified')))


def fit_residual(x,y,weights,*,ridge=1.,width=0,epochs=150,seed=101):
    x=np.asarray(x,float);y=np.asarray(y,float);weights=np.asarray(weights,float)
    if (x.ndim!=2 or x.shape[1]!=7 or y.shape!=(len(x),) or weights.shape!=(len(x),)
            or len(x)<8 or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.isfinite(weights).all() or np.any(weights<=0) or not math.isfinite(ridge) or ridge<=0
            or width not in (0,4,8) or epochs<1):
        raise ValueError('finite nonempty source-group weighted training data required')
    w=weights/weights.sum();mean=w@x;scale=np.maximum(np.sqrt(w@((x-mean)**2)),.05)
    center=float(w@y);spread=max(.1,float(np.sqrt(w@((y-center)**2))))
    z=(x-mean)/scale;target=(y-center)/spread
    coef=np.linalg.solve(z.T@(w[:,None]*z)+ridge*np.eye(7),z.T@(w*target))
    model=LearnedResidual(mean,scale,center,spread,coef)
    if not width:return model
    import torch
    torch.set_num_threads(2)
    # Local seeded RNG, not a mutation of the caller's training random stream.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        network=torch.nn.Sequential(torch.nn.Linear(7,width),torch.nn.Tanh(),torch.nn.Linear(width,1)).double()
        torch.nn.init.zeros_(network[-1].weight);torch.nn.init.zeros_(network[-1].bias)
        tx=torch.tensor(z,dtype=torch.double);ty=torch.tensor(target-z@coef,dtype=torch.double)
        tw=torch.tensor(w,dtype=torch.double);opt=torch.optim.AdamW(network.parameters(),lr=.005,weight_decay=.1)
        for _ in range(epochs):
            opt.zero_grad();pred=network(tx).ravel()
            loss=(tw*((pred-ty)**2+.5*pred**2)).sum()
            if not torch.isfinite(loss):raise ValueError('nonfinite residual training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(network.parameters(),1.);opt.step()
        model.hidden_weights=network[0].weight.detach().numpy().copy()
        model.hidden_bias=network[0].bias.detach().numpy().copy()
        model.output_weights=network[2].weight.detach().numpy().ravel().copy()
        model.output_bias=float(network[2].bias.detach()[0])
    return model
