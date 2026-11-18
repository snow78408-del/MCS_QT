"""Feedback updates an augmented output model; this module never sets flows."""
from __future__ import annotations

from dataclasses import asdict,dataclass
import math

import numpy as np


@dataclass(frozen=True)
class ModelObserverSettings:
    transient_tau_s: float = 60.
    bias_walk_std_um_per_10s: float = .08
    transient_stationary_std_um: float = .35
    correction_limit_um: float = 20.
    innovation_limit_um: float = 3.
    mean_noise_floor_um: float = .25

    def __post_init__(self) -> None:
        if (not all(math.isfinite(v) and v>0 for v in asdict(self).values())
                or not 2<=self.transient_tau_s<=300 or self.correction_limit_um>20
                or self.innovation_limit_um>10 or self.bias_walk_std_um_per_10s>2
                or self.transient_stationary_std_um>5 or not .001<=self.mean_noise_floor_um<=5):
            raise ValueError('finite bounded model-observer priors required')


class OutputModelObserver:
    """Two residual states: persistent bias and an exponentially decaying term.

    The covariances are declared observer priors, not measured pump parameters.
    Measurement equations describe period means, with a Joseph-form covariance
    update. Robust innovation limiting retains the original measurement in logs.
    """

    def __init__(self,settings: ModelObserverSettings | None = None) -> None:
        self.settings=settings or ModelObserverSettings()
        self.state=np.zeros(2)
        self.covariance=np.diag([1.,.25])
        self.updated_at: float | None = None
        self.last_update: dict = {}

    @property
    def bias_um(self) -> float:return float(self.state[0])

    def observe(self,start: float,end: float,residual_um: float,mean_noise_um: float,
                *,transient_uncertainty_um: float = 0.) -> None:
        if (not all(math.isfinite(v) for v in (start,end,residual_um,mean_noise_um,transient_uncertainty_um))
                or not start<end or mean_noise_um<=0
                or transient_uncertainty_um<0
                or self.updated_at is not None and start<self.updated_at-1e-7):
            raise ValueError('fresh finite period-mean residual required')
        settings=self.settings;duration=end-start
        dt=duration if self.updated_at is None else end-self.updated_at
        decay=math.exp(-dt/settings.transient_tau_s)
        transition=np.diag([1.,decay])
        process=np.diag([settings.bias_walk_std_um_per_10s**2*dt/10.,
            settings.transient_stationary_std_um**2*(1-decay**2)])
        state=transition@self.state;prior=transition@self.covariance@transition.T+process
        # State is represented at the window end. For a decaying mode its
        # window mean is larger than its value at that last instant.
        observation=np.array([1.,settings.transient_tau_s/duration*math.expm1(duration/settings.transient_tau_s)])
        predicted=float(observation@state);innovation=residual_um-predicted
        variance=max(settings.mean_noise_floor_um,mean_noise_um)**2
        spread=float(observation@prior@observation+variance)
        robust_scale=max(1.,abs(innovation)/(3*math.sqrt(spread)))
        variance*=robust_scale**2
        denominator=float(observation@prior@observation)+variance
        gain=prior@observation/denominator
        # Unsettled inputs can explain a residual without a permanent offset.
        # Reduce only bias learning; inflating transient process noise would
        # also amplify the response to short period-to-period fluctuations.
        bias_authority=variance/(variance+transient_uncertainty_um**2)
        gain[0]*=bias_authority
        limited=float(np.clip(innovation,-settings.innovation_limit_um,settings.innovation_limit_um))
        state+=gain*limited
        state=np.clip(state,-settings.correction_limit_um,settings.correction_limit_um)
        remainder=np.eye(2)-np.outer(gain,observation)
        covariance=remainder@prior@remainder.T+variance*np.outer(gain,gain)
        self.state=state;self.covariance=(covariance+covariance.T)/2;self.updated_at=end
        self.last_update=dict(window_start=start,window_end=end,raw_residual_um=residual_um,
            prior_residual_um=predicted,innovation_um=innovation,limited_innovation_um=limited,
            measurement_noise_um=math.sqrt(variance),gain=gain.tolist(),
            transient_uncertainty_um=transient_uncertainty_um,bias_learning_authority=bias_authority)

    def forecast_at(self,times) -> np.ndarray:
        times=np.asarray(times,float)
        if not np.isfinite(times).all():raise ValueError('finite model forecast times required')
        if self.updated_at is None:return np.zeros_like(times)
        if np.any(times<self.updated_at-1e-7):raise ValueError('model feedback cannot revise past predictions')
        result=self.state[0]+self.state[1]*np.exp(-np.maximum(times-self.updated_at,0.)/self.settings.transient_tau_s)
        return np.clip(result,-self.settings.correction_limit_um,self.settings.correction_limit_um)

    def forecast_window(self,start: float,end: float) -> float:
        if not math.isfinite(start) or not math.isfinite(end) or not start<end:
            raise ValueError('ordered finite forecast window required')
        # Integrate the same bounded state prediction used by MPC.
        nodes,weights=np.polynomial.legendre.leggauss(8)
        return float(weights@self.forecast_at((start+end)/2+(end-start)*nodes/2)/2)

    @property
    def evidence(self) -> dict:
        return dict(kind='persistent_bias_plus_decaying_residual',settings=asdict(self.settings),
            state_um=self.state.tolist(),covariance=self.covariance.tolist(),updated_at=self.updated_at,
            last_update=dict(self.last_update),independent_channel_gains_identified=False,
            physical_parameters_identified=False)
