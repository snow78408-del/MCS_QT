"""Bounded restart residual predictions; not a pressure calibration."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class RestartResidualModel:
    amplitude_um: float
    tau_s: float
    activity_scale_ul_min: float = .25
    maximum_total_um: float = 5.

    def __post_init__(self) -> None:
        if (not all(math.isfinite(x) for x in (self.amplitude_um,self.tau_s,
                self.activity_scale_ul_min,self.maximum_total_um))
                or abs(self.amplitude_um)>5 or not 2<=self.tau_s<=120
                or not 0<self.activity_scale_ul_min<=1 or not 0<self.maximum_total_um<=5):
            raise ValueError('finite bounded experimental restart residual required')

    def kernel(self, elapsed: np.ndarray) -> np.ndarray:
        elapsed=np.asarray(elapsed,float)
        return np.where(elapsed>=0,self.amplitude_um*np.exp(-np.maximum(elapsed,0)/self.tau_s),0.)

    def activity(self, moves: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
        """Smooth plan activation and analytic derivative, in request units.

        A final encoded first-move comparison treats an actual restart as a
        full event; this smooth surrogate is only for continuous optimization.
        """
        moves=np.asarray(moves,float)
        if moves.ndim!=2 or moves.shape[1]!=2 or not np.isfinite(moves).all():
            raise ValueError('finite two-channel plan increments required')
        squared=np.sum(moves*moves,axis=1);scale2=self.activity_scale_ul_min**2
        return squared/(squared+scale2),2*scale2*moves/(squared[:,None]+scale2)**2
