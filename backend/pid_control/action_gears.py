"""Error-dependent first-action bands; all flow choices remain inside MPC."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from ..optimization.wide_range import FlowDomain
from .response_path import ObservedResponsePath


@dataclass(frozen=True)
class ActionGear:
    name: str
    minimum_step: float
    maximum_step: float
    measured_gap_um: float
    predicted_hold_gap_um: float


def select_action_gear(measured_gap: float, predicted_hold_gap: float, maximum_step: float,
                       tolerance: float, pending_response: bool) -> ActionGear:
    """Use coarse above 3 tolerances, medium above 1, otherwise fine.

    A committed input already predicted to reach the band can finish responding.
    The minimum is an admission rule for moving plans, never an added PID flow.
    """
    if (not all(math.isfinite(v) for v in (measured_gap,predicted_hold_gap,maximum_step,tolerance))
            or min(maximum_step,tolerance)<=0):
        raise ValueError('finite gaps and positive flow limit/tolerance required')
    measured_gap=abs(measured_gap);predicted_hold_gap=abs(predicted_hold_gap)
    if pending_response and predicted_hold_gap<=tolerance:
        name,minimum,maximum='await_response',0.,maximum_step
    elif max(measured_gap,predicted_hold_gap)>3*tolerance:
        name,minimum,maximum='coarse',min(3.,maximum_step/2),maximum_step
    elif max(measured_gap,predicted_hold_gap)>tolerance:
        name,minimum,maximum='medium',min(1.,maximum_step/2),maximum_step
    else:
        name,minimum,maximum='fine',0.,min(1.,maximum_step)
    return ActionGear(name,minimum,maximum,measured_gap,predicted_hold_gap)


def first_action_vertices(flow: np.ndarray,domain: FlowDomain,path: ObservedResponsePath | None,
                          maximum_step: float) -> list[np.ndarray]:
    """Clip the two-flow step box by the same declared linear MPC constraints."""
    lower=np.maximum(domain.lower,flow-maximum_step)
    upper=np.minimum(domain.upper,flow+maximum_step)
    polygon=[np.array([lower[0],lower[1]]),np.array([upper[0],lower[1]]),
             np.array([upper[0],upper[1]]),np.array([lower[0],upper[1]])]
    limits=[(np.array([-1.,2.]),0.),(np.array([-1.,1.]),-domain.minimum_gap),
            (np.array([1.,1.]),domain.total_max)]
    if path is not None:
        origin=np.asarray(path.origin)
        limits.extend([(path.normal,path.tube_ul_min+origin@path.normal),
                       (-path.normal,path.tube_ul_min-origin@path.normal),
                       (path.axis,path.coordinate_bounds[1]+origin@path.axis),
                       (-path.axis,-path.coordinate_bounds[0]-origin@path.axis)])
    for normal,bound in limits:
        clipped=[]
        for a,b in zip(polygon,polygon[1:]+polygon[:1]):
            da=float(a@normal-bound);db=float(b@normal-bound)
            if da<=1e-10:clipped.append(a)
            if (da<0<db) or (db<0<da):clipped.append(a+(b-a)*da/(da-db))
        polygon=clipped
        if not polygon:break
    return polygon
