"""Pure TS parameter-grid allocation; no serial service is constructed."""
from __future__ import annotations

import math
from typing import Sequence

from ..optimization.wide_range import FlowDomain
from ..pump_hardware.models import ChannelParams
from ..pump_hardware.service import PumpHardwareService


def preview_encoded(desired: Sequence[float], profiles: Sequence[ChannelParams]) -> tuple[float,float]:
    if len(desired)!=2 or len(profiles)!=2 or any(not math.isfinite(q) or q<=0 for q in desired):
        raise ValueError('two positive requested flows and profiles required')
    values=[]
    for i,(q,p) in enumerate(zip(desired,profiles)):
        if p.channel!=i+1:raise ValueError('CH1/CH2 profiles in logical order required')
        rate=PumpHardwareService.flow_from_channel_params_strict(p)
        if rate is None or rate<=0:raise ValueError('positive encoded profile required')
        k=rate*p.infuse_time_value
        ticks=max(1,min(PumpHardwareService._MAX_PARAM_VALUE,int(round(k/q))))
        values.append(k/ticks)
    return tuple(values)


def encoded_neighborhood(current: Sequence[float], desired: Sequence[float],
                         profiles: Sequence[ChannelParams], domain: FlowDomain) -> list[tuple[float,float]]:
    """Nearest encoded requests and edge candidates inside the actual step box.

    RSP profiles define a reciprocal time grid. A fixed decimal rounding rule
    is wrong at high flow, and independently rounded channels can violate the oil/water safety gap.
    """
    if len(profiles)!=2 or not domain.contains(current) or not domain.contains(desired):
        raise ValueError('two verified profiles and feasible flows required')
    axes=[]
    for i,p in enumerate(profiles):
        if p.channel!=i+1:raise ValueError('CH1/CH2 profiles in logical order required')
        rate=PumpHardwareService.flow_from_channel_params_strict(p)
        if rate is None or rate<=0:raise ValueError('positive encoded profile required')
        k=rate*p.infuse_time_value
        low=max(domain.lower[i],current[i]-domain.max_step)
        high=min(domain.upper[i],current[i]+domain.max_step)
        first=max(PumpHardwareService._MIN_INFUSE_TIME_VALUE,int(math.ceil(k/high-1e-8)))
        last=min(PumpHardwareService._MAX_PARAM_VALUE,int(math.floor(k/low+1e-8)))
        raw=k/desired[i]
        ticks={first,last,int(math.floor(raw)),int(math.ceil(raw)),int(round(k/current[i]))}
        axes.append(sorted({k/t for t in ticks if first<=t<=last}))
    return sorted({(a,b) for a in axes[0] for b in axes[1] if domain.contains((a,b))})
