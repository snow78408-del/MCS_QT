"""A source-bound scalar response path, not independently identified gains."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .settled_response import _window


@dataclass(frozen=True)
class ObservedResponsePath:
    origin: tuple[float, float]
    offset: tuple[float, float]
    diameter_change_um: float
    coordinate_bounds: tuple[float, float]
    tube_ul_min: float
    source: str
    restart_amplitude_um: float = 0.
    restart_tau_s: float = 60.

    def __post_init__(self):
        numbers=(*self.origin,*self.offset,self.diameter_change_um,*self.coordinate_bounds,self.tube_ul_min,
                 self.restart_amplitude_um,self.restart_tau_s)
        if (not all(math.isfinite(v) for v in numbers) or min(self.origin)<=0
                or np.linalg.norm(self.offset)<1 or min(np.asarray(self.origin)+self.offset)<=0
                or not -1.5<=self.coordinate_bounds[0]<=0
                or not 1<=self.coordinate_bounds[1]<=1.5
                or not 0<self.tube_ul_min<=.5 or not self.source
                or abs(self.restart_amplitude_um)>5 or not 2<=self.restart_tau_s<=120):
            raise ValueError('finite bounded source-bound response path required')

    @classmethod
    def from_record(cls,record):
        if (record.get('schema')!='observed-response-path-v1'
                or record.get('experimental_only') is not True
                or record.get('independent_channel_gains_identified') is not False):
            raise ValueError('explicit experimental scalar path required')
        before=record['before_flows'];after=record['after_flows']
        a,_=_window(record['before_window'],before)
        b,_=_window(record['after_window'],after)
        if (record['before_window']['periods'][-1]['source_end']>record['first_transaction_started_s']
                or record['after_window']['periods'][0]['source_start']<record['last_transaction_completed_s']+record['restart_exclusion_s']
                or not all(math.isfinite(record[k]) for k in ('first_transaction_started_s','last_transaction_completed_s','restart_exclusion_s'))
                or not record['first_transaction_started_s']<=record['last_transaction_completed_s']
                or record['restart_exclusion_s']<0):
            raise ValueError('ordered fresh response path evidence required')
        residual=record.get('committed_restart_residual',{})
        return cls(tuple(before),tuple(np.asarray(after)-before),float(b.mean()-a.mean()),
            tuple(record['coordinate_bounds']),record['tube_ul_min'],record['source'],
            residual.get('amplitude_um',0.),residual.get('tau_s',60.))

    @property
    def axis(self):
        v=np.asarray(self.offset)
        return v/(v@v)

    @property
    def normal(self):
        v=np.asarray([self.offset[1],-self.offset[0]])
        return v/np.linalg.norm(v)

    def contains(self,q):
        delta=np.asarray(q)-self.origin
        t=float(delta@self.axis)
        return bool(self.coordinate_bounds[0]-1e-7<=t<=self.coordinate_bounds[1]+1e-7
                    and abs(delta@self.normal)<=self.tube_ul_min+1e-7)

    def candidates(self,domain):
        return [q for t in np.linspace(*self.coordinate_bounds,121)
                if domain.contains(q:=np.asarray(self.origin)+t*np.asarray(self.offset))]
