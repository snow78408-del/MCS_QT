"""Experimental target search over a declared flow domain; never device IO."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import ndtr
from scipy.stats import qmc

from ..pump_hardware.invariants import effective_q1_q2_gap, q1_is_strictly_above_q2


@dataclass(frozen=True)
class FlowDomain:
    q1_min: float
    q1_max: float
    q2_min: float
    q2_max: float
    total_max: float
    max_step: float = 1.
    minimum_gap: float = 0.

    def __post_init__(self) -> None:
        if (not all(math.isfinite(v) for v in vars(self).values())
                or not 0 < self.q1_min <= self.q1_max or not 0 < self.q2_min <= self.q2_max
                or (self.q1_min == self.q1_max and self.q2_min == self.q2_max)
                or self.max_step <= 0 or self.minimum_gap < 0):
            raise ValueError('finite positive flow bounds and step required')
        object.__setattr__(self, 'minimum_gap', effective_q1_q2_gap(self.minimum_gap))
        q1=max(self.q1_min,self.q2_min+self.minimum_gap)
        if q1>self.q1_max or q1+self.q2_min>self.total_max:
            raise ValueError('experimental domain contains no feasible point')

    @property
    def lower(self) -> np.ndarray:
        return np.array([self.q1_min,self.q2_min])

    @property
    def upper(self) -> np.ndarray:
        return np.array([self.q1_max,self.q2_max])

    def contains(self, flow) -> bool:
        q=np.asarray(flow,float)
        return bool(q.shape==(2,) and np.isfinite(q).all()
            and np.all(q>=self.lower-1e-8) and np.all(q<=self.upper+1e-8)
            and q1_is_strictly_above_q2(q[0],q[1],self.minimum_gap)
            and q.sum()<=self.total_max+1e-8)

    def normalize(self, flows) -> np.ndarray:
        # A fixed channel is a declared scalar experiment, not a second
        # independently excited input. Keep its normalized coordinate zero.
        span = self.upper-self.lower
        return (np.asarray(flows,float)-self.lower)/np.where(span > 0., span, 1.)

    def next_step(self, current, goal) -> np.ndarray:
        if not self.contains(current) or not self.contains(goal):
            raise ValueError('current and goal must be in declared experiment domain')
        delta=np.asarray(goal,float)-current
        scale=min(1.,self.max_step/max(np.max(abs(delta)),1e-12))
        q=np.asarray(current,float)+scale*delta
        # All domain constraints are convex, so the whole segment is feasible.
        if not self.contains(q):raise ValueError('infeasible experimental transport step')
        return q


@dataclass(frozen=True)
class SearchWindow:
    flow: tuple[float,float]
    diameter_um: float
    diameter_sem_um: float
    cv_percent: float
    invalid_fraction: float
    source_id: str


class WideRangeTargetPlanner:
    """Direct diameter GP supports retargeting without fitting a new loss model.

    Global candidates remain available outside the historical input hull.
    Quality predictions are engineering estimates, not safety certificates.
    A local trust region accelerates refinement; periodic global exploration
    and restarts prevent a fixed excursion from becoming the search boundary.
    """

    def __init__(self, domain: FlowDomain, *, seed: int = 20261109,
                 maximum_windows: int = 128) -> None:
        if type(maximum_windows) is not int or not 4<=maximum_windows<=512:
            raise ValueError('bounded window capacity between 4 and 512 required')
        self.domain=domain;self.seed=seed;self.maximum_windows=maximum_windows
        self.windows: list[SearchWindow]=[]
        self.trust_length=.5;self.successes=0;self.failures=0;self.restarts=0
        self._target=None;self._best_error=math.inf;self.last_proposal={}

    def observe(self, window: SearchWindow) -> None:
        numbers=(window.diameter_um,window.diameter_sem_um,window.cv_percent,window.invalid_fraction)
        if (not self.domain.contains(window.flow) or not all(math.isfinite(v) for v in numbers)
                or window.diameter_um<=0 or window.diameter_sem_um<0 or window.cv_percent<0
                or not 0<=window.invalid_fraction<=1 or not window.source_id):
            raise ValueError('finite source-bound experimental window required')
        if any(w.source_id==window.source_id for w in self.windows):
            raise ValueError('duplicate source window cannot increase model evidence')
        self.windows=(self.windows+[window])[-self.maximum_windows:]
        if self._target is not None:
            error=abs(window.diameter_um-self._target)
            good=window.cv_percent<=5. and window.invalid_fraction<=.1
            if good and error<self._best_error-max(.05,window.diameter_sem_um):
                self.successes+=1;self.failures=0;self._best_error=error
            else:self.failures+=1;self.successes=0
            if self.successes>=2:
                self.trust_length=min(1.,2*self.trust_length);self.successes=0
            if self.failures>=3:
                self.trust_length*=.5;self.failures=0
                if self.trust_length<1/16:
                    self.trust_length=.5;self.restarts+=1

    @staticmethod
    def _kernel(a,b):
        r=np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)/.3
        return (1+math.sqrt(5)*r+5*r*r/3)*np.exp(-math.sqrt(5)*r)

    def _posterior(self, candidates):
        train=self.domain.normalize([w.flow for w in self.windows])
        query=self.domain.normalize(candidates)
        y=np.array([[w.diameter_um,w.cv_percent,w.invalid_fraction] for w in self.windows])
        noise=np.array([[max(.1,w.diameter_sem_um),.25,.02] for w in self.windows])
        center=np.median(y,axis=0)
        scale=np.maximum(np.std(y,axis=0),[1.,1.,.05])
        kernel=self._kernel(train,train);cross=self._kernel(train,query)
        means=[];sigmas=[]
        for col in range(3):
            cov=kernel+np.diag((noise[:,col]/scale[col])**2+1e-8)
            factor=cho_factor(cov,lower=True,check_finite=True)
            alpha=cho_solve(factor,(y[:,col]-center[col])/scale[col])
            means.append(center[col]+scale[col]*(cross.T@alpha))
            projected=solve_triangular(factor[0],cross,lower=True)
            sigmas.append(scale[col]*np.sqrt(np.maximum(1e-12,1-np.sum(projected**2,axis=0))))
        return np.array(means).T,np.array(sigmas).T

    def candidate_pool(self):
        sobol=qmc.Sobol(2,scramble=True,seed=self.seed+len(self.windows)+self.restarts)
        unit=sobol.random_base2(9)
        grid=np.array([[a,b] for a in np.linspace(0,1,17) for b in np.linspace(0,1,17)])
        pool=self.domain.lower+np.vstack((unit,grid))*(self.domain.upper-self.domain.lower)
        # Include the encoded-flow safety boundary in the search pool.
        water=np.linspace(self.domain.q2_min,self.domain.q2_max,33)
        boundary=np.column_stack((water+self.domain.minimum_gap,water))
        pool=np.unique(np.vstack((pool,boundary)),axis=0)
        return np.asarray([q for q in pool if self.domain.contains(q)])

    def propose(self, target_um: float, current, *, candidates=None) -> dict:
        if not math.isfinite(target_um) or target_um<=0 or not self.domain.contains(current):
            raise ValueError('positive target and feasible current flow required')
        if not self.windows:raise ValueError('a measured settled baseline is required')
        if target_um!=self._target:
            self._target=float(target_um);self.trust_length=.5;self.successes=self.failures=0
            good=[w for w in self.windows if w.cv_percent<=5 and w.invalid_fraction<=.1]
            self._best_error=min((abs(w.diameter_um-target_um) for w in good),default=math.inf)
        pool=self.candidate_pool() if candidates is None else np.asarray(candidates,float)
        if pool.ndim!=2 or pool.shape[1]!=2 or not len(pool) or not all(self.domain.contains(q) for q in pool):
            raise ValueError('finite nonempty feasible candidate pool required')
        train=self.domain.normalize([w.flow for w in self.windows]);z=self.domain.normalize(pool)
        distance=np.min(np.linalg.norm(z[:,None,:]-train[None,:,:],axis=2),axis=1)
        fresh=distance>1e-4
        if not fresh.any():raise ValueError('experimental candidate pool exhausted')
        pool=pool[fresh];z=z[fresh];distance=distance[fresh]
        means,sigmas=self._posterior(pool)
        delta=means[:,0]-target_um;sigma=sigmas[:,0]
        # Analytic expected improvement of absolute target error. Modelling
        # diameter directly lets a new target reuse every past observation.
        best=self._best_error if math.isfinite(self._best_error) else abs(self.windows[-1].diameter_um-target_um)
        best=max(1.,best)
        lo=(-best-delta)/sigma;mid=-delta/sigma;hi=(best-delta)/sigma
        phi=lambda x:np.exp(-x*x/2)/math.sqrt(2*math.pi)
        absolute=delta*(ndtr(hi)-2*ndtr(mid)+ndtr(lo))+sigma*(2*phi(mid)-phi(lo)-phi(hi))
        improvement=np.maximum(0.,best*(ndtr(hi)-ndtr(lo))-absolute)
        quality=ndtr((5.-means[:,1])/sigmas[:,1])*ndtr((.1-means[:,2])/sigmas[:,2])
        movement=np.linalg.norm(z-self.domain.normalize(current),axis=1)
        score=(improvement+.02*sigma)*quality/(1.+.2*movement)
        global_round=len(self.windows)<4 or len(self.windows)%4==0
        if len(self.windows)<4:
            score=distance*quality # broad initialization without an assumed gain sign
        elif not global_round:
            good=[w for w in self.windows if w.cv_percent<=5 and w.invalid_fraction<=.1]
            if good:
                best_window=min(good,key=lambda w:abs(w.diameter_um-target_um))
                local=np.max(abs(z-self.domain.normalize(best_window.flow)),axis=1)<=self.trust_length/2
                if local.any():score=np.where(local,score,-np.inf)
        index=int(np.argmax(score));goal=pool[index];step=self.domain.next_step(current,goal)
        self.last_proposal=dict(goal_flows_ul_min=goal.tolist(),next_flows_ul_min=step.tolist(),
            predicted_goal_diameter_um=float(means[index,0]),goal_diameter_std_um=float(sigmas[index,0]),
            goal_quality_probability=float(quality[index]),quality_probability_calibrated=False,
            selection='global_exploration' if global_round else 'local_refinement',
            trust_length=self.trust_length,restarts=self.restarts,source_windows=len(self.windows),
            measurement_accuracy_validated=False,formal_mpc_qualified=False)
        return dict(self.last_proposal)
