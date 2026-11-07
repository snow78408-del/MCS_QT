"""Finite-grid noisy GP level-set exploration; model labels are not physical certificates."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .optimizer import SafeBayesianOptimizer


@dataclass(frozen=True)
class RangeEvidence:
    q1: float
    q2: float
    diameter: float
    cv_percent: float
    invalid_fraction: float
    diameter_standard_error: float
    cv_standard_error: float
    invalid_standard_error: float
    source_id: str
    domain_id: str
    measurement_valid: bool = True
    independent_window: bool = True


class ActiveRangeLearner:
    """Keep disconnected target-feasible components and unresolved cells separate.

    The finite grid is generated from declared experiment bounds. All predicted
    membership assumes the kernel, noise and representative independent windows;
    it cannot certify scale, formation, controller reachability or physical safety.
    """

    def __init__(self, config, *, domain_id: str, interval_multiplier: float = 2.58):
        if not math.isfinite(interval_multiplier) or interval_multiplier < 1:
            raise ValueError("Invalid range confidence multiplier")
        if not isinstance(domain_id,str) or not domain_id.strip():
            raise ValueError("Explicit chip/measurement domain required")
        self.domain_id=domain_id
        self.config = config
        self.interval_multiplier = interval_multiplier
        self.evidence: list[RangeEvidence] = []
        self.rejected_evidence: list[dict] = []
        self._gate = SafeBayesianOptimizer(config)

    def add(self, row: RangeEvidence) -> None:
        values = (row.q1, row.q2, row.diameter, row.cv_percent, row.invalid_fraction,
                  row.diameter_standard_error, row.cv_standard_error, row.invalid_standard_error)
        if not all(math.isfinite(v) for v in values) or row.diameter <= 0 or row.cv_percent < 0 or not 0 <= row.invalid_fraction <= 1:
            raise ValueError("Invalid range observation")
        if (min(values[-3:]) < 0 or not row.source_id or row.domain_id!=self.domain_id
                or not self._gate.is_feasible(row.q1, row.q2)
                or type(row.measurement_valid) is not bool or type(row.independent_window) is not bool):
            raise ValueError("Invalid range provenance or constraints")
        if not row.measurement_valid or not row.independent_window:
            self.rejected_evidence.append(dict(source_id=row.source_id, reason="Invalid or non-independent window"))
            return
        if any(r.source_id == row.source_id for r in self.evidence):
            raise ValueError("Duplicate range source window")
        self.evidence.append(row)

    def _normalise(self, q):
        return (np.asarray(q)-[self.config.q1_min, self.config.q2_min]) / np.subtract(
            [self.config.q1_max, self.config.q2_max], [self.config.q1_min, self.config.q2_min])

    def predict(self, candidates) -> dict:
        q = np.asarray(candidates, float)
        if q.ndim != 2 or q.shape[1] != 2 or not np.isfinite(q).all() or any(not self._gate.is_feasible(*p) for p in q):
            raise ValueError("Range queries must satisfy all experiment constraints")
        n = len(q)
        if not self.evidence:
            return dict(candidates=q.tolist(), labels=["unresolved"]*n, mean=None, lower=None, upper=None,
                scores=[1.]*n, domain_id=self.domain_id,mpc_authorized=False)
        x = self._normalise([[r.q1, r.q2] for r in self.evidence]); z = self._normalise(q)
        cfg = self.config
        centers = np.array([cfg.target_diameter_um, cfg.maximum_diameter_cv_percent, cfg.maximum_invalid_fraction])
        scales = np.array([cfg.diameter_tolerance_um, cfg.maximum_diameter_cv_percent, max(cfg.maximum_invalid_fraction, .01)])
        y = (np.array([[r.diameter,r.cv_percent,r.invalid_fraction] for r in self.evidence])-centers)/scales
        noise = np.array([[r.diameter_standard_error,r.cv_standard_error,r.invalid_standard_error] for r in self.evidence])/scales
        kernel = self._gate._matern52(x,x); cross = self._gate._matern52(x,z)
        means, deviations = [], []
        for i in range(3):
            k = kernel + np.diag(np.maximum(noise[:,i]**2, 1e-6))
            solved = np.linalg.solve(k,cross)
            means.append(cross.T @ np.linalg.solve(k,y[:,i]))
            deviations.append(np.sqrt(np.maximum(1e-9,1-np.sum(cross*solved,axis=0))))
        mean = np.array(means).T; std = np.array(deviations).T
        lower, upper = mean-self.interval_multiplier*std, mean+self.interval_multiplier*std
        # Four inequalities: diameter above/below band, CV, invalid fraction.
        constraint_lo = np.c_[lower[:,0]-1, -upper[:,0]-1, lower[:,1], lower[:,2]]
        constraint_hi = np.c_[upper[:,0]-1, -lower[:,0]-1, upper[:,1], upper[:,2]]
        supported = np.all(constraint_hi <= 0,axis=1)
        rejected = np.any(constraint_lo > 0,axis=1)
        labels = np.where(supported,"model_supported",np.where(rejected,"model_rejected","unresolved"))
        # LSE straddle width at the most informative still-uncertain constraint.
        straddle = np.maximum(0.,np.minimum(constraint_hi,-constraint_lo))
        score = np.max(straddle,axis=1)
        score[labels!="unresolved"] = 0.
        distance = np.linalg.norm(z[:,None,:]-x[None,:,:],axis=2).min(axis=1)
        score[distance<1e-5] = -1.
        # Do not extrapolate a full 2-D region from a one-dimensional flow scan.
        rank = np.linalg.matrix_rank(x-x.mean(axis=0)) if len(x)>1 else 0
        if rank < 2:
            _,_,vh = np.linalg.svd(x-x.mean(axis=0),full_matrices=True)
            null = vh[rank:]
            off_span = np.linalg.norm((z-x.mean(axis=0))@null.T,axis=1) > 1e-6
            labels[off_span] = "unresolved"
        return dict(candidates=q.tolist(), labels=labels.tolist(), mean=(mean*scales+centers).tolist(),
            lower=(lower*scales+centers).tolist(), upper=(upper*scales+centers).tolist(),
            scores=score.tolist(), input_excitation_rank=int(rank), rejected_windows=len(self.rejected_evidence),
            interval_is_calibrated=False, domain_id=self.domain_id,mpc_authorized=False)

    def suggest(self, candidates) -> dict:
        result = self.predict(candidates)
        eligible = [i for i,(s,label) in enumerate(zip(result["scores"],result["labels"])) if label=="unresolved" and s>=0]
        if not eligible:
            return dict(next_point=None, reason="No unobserved unresolved grid cell; model assumptions still require validation", hardware_started=False)
        index = max(eligible,key=lambda i:result["scores"][i])
        return dict(next_point=result["candidates"][index], reason="Finite-grid uncertain constraint boundary",hardware_started=False)


def disconnected_components(points, labels, *, step_q1: float, step_q2: float) -> list[list[list[float]]]:
    """Grid-connected model-supported cells, without filling unknown holes."""
    if len(points)!=len(labels) or min(step_q1,step_q2)<=0:
        raise ValueError("Invalid grid component contract")
    active={tuple(map(float,p)) for p,l in zip(points,labels) if l=="model_supported"}
    result=[]
    while active:
        stack=[active.pop()]; group=[]
        while stack:
            p=stack.pop();group.append(list(p))
            for dx,dy in ((step_q1,0),(-step_q1,0),(0,step_q2),(0,-step_q2)):
                matches=[q for q in active if np.allclose(q,[p[0]+dx,p[1]+dy],rtol=0,atol=1e-8)]
                for q in matches:active.remove(q);stack.append(q)
        result.append(group)
    return result
