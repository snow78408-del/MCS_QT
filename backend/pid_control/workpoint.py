"""Numerical static authority audit; never a physical reachability certificate."""
from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

from ..optimization.wide_range import FlowDomain


class SteadyPredictor(Protocol):
    domain: FlowDomain

    def static_diameter(self, flows: Sequence[float]) -> float: ...


def assess_static_authority(predictor: SteadyPredictor, target_um: float,
                            current: Sequence[float], *, maximum_moves: int | None = None) -> dict:
    """Search the declared envelope and optionally a finite command budget.

    A grid plus multistart constrained refinement is numerical evidence, not a
    proof of a global optimum or a measured response of the current apparatus.
    """
    domain = predictor.domain
    if not np.isfinite(target_um) or target_um <= 0 or not domain.contains(current):
        raise ValueError('positive target and feasible current flow required')
    if maximum_moves is not None and (type(maximum_moves) is not int or maximum_moves < 0):
        raise ValueError('nonnegative integer transaction budget required')
    lower, upper = domain.lower, domain.upper
    if maximum_moves is not None:
        travel = maximum_moves * domain.max_step
        lower = np.maximum(lower, np.asarray(current) - travel)
        upper = np.minimum(upper, np.asarray(current) + travel)
    points = [np.asarray(current, float)]
    for q1 in np.linspace(lower[0], upper[0], 33):
        for q2 in np.linspace(lower[1], upper[1], 33):
            if domain.contains((q1, q2)):
                points.append(np.array([q1, q2]))
    for q2 in np.linspace(lower[1], upper[1], 33):
        q = np.array([2*q2, q2])
        if domain.contains(q) and np.all(q >= lower) and np.all(q <= upper):
            points.append(q)
    values = np.array([predictor.static_diameter(q) for q in points])
    if not np.isfinite(values).all():
        raise ValueError('nonfinite static predictions in declared domain')
    constraint = LinearConstraint([[1., -2.], [1., -1.], [1., 1.]],
        [0., domain.minimum_gap, -np.inf], [np.inf, np.inf, domain.total_max])
    candidates = list(zip(points, values))
    for sign in (1., -1.):
        seeds = np.argsort(sign*values)[:4]
        for seed in seeds:
            solved = minimize(lambda q: sign*predictor.static_diameter(q), points[seed],
                bounds=Bounds(lower, upper), constraints=[constraint], method='SLSQP',
                options={'maxiter':100, 'ftol':1e-9})
            if solved.success and domain.contains(solved.x):
                candidates.append((solved.x, predictor.static_diameter(solved.x)))
    smallest = min(candidates, key=lambda p: p[1])
    largest = max(candidates, key=lambda p: p[1])
    return dict(predicted_min_um=float(smallest[1]), predicted_max_um=float(largest[1]),
        minimum_at_flows=list(map(float, smallest[0])), maximum_at_flows=list(map(float, largest[0])),
        target_um=float(target_um), target_in_numerical_range=bool(smallest[1] <= target_um <= largest[1]),
        maximum_moves=maximum_moves, command_step_ul_min=domain.max_step,
        numerical_search_only=True, physical_reachability_established=False,
        quantization_or_dynamic_settling_included=False)
