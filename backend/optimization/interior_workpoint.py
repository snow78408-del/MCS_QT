"""Rank target-feasible grid cells by perturbation margin; no control authorization."""
from __future__ import annotations

import math
import numpy as np

from .config import BayesianOptimizationConfig
from .optimizer import SafeBayesianOptimizer
from ..pump_hardware.invariants import q1_is_at_least_twice_q2


def rank_interior_workpoints(
    config: BayesianOptimizationConfig, points, labels, diameter_estimates, *,
    perturbation_ul_min: tuple[float, float], grid_step_ul_min: tuple[float, float],
) -> dict:
    """Use distance to unsupported *cells*, unknown holes and hard experiment bounds.

    Distances use a declared rectangular Q1/Q2 perturbation, so a margin of one
    covers that box under the grid-cell assumption. This is an approximation
    of model support, not an empirical regime boundary or robust-control proof.
    Missing grid sites are unknown. All points must belong to one regular grid.
    """
    q = np.asarray(points, dtype=float)
    diameter = np.asarray(diameter_estimates, dtype=float)
    perturbation = np.asarray(perturbation_ul_min, dtype=float)
    step = np.asarray(grid_step_ul_min, dtype=float)
    allowed = {"model_supported", "model_rejected", "unresolved"}
    if (q.ndim != 2 or q.shape[1] != 2 or not len(q) or len(labels) != len(q)
            or diameter.shape != (len(q),) or not np.isfinite(q).all()
            or not np.isfinite(diameter).all() or np.any(diameter <= 0)
            or perturbation.shape != (2,) or step.shape != (2,)
            or not np.isfinite([*perturbation, *step]).all() or min(*perturbation, *step) <= 0
            or not set(labels).issubset(allowed)):
        raise ValueError("Invalid interior-workpoint grid or perturbation")
    origin = q.min(axis=0)
    indices_float = (q - origin) / step
    indices = np.rint(indices_float).astype(int)
    if (not np.allclose(indices, indices_float, rtol=0, atol=1e-7)
            or len({tuple(i) for i in indices}) != len(q)):
        raise ValueError("Workpoint grid must be regular and unique")
    if np.prod(indices.max(axis=0).astype(float) + 1) > 100_000:
        raise ValueError("Workpoint diagnostic grid exceeds bounded capacity")
    gate = SafeBayesianOptimizer(config)
    supported = {tuple(index): str(label) == "model_supported" and gate.is_feasible(*point)
                 and q1_is_at_least_twice_q2(*point)
                 and abs(value - config.target_diameter_um) <= config.diameter_tolerance_um
                 for point, index, label, value in zip(q, indices, labels, diameter)}
    # Build the explicitly missing sites as unknown, never interpolate through them.
    full = np.array([[i, j] for i in range(indices[:, 0].max() + 1)
                     for j in range(indices[:, 1].max() + 1)])
    bad_indices = np.array([i for i in full if not supported.get(tuple(i), False)]).reshape(-1, 2)
    bad = origin + bad_indices * step
    lower = np.maximum(origin - step / 2, [config.q1_min, config.q2_min])
    upper = np.minimum(q.max(axis=0) + step / 2, [config.q1_max, config.q2_max])
    ranked = []
    for point, index, value in zip(q, indices, diameter):
        if not supported[tuple(index)]:
            continue
        hard_margin = min(*(point - lower) / perturbation, *(upper - point) / perturbation,
                          (point[0] - point[1] - config.min_q1_q2_gap) / perturbation.sum(),
                          (point[0] - 2 * point[1]) / (perturbation[0] + 2 * perturbation[1]),
                          (config.total_flow_max - point.sum()) / perturbation.sum())
        cell_margin = float(np.min(np.max(np.maximum(abs(bad - point) - step / 2, 0)
                                        / perturbation, axis=1))) if len(bad) else math.inf
        margin = max(0., min(float(hard_margin), cell_margin))
        ranked.append(dict(q1=float(point[0]), q2=float(point[1]), diameter_estimate=float(value),
                           size_error=abs(float(value) - config.target_diameter_um),
                           perturbation_margin=margin, covers_declared_perturbation=margin >= 1. - 1e-9))
    ranked.sort(key=lambda r: (-r["perturbation_margin"], r["size_error"], r["q1"], r["q2"]))
    robust = [r for r in ranked if r["covers_declared_perturbation"]]
    return dict(selected=robust[0] if robust else None, ranked=ranked,
                perturbation_ul_min=perturbation.tolist(), grid_step_ul_min=step.tolist(),
                reason="Interior of model-supported target cells" if robust else "No cell covers declared perturbation",
                grid_cell_assumption=True, real_regime_boundary_verified=False,
                mpc_authorized=False, hardware_started=False)
