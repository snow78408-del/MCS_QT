"""Physics-trend Universal Kriging & two-stage decoupled quality-guided MPC.

Addresses two structural limitations uncovered in sjr1 v2 offline diagnostics:
1. Unphysical flat-baseline GP reversion: a stationary Matern-3/2 kernel centered
   at the anchor flow (e.g., 40/20) reverts back toward the anchor droplet size
   when extrapolating to higher oil flows (80-110 uL/min), predicting larger
   droplets at higher Q1/Q2 in violation of flow-focusing scaling. Adding a
   first-order Bayesian linear trend in log(Q1/Q2) (Universal Kriging, Rasmussen
   & Williams Ch. 2.7) preserves exact closed-form conjugate updates while
   learning each chip's monotone hydrodynamic slope from 2+ local measurements.
2. Exploration-vs-exploitation quality coupling: donor measurement-quality priors
   dominate low-budget exploration (steering calibration away from unresolved
   settings), whereas multiplying raw target probabilities by prior quality
   distorts target selection once local measurements bracket the target.
   Decoupling exploration acquisition (quality-weighted bandwidth gain) from
   target selection (feasibility-thresholded attainment probability with low-oil
   tie-breaking) preserves exploration gains while avoiding wide-grid distortion.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
from scipy.special import ndtr

from .goal_calibration_design import (
    LOCAL_LENGTH_LOG_FLOW,
    LOCAL_SCALE_LOG_LENGTH,
    OBSERVATION_FLOOR_LOG,
    CalibrationBelief,
)
from .local_transition_goal import Flow, TransitionReference
from .models import valid_flows
from .steady_goal_transfer import _coordinates
from .steady_specialization import SteadyNode


# First-order hydrodynamic scaling prior in log(Q1/Q2) for flow-focusing plugs:
# L/W decreases smoothly with oil/water flow ratio Q1/Q2.
DEFAULT_PHYSICS_SLOPE_MEAN = -0.15
DEFAULT_PHYSICS_SLOPE_SD = 0.25
DEFAULT_TARGET_QUALITY_FLOOR = 0.45
DEFAULT_PROBABILITY_EQUIVALENCE = 0.05


@dataclass(frozen=True, slots=True)
class DecoupledPolicyConfig:
    """Explicit, auditable hyperparameters for two-stage decoupled calibration."""

    slope_prior_mean: float = DEFAULT_PHYSICS_SLOPE_MEAN
    slope_prior_sd: float = DEFAULT_PHYSICS_SLOPE_SD
    use_size_prior_in_explore: bool = False
    use_quality_prior_in_explore: bool = True
    use_size_prior_in_target: bool = True
    target_quality_mode: str = "floor_gate"  # "none" | "floor_gate" | "multiplicative"
    target_quality_floor: float = DEFAULT_TARGET_QUALITY_FLOOR
    probability_equivalence: float = DEFAULT_PROBABILITY_EQUIVALENCE

    def __post_init__(self) -> None:
        if not math.isfinite(self.slope_prior_mean):
            raise ValueError("slope_prior_mean must be finite")
        if not math.isfinite(self.slope_prior_sd) or self.slope_prior_sd < 0.0:
            raise ValueError("slope_prior_sd must be finite and non-negative")
        if self.target_quality_mode not in {"none", "floor_gate", "multiplicative"}:
            raise ValueError(f"Unsupported target_quality_mode: {self.target_quality_mode!r}")
        if not (0.0 <= self.target_quality_floor <= 1.0):
            raise ValueError("target_quality_floor must be in [0, 1]")
        if not (0.0 <= self.probability_equivalence <= 1.0):
            raise ValueError("probability_equivalence must be in [0, 1]")


def physics_trend_belief(
    start: SteadyNode,
    grid: Sequence[Flow],
    reference: TransitionReference | None = None,
    *,
    slope_prior_mean: float = DEFAULT_PHYSICS_SLOPE_MEAN,
    slope_prior_sd: float = DEFAULT_PHYSICS_SLOPE_SD,
) -> CalibrationBelief:
    """Build an anchored Universal Kriging belief with linear trend in log(Q1/Q2).

    Let dx_i = ln(Q1_i / Q2_i) - ln(Q1_anchor / Q2_anchor). Placing a conjugate
    Gaussian prior beta ~ N(slope_prior_mean, slope_prior_sd^2) on the local
    log-ratio slope adds:
        mean_local(i) = baseline + slope_prior_mean * dx_i
        cov_local(i, j) = K_matern_cond(i, j) + slope_prior_sd^2 * dx_i * dx_j + noise^2
    Note that at the anchor (dx_anchor = 0), the trend vanishes identically,
    preserving exact anchoring at the measured start point.
    """
    if start.flow not in grid or len(set(grid)) != len(grid) or any(not valid_flows(q) for q in grid):
        raise ValueError("A measured start and unique eligible grid settings are required")
    if reference is not None and any(
        shape.chip == start.chip or (shape.domain, shape.quality_scope) != (start.domain, start.quality_scope)
        for shape in reference.shapes
    ):
        raise ValueError("The complete replay chip must be excluded from a compatible reference")
    if not math.isfinite(slope_prior_mean) or not math.isfinite(slope_prior_sd) or slope_prior_sd < 0.0:
        raise ValueError("Finite slope_prior_mean and non-negative slope_prior_sd are required")

    grid_arr = np.asarray(grid, dtype=np.float64)
    coordinates = _coordinates(grid_arr)
    distances = np.linalg.norm(coordinates[:, None, :] - coordinates[None, :, :], axis=2)
    scaled = math.sqrt(3.0) * distances / LOCAL_LENGTH_LOG_FLOW
    kernel = (1.0 + scaled) * np.exp(-scaled)
    anchor = grid.index(start.flow)
    baseline = math.log(start.mean_ratio)
    noise = max(start.standard_error / start.mean_ratio, OBSERVATION_FLOOR_LOG)

    conditional = kernel - np.outer(kernel[:, anchor], kernel[anchor, :])
    local_sd = LOCAL_SCALE_LOG_LENGTH * np.sqrt(np.maximum(0.0, np.diag(conditional)))
    unit_sd = np.sqrt(np.maximum(1e-12, np.diag(conditional)))
    correlation = conditional / np.outer(unit_sd, unit_sd)

    log_ratio = np.log(grid_arr[:, 0] / grid_arr[:, 1])
    dx = log_ratio - log_ratio[anchor]
    trend_cov = (slope_prior_sd**2) * np.outer(dx, dx)

    local_mean = baseline + slope_prior_mean * dx
    local_cov = (LOCAL_SCALE_LOG_LENGTH**2) * conditional + trend_cov + noise**2
    means: list[np.ndarray] = [local_mean]
    covariances: list[np.ndarray] = [local_cov]

    for shape in reference.shapes if reference is not None else ():
        values = shape(grid_arr)
        if not np.isfinite(values[anchor]) or np.isfinite(values).sum() < 2:
            continue
        known = np.isfinite(values)
        # Inside donor support use donor shape; outside support fall back smoothly
        # to the physics-trend mean rather than snapping back to flat baseline.
        donor_mean = np.where(known, baseline + values - values[anchor], local_mean)
        scale = local_sd.copy()
        for index in np.flatnonzero(known):
            if index != anchor:
                scale[index] = reference.scale(shape.chip, coordinates[anchor], coordinates[index])
        partition = known[:, None] == known[None, :]
        outside = (~known).astype(np.float64)
        extrap_trend = trend_cov * np.outer(outside, outside)
        means.append(donor_mean)
        covariances.append(correlation * np.outer(scale, scale) * partition + extrap_trend + noise**2)

    return CalibrationBelief(
        np.asarray(means, dtype=np.float64),
        np.asarray(covariances, dtype=np.float64),
        np.full(len(means), -math.log(len(means)), dtype=np.float64),
        noise,
    )


def select_decoupled_target_index(
    belief: CalibrationBelief,
    band: tuple[float, float],
    candidates: Sequence[int],
    quality: np.ndarray,
    grid: Sequence[Flow],
    current_index: int,
    *,
    quality_mode: str = "floor_gate",
    quality_floor: float = DEFAULT_TARGET_QUALITY_FLOOR,
    probability_equivalence: float = DEFAULT_PROBABILITY_EQUIVALENCE,
) -> tuple[int | None, dict[str, Any]]:
    """Select target flow with decoupled feasibility gating and low-oil tie-breaking.

    Priority order (aligned with AGENTS.md):
    1. Filter out candidates below ``quality_floor`` when ``quality_mode == "floor_gate"``
       (falling back to all candidates if every candidate is below the floor).
    2. Maximize target band attainment probability (without multiplicative quality
       skew distorting interior targets when ``floor_gate`` or ``none`` is used).
    3. Among near-equivalent candidates (within ``probability_equivalence`` of the
       best probability), prefer lower oil-to-water ratio Q1/Q2, lower Q1, higher
       probability, and smaller step distance from current flow.
    """
    if not candidates:
        return None, {"pool": [], "gated_out": [], "quality_mode": quality_mode}

    probs = np.asarray(belief.band_probabilities(band), dtype=np.float64)
    qual = np.asarray(quality, dtype=np.float64)

    gated_out: list[int] = []
    if quality_mode == "floor_gate":
        safe_pool = [i for i in candidates if float(qual[i]) >= quality_floor]
        if safe_pool:
            gated_out = [i for i in candidates if i not in safe_pool]
            pool = safe_pool
        else:
            pool = list(candidates)
        scores = probs
    elif quality_mode == "multiplicative":
        pool = list(candidates)
        scores = probs * qual
    elif quality_mode == "none":
        pool = list(candidates)
        scores = probs
    else:
        raise ValueError(f"Unsupported quality_mode: {quality_mode!r}")

    best = max(float(scores[i]) for i in pool)
    threshold = max(0.95 * best, best - probability_equivalence)
    equivalent = [i for i in pool if float(scores[i]) >= threshold]
    chosen = min(
        equivalent,
        key=lambda i: (
            grid[i][0] / grid[i][1],
            grid[i][0],
            -float(scores[i]),
            abs(grid[i][0] - grid[current_index][0]),
        ),
    )
    return chosen, {
        "chosen_index": chosen,
        "chosen_flow": list(grid[chosen]),
        "chosen_prob": float(probs[chosen]),
        "chosen_quality": float(qual[chosen]),
        "pool": list(pool),
        "gated_out": gated_out,
        "equivalent_indices": list(equivalent),
        "quality_mode": quality_mode,
    }


def plan_bounded_oil_trajectory(
    start_flow: Flow,
    target_flow: Flow,
    grid: Sequence[Flow],
    *,
    max_step_ul_min: float = 22.0,
) -> list[Flow]:
    """Return a minimal step-bounded trajectory from start_flow to target_flow on grid.

    Used when a multi-step exploration moves current_flow far from the optimal
    target (e.g., at Q1=80 uL/min when target is at Q1=50 uL/min on grid 30..110),
    respecting the pump's per-step slew limit without abandoning reachable targets.
    """
    if start_flow == target_flow:
        return []
    if abs(target_flow[0] - start_flow[0]) <= max_step_ul_min + 1e-9 and abs(target_flow[1] - start_flow[1]) <= max_step_ul_min + 1e-9:
        return [target_flow]

    # BFS on legal grid edges for exact minimal-hop path.
    same_q2 = [q for q in grid if math.isclose(q[1], start_flow[1], abs_tol=1e-6) and math.isclose(q[1], target_flow[1], abs_tol=1e-6)]
    if start_flow not in same_q2:
        same_q2.append(start_flow)
    if target_flow not in same_q2:
        same_q2.append(target_flow)
    queue: list[tuple[Flow, list[Flow]]] = [(start_flow, [])]
    visited = {start_flow}
    while queue:
        cur, path = queue.pop(0)
        neighbors = [
            q for q in same_q2
            if q not in visited and abs(q[0] - cur[0]) <= max_step_ul_min + 1e-9
        ]
        neighbors.sort(key=lambda q: abs(q[0] - target_flow[0]))
        for nxt in neighbors:
            nxt_path = path + [nxt]
            if nxt == target_flow:
                return nxt_path
            visited.add(nxt)
            queue.append((nxt, nxt_path))
    return []


def bayesian_exploration_trap_summary(
    *,
    anchor_diameter_um: float,
    candidate_gains_um: dict[str, float],
    candidate_qualities: dict[str, float],
) -> dict[str, Any]:
    """Compact analytical summary of why quality-free acquisition selects fragile edges.

    Compares the argmax of expected bandwidth gain alone against the argmax of
    quality-weighted utility U(q) = P_quality(q) * E[Delta_W(q)], returning the
    exact quality ratio required to shift the exploration fixed point from a
    fragile high-slope setting to a reliable interior setting.
    """
    if not candidate_gains_um or set(candidate_gains_um) != set(candidate_qualities):
        raise ValueError("Matching non-empty gain and quality dictionaries are required")
    gain_winner = max(candidate_gains_um, key=lambda k: candidate_gains_um[k])
    weighted = {k: candidate_gains_um[k] * candidate_qualities[k] for k in candidate_gains_um}
    quality_winner = max(weighted, key=lambda k: weighted[k])
    gain_ratio = candidate_gains_um[gain_winner] / max(candidate_gains_um[quality_winner], 1e-12)
    quality_ratio = candidate_qualities[quality_winner] / max(candidate_qualities[gain_winner], 1e-12)
    return {
        "anchor_diameter_um": float(anchor_diameter_um),
        "gain_only_winner": gain_winner,
        "quality_weighted_winner": quality_winner,
        "shifted_fixed_point": gain_winner != quality_winner,
        "gain_advantage_ratio": float(gain_ratio),
        "quality_advantage_ratio": float(quality_ratio),
        "net_utility_advantage": float(quality_ratio / gain_ratio),
        "threshold_condition_met": bool(quality_ratio > gain_ratio),
    }
