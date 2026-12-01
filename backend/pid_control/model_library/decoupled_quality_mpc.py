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
class ChannelGeometry:
    """Microfluidic channel geometry and fluid capillary scaling relative to a reference chip.

    Enables zero-shot / few-shot scale-invariant transfer of a public library collected on
    50 x 50 um reference chips to new chip sizes (e.g., 80 x 80 um or 100 x 100 um) or
    modified continuous-phase viscosity / interfacial tension via matched flow ratio
    phi = Q1 / Q2 and matched effective capillary velocity U_eff ~ capillary_scale * Q / (W * H).
    """

    width_um: float = 50.0
    height_um: float = 50.0
    capillary_scale: float = 1.0  # (mu_c / gamma) / (mu_c_ref / gamma_ref)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.width_um) and self.width_um > 0.0):
            raise ValueError("width_um must be positive and finite")
        if not (math.isfinite(self.height_um) and self.height_um > 0.0):
            raise ValueError("height_um must be positive and finite")
        if not (math.isfinite(self.capillary_scale) and self.capillary_scale > 0.0):
            raise ValueError("capillary_scale must be positive and finite")

    @property
    def area_um2(self) -> float:
        return self.width_um * self.height_um

    def hydraulic_scale_to(self, reference: "ChannelGeometry") -> float:
        """Factor s such that Q_ref = s * Q_target matches superficial velocity & capillary number."""
        return (reference.area_um2 / self.area_um2) * (self.capillary_scale / reference.capillary_scale)

    def to_reference_flows(
        self,
        flows: np.ndarray,
        reference: "ChannelGeometry",
    ) -> np.ndarray:
        """Map target-chip flows (uL/min) into hydraulically equivalent reference-chip flows."""
        scale = self.hydraulic_scale_to(reference)
        return np.asarray(flows, dtype=np.float64) * scale


REFERENCE_50UM_GEOMETRY = ChannelGeometry(width_um=50.0, height_um=50.0, capillary_scale=1.0)


def dimensionless_coordinates(
    flows: np.ndarray,
    geometry: ChannelGeometry | None = None,
    reference: ChannelGeometry = REFERENCE_50UM_GEOMETRY,
) -> np.ndarray:
    """Scale-invariant hydrodynamic coordinates [ln(Q1/Q2), ln(Q_tot_equiv)].

    When ``geometry`` is None or matches ``reference`` (50x50 um, capillary_scale=1),
    reduces identically to ``_coordinates(flows)``.
    """
    arr = np.asarray(flows, dtype=np.float64)
    if geometry is not None:
        arr = geometry.to_reference_flows(arr, reference)
    return _coordinates(arr)


def _evaluate_donor_shape_scale_invariant(
    shape: Any,
    grid_arr: np.ndarray,
    *,
    geometry: ChannelGeometry | None = None,
    donor_geometry: ChannelGeometry = REFERENCE_50UM_GEOMETRY,
) -> np.ndarray:
    """Evaluate a donor HistoricalShape on target grid with exact dimensionless transfer.

    1. When geometry matches donor_geometry (or is None), evaluates ``shape(grid_arr)`` directly.
    2. For a new chip geometry (e.g., 80/100 um), first maps flows via matched superficial
       velocity ``Q_ref = s_hyd * Q_target``.
    3. If the donor shape is 1D (e.g., fixed Q2 = 20 uL/min on 50 um chips) and the user
       sweeps a non-matched Q2 on the new chip, smoothly projects onto the donor's flow-ratio
       curve ``ln(Q1/Q2)`` at the donor's own Q2 so cross-size shape transfer never silently
       drops to NaN!
    """
    if geometry is None or math.isclose(geometry.hydraulic_scale_to(donor_geometry), 1.0, rel_tol=1e-9):
        return np.asarray(shape(grid_arr), dtype=np.float64)

    ref_flows = geometry.to_reference_flows(grid_arr, donor_geometry)
    direct = np.asarray(shape(ref_flows), dtype=np.float64)
    if int(np.isfinite(direct).sum()) >= 2:
        return direct

    # 1D ratio-matched projection for fixed-Q2 donors evaluated at arbitrary new-chip Q2.
    nodes = getattr(shape, "nodes", ())
    if len(nodes) >= 2:
        donor_q2 = float(np.median([n.flow[1] for n in nodes]))
        ratios = grid_arr[:, 0] / grid_arr[:, 1]
        ratio_matched_flows = np.column_stack((ratios * donor_q2, np.full(len(grid_arr), donor_q2)))
        return np.asarray(shape(ratio_matched_flows), dtype=np.float64)
    return direct


@dataclass(frozen=True, slots=True)
class EventTriggerConfig:
    """Conformal uncertainty deadband + impulse switching-cost MPC trigger parameters."""

    horizon_windows: int = 6
    switch_cost_windows: float = 0.85
    oil_penalty_weight: float = 0.08
    conformal_z: float = 1.96
    min_prob_gain: float = 0.05
    max_filament_fraction: float = 0.25

    def __post_init__(self) -> None:
        if self.horizon_windows < 1:
            raise ValueError("horizon_windows must be >= 1")
        if self.switch_cost_windows < 0.0 or self.oil_penalty_weight < 0.0 or self.conformal_z < 0.0:
            raise ValueError("EventTriggerConfig penalties and z must be non-negative")


def adaptive_observation_noise_log(
    *,
    base_noise_log: float = 0.015,
    cv_percent: float | None = None,
    effective_droplet_count: int | None = None,
    coverage: float | None = None,
    conformal_p_median: float | None = None,
    max_noise_log: float = 0.12,
) -> float:
    """Compute visual-uncertainty-aware observation noise sigma in log(L/W) space.

    Uses the plug-volume scaling relation D ~ L^(1/3) => sigma_lnL ~ 3 * (CV/100) / sqrt(N_eff),
    inflated softly when window coverage drops or DINO conformal p-values tighten toward the
    anomaly boundary. Falls back cleanly to ``base_noise_log`` when visual metadata is omitted.
    """
    sigma = float(max(base_noise_log, OBSERVATION_FLOOR_LOG))
    if cv_percent is not None and math.isfinite(cv_percent) and cv_percent >= 0.0:
        n_eff = max(1.0, float(effective_droplet_count if effective_droplet_count is not None else 10))
        stat_sigma = 3.0 * (float(cv_percent) / 100.0) / math.sqrt(n_eff)
        sigma = max(sigma, stat_sigma)
    if coverage is not None and math.isfinite(coverage):
        cov = max(0.25, min(1.0, float(coverage)))
        sigma /= math.sqrt(cov)
    if conformal_p_median is not None and math.isfinite(conformal_p_median):
        # Inflate gently when rescued droplets sit close to the conformal anomaly boundary (p < 0.25).
        p = max(0.05, min(1.0, float(conformal_p_median)))
        if p < 0.25:
            sigma *= math.sqrt(0.25 / p)
    return float(min(max_noise_log, sigma))


def evaluate_event_trigger(
    *,
    measured_um: float,
    target_um: float,
    tolerance_um: float,
    stay_in_band_prob: float,
    candidate_in_band_prob: float,
    current_flow: Flow,
    candidate_flow: Flow,
    measurement_se_um: float | None = None,
    config: EventTriggerConfig | None = None,
) -> dict[str, Any]:
    """Event-triggered impulse control Bellman criterion + conformal uncertainty deadband.

    Decides whether a feedback-triggered syringe pump stop-restart transaction is justified:
      1. Conformal noise deadband: if the visual uncertainty interval
         [measured_um - z * se_um, measured_um + z * se_um] still overlaps the target band
         [target_um - tol, target_um + tol], hold silently (never chase single-window noise).
      2. Impulse switching criterion over horizon H:
           J_stay   = H * (1 - P_stay)
           J_switch = C_switch + (H - 1) * (1 - P_cand) + lambda_oil * max(0, ratio_cand - ratio_cur)
         Actuate ONLY when J_stay - J_switch > 0 and P_cand - P_stay >= min_prob_gain.
    """
    cfg = config or EventTriggerConfig()
    err_um = float(measured_um) - float(target_um)
    half_width_um = (
        float(cfg.conformal_z * max(0.0, measurement_se_um))
        if measurement_se_um is not None and math.isfinite(measurement_se_um)
        else 0.0
    )
    ci_lo = float(measured_um) - half_width_um
    ci_hi = float(measured_um) + half_width_um
    band_lo = float(target_um) - float(tolerance_um)
    band_hi = float(target_um) + float(tolerance_um)
    ci_overlaps_band = not (ci_hi < band_lo or ci_lo > band_hi)

    p_stay = float(np.clip(stay_in_band_prob, 0.0, 1.0))
    p_cand = float(np.clip(candidate_in_band_prob, 0.0, 1.0))
    ratio_cur = float(current_flow[0] / current_flow[1])
    ratio_cand = float(candidate_flow[0] / candidate_flow[1])
    oil_inc = max(0.0, ratio_cand - ratio_cur)

    h = float(cfg.horizon_windows)
    j_stay = h * (1.0 - p_stay)
    j_switch = cfg.switch_cost_windows + max(0.0, h - 1.0) * (1.0 - p_cand) + cfg.oil_penalty_weight * oil_inc
    net_benefit = j_stay - j_switch
    prob_gain = p_cand - p_stay

    if abs(err_um) <= tolerance_um:
        should_actuate = False
        reason = "within_target_band"
    elif half_width_um > 0.0 and ci_overlaps_band:
        should_actuate = False
        reason = "within_conformal_uncertainty_band"
    elif prob_gain < cfg.min_prob_gain:
        should_actuate = False
        reason = "insufficient_attainment_probability_gain"
    elif net_benefit <= 0.0:
        should_actuate = False
        reason = "impulse_switch_cost_exceeds_benefit"
    else:
        should_actuate = True
        reason = "event_trigger_actuate"

    return {
        "should_actuate": should_actuate,
        "reason": reason,
        "error_um": err_um,
        "conformal_interval_um": [ci_lo, ci_hi],
        "target_band_um": [band_lo, band_hi],
        "ci_overlaps_band": ci_overlaps_band,
        "stay_in_band_prob": p_stay,
        "candidate_in_band_prob": p_cand,
        "prob_gain": prob_gain,
        "expected_stay_cost": j_stay,
        "expected_switch_cost": j_switch,
        "net_benefit": net_benefit,
        "oil_ratio_increase": oil_inc,
    }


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
    geometry: ChannelGeometry | None = None,
    donor_geometry: ChannelGeometry = REFERENCE_50UM_GEOMETRY,
) -> CalibrationBelief:
    """Build an anchored Universal Kriging belief with linear trend in log(Q1/Q2).

    Supports scale-invariant transfer across channel geometries (e.g., 50 um donors ->
    80 / 100 um target chips) via matched flow ratio and superficial velocity coordinates.
    When ``geometry`` is None or matches ``donor_geometry``, reduces identically to the
    50 um coordinate formulation.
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
    coordinates = dimensionless_coordinates(grid_arr, geometry, donor_geometry)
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
        values = _evaluate_donor_shape_scale_invariant(
            shape, grid_arr, geometry=geometry, donor_geometry=donor_geometry
        )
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
