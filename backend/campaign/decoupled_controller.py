"""Productized CampaignController wrapping Physics-Trend Decoupled Quality-Guided MPC.

Connects ``backend.pid_control.model_library.decoupled_quality_mpc`` directly to
``backend.campaign.runners`` (paired closed-loop, long-horizon watch, live bench
gateway) while enforcing all AGENTS.md control priorities:
  1. Attain and hold user target diameter within tolerance;
  2. Minimize feedback-triggered pump stop-restart transactions (wait out
     settling dead-time and require persistent valid deviation before correcting);
  3. Prefer lower oil-to-water flow ratio Q1/Q2 among near-equivalent candidates;
  4. Never violate Q1 - Q2 >= 0.2 uL/min or fixed-Q2 constraints; silently hold
     when visual measurement windows are invalid, occluded, or unresolved.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..pid_control.model_library.decoupled_quality_mpc import (
    DEFAULT_PHYSICS_SLOPE_MEAN,
    DEFAULT_PHYSICS_SLOPE_SD,
    DEFAULT_PROBABILITY_EQUIVALENCE,
    DEFAULT_TARGET_QUALITY_FLOOR,
    REFERENCE_50UM_GEOMETRY,
    ChannelGeometry,
    EventTriggerConfig,
    adaptive_observation_noise_log,
    evaluate_event_trigger,
    physics_trend_belief,
    plan_bounded_oil_trajectory,
    select_decoupled_target_index,
)
from ..pid_control.model_library.local_transition_goal import TransitionReference
from ..pid_control.model_library.steady_specialization import SteadyNode
from ..vision.plug_geometry import DEFAULT_END_CORRECTION_WIDTHS, effective_area_px2
from .models import FlowPair, PumpTransactionRecord, WindowObservation
from .protocols import ControllerAction


def diameter_um_to_log_ratio(
    diameter_um: float,
    channel_width_um: float = 50.0,
    channel_height_um: float | None = None,
) -> float:
    """Invert volume-equivalent sphere diameter back to log(L/W) for rectangular/square duct."""
    height_um = channel_width_um if channel_height_um is None else float(channel_height_um)
    if diameter_um <= 0.0 or channel_width_um <= 0.0 or height_um <= 0.0:
        raise ValueError("diameter_um, channel_width_um, and channel_height_um must be positive")
    area = effective_area_px2(channel_width_um, height_um)
    volume = (math.pi / 6.0) * (diameter_um**3)
    length_um = (volume / area) + DEFAULT_END_CORRECTION_WIDTHS * channel_width_um
    ratio = max(length_um / channel_width_um, 1e-3)
    return math.log(ratio)


def log_ratio_to_diameter_um(
    log_ratio: float,
    channel_width_um: float = 50.0,
    channel_height_um: float | None = None,
) -> float:
    """Convert log(L/W) to volume-equivalent sphere diameter (um) for rectangular/square duct."""
    height_um = channel_width_um if channel_height_um is None else float(channel_height_um)
    area = effective_area_px2(channel_width_um, height_um)
    net_len = max(math.exp(log_ratio) - DEFAULT_END_CORRECTION_WIDTHS, 1e-6) * channel_width_um
    return float((6.0 * area * net_len / math.pi) ** (1.0 / 3.0))


class DecoupledQualityMPCController:
    """Standard CampaignController implementing Scale-Invariant Conformal Event-Triggered MPC."""

    def __init__(
        self,
        name: str = "decoupled_physics_quality_mpc",
        *,
        grid_flows: Sequence[FlowPair],
        prior_quality: Sequence[float] | None = None,
        donor_reference: TransitionReference | None = None,
        channel_width_um: float = 50.0,
        channel_geometry: ChannelGeometry | None = None,
        donor_geometry: ChannelGeometry = REFERENCE_50UM_GEOMETRY,
        event_trigger_config: EventTriggerConfig | None = None,
        enable_event_trigger: bool = True,
        max_step_ul_min: float = 22.0,
        settle_windows_after_move: int = 2,
        persistent_error_windows: int = 2,
        slope_prior_mean: float = DEFAULT_PHYSICS_SLOPE_MEAN,
        slope_prior_sd: float = DEFAULT_PHYSICS_SLOPE_SD,
        quality_floor: float = DEFAULT_TARGET_QUALITY_FLOOR,
        probability_equivalence: float = DEFAULT_PROBABILITY_EQUIVALENCE,
    ) -> None:
        if not grid_flows:
            raise ValueError("grid_flows must not be empty")
        self.name = name
        self._grid_pairs = list(grid_flows)
        self._grid_tuples = tuple(f.as_tuple() for f in self._grid_pairs)
        if prior_quality is not None:
            if len(prior_quality) != len(self._grid_pairs):
                raise ValueError("prior_quality length must match grid_flows")
            self._quality = np.asarray(prior_quality, dtype=np.float64)
        else:
            self._quality = np.ones(len(self._grid_pairs), dtype=np.float64)
        self._donor_ref = donor_reference
        if channel_geometry is not None:
            self._geometry = channel_geometry
            self._channel_width_um = float(channel_geometry.width_um)
            self._channel_height_um = float(channel_geometry.height_um)
        else:
            self._channel_width_um = float(channel_width_um)
            self._channel_height_um = float(channel_width_um)
            self._geometry = ChannelGeometry(width_um=self._channel_width_um, height_um=self._channel_height_um)
        self._donor_geometry = donor_geometry
        self._event_cfg = event_trigger_config or EventTriggerConfig()
        self._enable_event_trigger = bool(enable_event_trigger)
        self._max_step = float(max_step_ul_min)
        self._settle_windows = max(0, int(settle_windows_after_move))
        self._persistent_error_windows = max(1, int(persistent_error_windows))
        self._slope_mean = float(slope_prior_mean)
        self._slope_sd = float(slope_prior_sd)
        self._quality_floor = float(quality_floor)
        self._prob_eq = float(probability_equivalence)

        self._target_um: float = 75.0
        self._tolerance_um: float = 1.0
        self._min_coverage: float = 0.9
        self._belief = None
        self._pending_trajectory: list[FlowPair] = []
        self._windows_since_move: int = 0
        self._nominal_issued: bool = False
        self._observed_epochs: set[int] = set()
        self.decision_trace: list[dict[str, Any]] = []

    def _nearest_grid_index(self, flow: FlowPair) -> int:
        return min(
            range(len(self._grid_pairs)),
            key=lambda i: abs(self._grid_pairs[i].q1_ul_min - flow.q1_ul_min)
            + 10.0 * abs(self._grid_pairs[i].q2_ul_min - flow.q2_ul_min),
        )

    def reset(self, context: dict[str, Any]) -> None:
        protocol = context.get("protocol", {})
        self._target_um = float(protocol.get("target_diameter_um", 75.0))
        self._tolerance_um = float(protocol.get("tolerance_um", 1.0))
        self._min_coverage = float(protocol.get("min_window_coverage", 0.9))

        bf = context.get("baseline_flow", {})
        base_flow = FlowPair(
            float(bf.get("q1_ul_min", self._grid_pairs[0].q1_ul_min)),
            float(bf.get("q2_ul_min", self._grid_pairs[0].q2_ul_min)),
        )
        anchor_idx = self._nearest_grid_index(base_flow)
        anchor_flow = self._grid_tuples[anchor_idx]
        baseline_um = float(context.get("baseline_um", self._target_um))
        anchor_ratio = math.exp(
            diameter_um_to_log_ratio(baseline_um, self._channel_width_um, self._channel_height_um)
        )

        anchor_node = SteadyNode(
            chip=str(protocol.get("chip_id", "live_chip")),
            domain="live_closed_loop",
            flow=anchor_flow,
            mean_ratio=anchor_ratio,
            standard_error=max(0.01 * anchor_ratio, 0.005),
            source_sha256=("0" * 64,),
            quality_scope="reviewed_optical_candidate",
        )
        self._belief = physics_trend_belief(
            anchor_node,
            self._grid_tuples,
            self._donor_ref,
            slope_prior_mean=self._slope_mean,
            slope_prior_sd=self._slope_sd,
            geometry=self._geometry,
            donor_geometry=self._donor_geometry,
        )
        self._pending_trajectory = []
        self._windows_since_move = self._settle_windows
        self._nominal_issued = False
        self._observed_epochs = set()
        self.decision_trace = []

    def _measurement_se_um(self, obs: WindowObservation) -> float | None:
        if obs.center_um is None or obs.cv_percent is None or not math.isfinite(obs.cv_percent):
            return None
        n_eff = max(1.0, float(obs.effective_droplet_count if obs.effective_droplet_count is not None else max(obs.valid_frames, 1)))
        sigma_um = float(obs.center_um) * (float(obs.cv_percent) / 100.0)
        se = sigma_um / math.sqrt(n_eff)
        if obs.conformal_p_median is not None and math.isfinite(obs.conformal_p_median) and obs.conformal_p_median < 0.25:
            se *= math.sqrt(0.25 / max(float(obs.conformal_p_median), 0.05))
        return float(se)

    def _update_belief_from_observation(self, obs: WindowObservation) -> float | None:
        if self._belief is None or obs.flow_readback is None or obs.center_um is None:
            return None
        if not obs.is_valid(self._min_coverage) or obs.epoch in self._observed_epochs:
            return None
        idx = self._nearest_grid_index(obs.flow_readback)
        log_r = diameter_um_to_log_ratio(float(obs.center_um), self._channel_width_um, self._channel_height_um)
        obs_noise = adaptive_observation_noise_log(
            base_noise_log=0.015,
            cv_percent=obs.cv_percent,
            effective_droplet_count=obs.effective_droplet_count,
            coverage=obs.coverage,
            conformal_p_median=obs.conformal_p_median,
        )
        self._belief = self._belief.observe(idx, log_r, obs_noise)
        self._observed_epochs.add(obs.epoch)
        return obs_noise

    def _reanchor_for_persistent_drift(
        self,
        current_idx: int,
        obs: WindowObservation,
    ) -> float:
        """Shift belief baseline when confirmed steady-state drift invalidates old epoch memory."""
        assert self._belief is not None and obs.center_um is not None
        live_log_r = diameter_um_to_log_ratio(float(obs.center_um), self._channel_width_um, self._channel_height_um)
        weights = np.exp(self._belief.log_weights - float(np.max(self._belief.log_weights)))
        weights = weights / np.sum(weights)
        pred_cur = float(weights @ self._belief.means[:, current_idx])
        drift_delta = live_log_r - pred_cur
        if abs(drift_delta) > 1e-4:
            from ..pid_control.model_library.goal_calibration_design import CalibrationBelief

            obs_noise = adaptive_observation_noise_log(
                base_noise_log=0.015,
                cv_percent=obs.cv_percent,
                effective_droplet_count=obs.effective_droplet_count,
                coverage=obs.coverage,
                conformal_p_median=obs.conformal_p_median,
            )
            shifted = CalibrationBelief(
                self._belief.means + drift_delta,
                self._belief.covariance.copy(),
                self._belief.log_weights.copy(),
                self._belief.noise,
            )
            self._belief = shifted.observe(current_idx, live_log_r, obs_noise)
        return drift_delta

    def propose(
        self,
        observation: WindowObservation,
        history: Sequence[WindowObservation],
        transactions: Sequence[PumpTransactionRecord],
    ) -> ControllerAction:
        # 1. Never act on invalid, occluded, filament-alert, or unresolved windows.
        if (
            observation.filament_frame_fraction is not None
            and observation.filament_frame_fraction > self._event_cfg.max_filament_fraction
        ):
            self.decision_trace.append(
                {
                    "window": observation.window_index,
                    "action": "hold",
                    "reason": "abstain_filament_alert",
                    "filament_frame_fraction": observation.filament_frame_fraction,
                }
            )
            return ControllerAction(kind="hold", reason="abstain_filament_alert")

        if not observation.is_valid(self._min_coverage) or observation.center_um is None:
            self.decision_trace.append({"window": observation.window_index, "action": "hold", "reason": "invalid_or_abstained_window"})
            return ControllerAction(kind="hold", reason="abstain_non_valid_window")

        self._windows_since_move += 1
        current_flow = observation.flow_readback or self._grid_pairs[0]
        current_idx = self._nearest_grid_index(current_flow)

        # 2. If continuing a planned multi-step bounded trajectory, execute next hop after settle.
        if self._pending_trajectory:
            if self._windows_since_move < self._settle_windows:
                return ControllerAction(kind="hold", reason="settling_before_next_hop")
            nxt = self._pending_trajectory.pop(0)
            self._windows_since_move = 0
            kind = "nominal_step" if not self._nominal_issued else "feedback_correction"
            self._nominal_issued = True
            self.decision_trace.append({"window": observation.window_index, "action": kind, "target": nxt.to_dict(), "reason": "bounded_trajectory_hop"})
            return ControllerAction(kind=kind, target_flow=nxt, reason="bounded_trajectory_hop")

        # 3. Wait out hydraulic/transport settling dead-time before judging post-action error.
        if self._nominal_issued and self._windows_since_move < self._settle_windows:
            return ControllerAction(kind="hold", reason="settling_dead_time")

        # Update online Universal Kriging belief with visual-uncertainty-adapted noise R_t.
        obs_noise_log = self._update_belief_from_observation(observation)

        # 4. Already inside target band -> hold silently (minimize pump restarts!).
        err_um = float(observation.center_um) - self._target_um
        if abs(err_um) <= self._tolerance_um:
            self.decision_trace.append({"window": observation.window_index, "action": "hold", "err_um": err_um, "reason": "within_target_band"})
            return ControllerAction(kind="hold", reason="within_target_band")

        # 5. For feedback correction (after nominal move), require persistent deviation across consecutive valid windows.
        if self._nominal_issued:
            recent_valid = [
                w for w in history[-self._persistent_error_windows :]
                if w.is_valid(self._min_coverage) and w.epoch == observation.epoch and w.center_um is not None
            ]
            if len(recent_valid) < self._persistent_error_windows:
                return ControllerAction(kind="hold", reason="awaiting_persistent_deviation_confirmation")
            same_sign = all(
                (float(w.center_um) - self._target_um) * err_um > 0.0
                and abs(float(w.center_um) - self._target_um) > self._tolerance_um
                for w in recent_valid
            )
            if not same_sign:
                return ControllerAction(kind="hold", reason="transient_fluctuation_no_correction")

            # Conformal noise pre-check BEFORE re-anchoring belief: if the current measurement's
            # uncertainty interval still overlaps the target band, do NOT corrupt the belief with
            # noisy frames or trigger an actuation.
            if self._enable_event_trigger:
                se_um = self._measurement_se_um(observation)
                if se_um is not None and se_um > 0.0:
                    half_w = self._event_cfg.conformal_z * se_um
                    ci_lo = float(observation.center_um) - half_w
                    ci_hi = float(observation.center_um) + half_w
                    band_lo = self._target_um - self._tolerance_um
                    band_hi = self._target_um + self._tolerance_um
                    if not (ci_hi < band_lo or ci_lo > band_hi):
                        self.decision_trace.append(
                            {
                                "window": observation.window_index,
                                "action": "hold",
                                "reason": "within_conformal_uncertainty_band",
                                "conformal_interval_um": [ci_lo, ci_hi],
                            }
                        )
                        return ControllerAction(kind="hold", reason="within_conformal_uncertainty_band")

            # Persistent statistically significant deviation on an already-observed epoch:
            # re-anchor belief baseline for genuine physical drift (e.g., viscosity/temperature shift).
            if observation.epoch in self._observed_epochs:
                self._reanchor_for_persistent_drift(current_idx, observation)

        # 6. Select optimal flow via Scale-Invariant Decoupled Physics-Trend Belief + Quality Floor Gate.
        assert self._belief is not None
        lo_log = diameter_um_to_log_ratio(
            max(1.0, self._target_um - self._tolerance_um), self._channel_width_um, self._channel_height_um
        )
        hi_log = diameter_um_to_log_ratio(
            self._target_um + self._tolerance_um, self._channel_width_um, self._channel_height_um
        )
        candidates = [i for i in range(len(self._grid_pairs)) if i != current_idx]
        if not candidates:
            return ControllerAction(kind="hold", reason="no_alternative_grid_setting")

        chosen_idx, meta = select_decoupled_target_index(
            self._belief,
            (lo_log, hi_log),
            candidates,
            self._quality,
            self._grid_tuples,
            current_idx,
            quality_mode="floor_gate",
            quality_floor=self._quality_floor,
            probability_equivalence=self._prob_eq,
        )
        if chosen_idx is None:
            return ControllerAction(kind="hold", reason="no_feasible_candidate")

        # 7. Event-triggered conformal deadband + impulse switching-cost gate for feedback corrections.
        trigger_eval: dict[str, Any] | None = None
        if self._nominal_issued and self._enable_event_trigger:
            band_probs = np.asarray(self._belief.band_probabilities((lo_log, hi_log)), dtype=np.float64)
            trigger_eval = evaluate_event_trigger(
                measured_um=float(observation.center_um),
                target_um=self._target_um,
                tolerance_um=self._tolerance_um,
                stay_in_band_prob=float(band_probs[current_idx]),
                candidate_in_band_prob=float(band_probs[chosen_idx]),
                current_flow=self._grid_tuples[current_idx],
                candidate_flow=self._grid_tuples[chosen_idx],
                measurement_se_um=self._measurement_se_um(observation),
                config=self._event_cfg,
            )
            if not trigger_eval["should_actuate"]:
                self.decision_trace.append(
                    {
                        "window": observation.window_index,
                        "action": "hold",
                        "reason": trigger_eval["reason"],
                        "obs_noise_log": obs_noise_log,
                        "event_trigger": trigger_eval,
                    }
                )
                return ControllerAction(kind="hold", reason=str(trigger_eval["reason"]))

        goal_flow = self._grid_pairs[chosen_idx]
        traj_tuples = plan_bounded_oil_trajectory(
            self._grid_tuples[current_idx],
            goal_flow.as_tuple(),
            self._grid_tuples,
            max_step_ul_min=self._max_step,
        )
        if not traj_tuples:
            return ControllerAction(kind="hold", reason="target_unreachable_under_step_limit")

        traj_pairs = [FlowPair(q[0], q[1]) for q in traj_tuples]
        first_hop = traj_pairs[0]
        self._pending_trajectory = traj_pairs[1:]
        kind = "nominal_step" if not self._nominal_issued else "feedback_correction"
        self._nominal_issued = True
        self._windows_since_move = 0
        pred_d = log_ratio_to_diameter_um(
            float(self._belief.means[0, chosen_idx]), self._channel_width_um, self._channel_height_um
        )
        self.decision_trace.append(
            {
                "window": observation.window_index,
                "action": kind,
                "goal_flow": goal_flow.to_dict(),
                "first_hop": first_hop.to_dict(),
                "hops_remaining": len(self._pending_trajectory),
                "predicted_diameter_um": pred_d,
                "obs_noise_log": obs_noise_log,
                "event_trigger": trigger_eval,
                "meta": meta,
            }
        )
        return ControllerAction(
            kind=kind,
            target_flow=first_hop,
            reason=f"decoupled_physics_mpc_{kind}",
            predicted_diameter_um=pred_d,
        )
