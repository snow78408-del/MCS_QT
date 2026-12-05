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
from dataclasses import dataclass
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
from ..vision.plug_geometry import (
    conditional_plug_metrology, equivalent_sphere_diameter_px, plug_length_px_from_equivalent_diameter,
)
from ..pump_hardware.invariants import q1_is_strictly_above_q2
from .live_gateway import encode_ts_pump_flow
from .models import FlowPair, PumpTransactionRecord, WindowObservation
from .protocols import ControllerAction


def diameter_um_to_log_ratio(
    diameter_um: float,
    channel_width_um: float = 50.0,
    channel_height_um: float | None = None,
    volume_correction_factor: float = 1.0,
) -> float:
    """Invert volume-equivalent sphere diameter back to log(L/W) for rectangular/square duct."""
    height_um = channel_width_um if channel_height_um is None else float(channel_height_um)
    conditional_plug_metrology(channel_width_um, height_um, volume_correction_factor)
    length = plug_length_px_from_equivalent_diameter(diameter_um, height_um, channel_width_um,
                                                     volume_correction_factor)
    return math.log(length / channel_width_um)


def log_ratio_to_diameter_um(
    log_ratio: float,
    channel_width_um: float = 50.0,
    channel_height_um: float | None = None,
    volume_correction_factor: float = 1.0,
) -> float:
    """Convert log(L/W) to volume-equivalent sphere diameter (um) for rectangular/square duct."""
    height_um = channel_width_um if channel_height_um is None else float(channel_height_um)
    conditional_plug_metrology(channel_width_um, height_um, volume_correction_factor)
    return equivalent_sphere_diameter_px(math.exp(log_ratio) * channel_width_um, height_um,
                                         channel_width_um, volume_correction_factor)


@dataclass(frozen=True)
class TargetAuthority:
    """Current-chip target band and independently admitted flow supports."""

    confirmed_band_um: tuple[float, float]
    safe_support: tuple[tuple[FlowPair, tuple[float, float]], ...] = ()

    def __post_init__(self) -> None:
        for left, right in (self.confirmed_band_um, *(band for _, band in self.safe_support)):
            if not 0 < left <= right or not math.isfinite(right):
                raise ValueError("Positive ordered finite diameter bands are required")
        if len({flow for flow, _ in self.safe_support}) != len(self.safe_support):
            raise ValueError("Safe flow supports must be unique")


class DecoupledQualityMPCController:
    """Standard CampaignController implementing Scale-Invariant Conformal Event-Triggered MPC."""

    def __init__(
        self,
        name: str = "decoupled_physics_quality_mpc",
        *,
        grid_flows: Sequence[FlowPair],
        prior_quality: Sequence[float] | None = None,
        donor_reference: TransitionReference | None = None,
        calibration_nodes: Sequence[SteadyNode] = (),
        channel_width_um: float = 50.0,
        channel_geometry: ChannelGeometry | None = None,
        volume_correction_factor: float = 1.0,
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
        target_authority: TargetAuthority | None = None,
    ) -> None:
        if not grid_flows:
            raise ValueError("grid_flows must not be empty")
        self.name = name
        self._grid_pairs = list(grid_flows)
        self._grid_tuples = tuple(f.as_tuple() for f in self._grid_pairs)
        encoded_grid = [FlowPair(*(encode_ts_pump_flow(value) for value in flow)) for flow in self._grid_tuples]
        if len(set(encoded_grid)) != len(encoded_grid):
            raise ValueError("Grid points must remain distinct after TS encoding")
        self._target_authority = target_authority
        if target_authority is not None and any(
            flow not in self._grid_pairs for flow, _ in target_authority.safe_support
        ):
            raise ValueError("Safe flow support must be a member of the controller grid")
        if prior_quality is not None:
            if len(prior_quality) != len(self._grid_pairs):
                raise ValueError("prior_quality length must match grid_flows")
            self._quality = np.asarray(prior_quality, dtype=np.float64)
            if self._quality.ndim != 1 or not np.all(np.isfinite(self._quality) & (0 <= self._quality) & (self._quality <= 1)):
                raise ValueError("Finite quality probabilities in [0, 1] required")
        else:
            self._quality = np.full(len(self._grid_pairs), 0.5, dtype=np.float64)
        self._quality_source = "supplied" if prior_quality is not None else "neutral_unknown"
        self._donor_ref = donor_reference
        self._calibration_nodes = tuple(calibration_nodes)
        if channel_geometry is not None:
            self._geometry = channel_geometry
            self._channel_width_um = float(channel_geometry.width_um)
            self._channel_height_um = float(channel_geometry.height_um)
        else:
            self._channel_width_um = float(channel_width_um)
            self._channel_height_um = float(channel_width_um)
            self._geometry = ChannelGeometry(width_um=self._channel_width_um, height_um=self._channel_height_um)
        self._donor_geometry = donor_geometry
        self._volume_correction_factor = float(volume_correction_factor)
        self.metrology = conditional_plug_metrology(self._channel_width_um, self._channel_height_um,
                                                    self._volume_correction_factor)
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
        self._belief = None
        baseline_um = context.get("baseline_um")
        if (isinstance(baseline_um, bool) or not isinstance(baseline_um, (int, float))
                or not math.isfinite(baseline_um) or baseline_um <= 0):
            raise ValueError("A valid measured baseline_um is required before MPC is ready")
        baseline_metrology = context.get("baseline_metrology")
        if ((baseline_metrology is not None and baseline_metrology != self.metrology)
                or (baseline_metrology is None and self._volume_correction_factor != 1.0)):
            raise ValueError("Baseline metrology does not match the controller")
        protocol = context.get("protocol", {})
        self._target_um = float(protocol.get("target_diameter_um", 75.0))
        self._tolerance_um = float(protocol.get("tolerance_um", 1.0))
        if not (math.isfinite(self._target_um) and math.isfinite(self._tolerance_um)
                and self._target_um > 0 and self._tolerance_um >= 0):
            raise ValueError("A finite positive target and nonnegative tolerance are required")
        self._min_coverage = float(protocol.get("min_window_coverage", 0.9))
        fixed_water = protocol.get("fixed_q2_ul_min")
        if fixed_water is not None and any(abs(flow.q2_ul_min - float(fixed_water)) > .05 for flow in self._grid_pairs):
            raise ValueError("Grid violates the protocol's fixed Q2 branch")

        bf = context.get("baseline_flow", {})
        base_flow = FlowPair(
            float(bf.get("q1_ul_min", self._grid_pairs[0].q1_ul_min)),
            float(bf.get("q2_ul_min", self._grid_pairs[0].q2_ul_min)),
        )
        anchor_idx = self._nearest_grid_index(base_flow)
        if not base_flow.matches(self._grid_pairs[anchor_idx]):
            raise ValueError("Measured baseline flow must be on the supported grid")
        anchor_flow = self._grid_tuples[anchor_idx]
        anchor_ratio = math.exp(self._to_log_ratio(baseline_um))

        chip = str(protocol.get("chip_id", "live_chip"))
        calibration = {node.flow: node for node in self._calibration_nodes}
        domains = {(node.domain, node.quality_scope) for node in self._calibration_nodes}
        if (
            len(calibration) != len(self._calibration_nodes)
            or len(domains) > 1
            or any(node.chip != chip or node.flow not in self._grid_tuples for node in self._calibration_nodes)
        ):
            raise ValueError("Calibration nodes must be distinct grid points from one compatible current chip")
        domain, scope = next(iter(domains), ("live_closed_loop", "reviewed_optical_candidate"))
        anchor_node = calibration.get(anchor_flow) or SteadyNode(
            chip=chip,
            domain=domain,
            flow=anchor_flow,
            mean_ratio=anchor_ratio,
            standard_error=max(0.01 * anchor_ratio, 0.005),
            source_sha256=("0" * 64,),
            quality_scope=scope,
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
        for flow, node in calibration.items():
            if flow != anchor_flow:
                self._belief = self._belief.observe(
                    self._grid_tuples.index(flow), math.log(node.mean_ratio),
                    node.standard_error / node.mean_ratio,
                )
        self._windows_since_move = self._settle_windows
        self._nominal_issued = False
        self._observed_epochs = set()
        self.decision_trace = []

    def _to_log_ratio(self, diameter_um: float) -> float:
        return diameter_um_to_log_ratio(diameter_um, self._channel_width_um, self._channel_height_um,
                                        self._volume_correction_factor)

    def _to_diameter_um(self, log_ratio: float) -> float:
        return log_ratio_to_diameter_um(log_ratio, self._channel_width_um, self._channel_height_um,
                                       self._volume_correction_factor)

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
        log_r = self._to_log_ratio(float(obs.center_um))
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
        live_log_r = self._to_log_ratio(float(obs.center_um))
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
        if self._belief is None:
            return ControllerAction(kind="hold", reason="missing_measured_baseline")
        current_flow = observation.flow_readback
        last_transaction = transactions[-1] if transactions else None
        trace = dict(window=observation.window_index, metrology=dict(self.metrology),
                     current_flow_readback=current_flow.to_dict() if current_flow else None)
        if last_transaction is not None:
            flows = {field: getattr(last_transaction, field) for field in ("requested", "encoded", "readback")}
            trace["prior_transaction_flows"] = {field: flow.to_dict() for field, flow in flows.items()}
            trace["prior_transaction_min_gap_ul_min"] = min(f.q1_ul_min - f.q2_ul_min for f in flows.values())
            if not last_transaction.ok or not all(q1_is_strictly_above_q2(*f.as_tuple()) for f in flows.values()):
                self.decision_trace.append(dict(trace, action="hold", reason="unverified_pump_transaction"))
                return ControllerAction(kind="hold", reason="unverified_pump_transaction")

        authority = self._target_authority
        authorized: set[FlowPair] | None = None
        supported: set[FlowPair] | None = None
        if authority is not None:
            lo, hi = authority.confirmed_band_um
            supported = {flow for flow, _ in authority.safe_support}
            supported_grid = tuple(flow.as_tuple() for flow in self._grid_pairs
                                   if flow in supported and self._quality[self._grid_pairs.index(flow)] >= self._quality_floor)
            if self._target_um < lo or self._target_um > hi:
                authorized = {
                    flow for flow, (low, high) in authority.safe_support
                    if low <= self._target_um <= high and flow.as_tuple() in supported_grid and current_flow is not None
                    and (current_flow.matches(flow) or plan_bounded_oil_trajectory(
                        current_flow.as_tuple(), flow.as_tuple(), supported_grid, max_step_ul_min=self._max_step))
                }
                if not authorized:
                    self.decision_trace.append(dict(trace, action="hold", event="out_of_domain_rejected",
                                                    reason="out_of_domain_rejected", target_um=self._target_um,
                                                    confirmed_band_um=authority.confirmed_band_um))
                    return ControllerAction(kind="hold", reason="out_of_domain_rejected")
        if (observation.metrology is not None and observation.metrology != self.metrology
                or observation.metrology is None and self._volume_correction_factor != 1.0):
            return ControllerAction(kind="hold", reason="incompatible_observation_metrology")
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
            self.decision_trace.append(dict(trace, action="hold", reason="invalid_or_abstained_window",
                                            measurement_quality=observation.measurement_quality))
            return ControllerAction(kind="hold", reason="abstain_non_valid_window")

        self._windows_since_move += 1
        if observation.flow_readback is None:
            return ControllerAction(kind="hold", reason="flow_readback_unavailable")
        assert current_flow is not None
        current_idx = self._nearest_grid_index(current_flow)
        if not current_flow.matches(self._grid_pairs[current_idx]):
            return ControllerAction(kind="hold", reason="flow_readback_outside_grid")

        # Wait for post-action settling before evaluating a new plan.
        if self._nominal_issued and self._windows_since_move < self._settle_windows:
            return ControllerAction(kind="hold", reason="settling_dead_time")

        err_um = float(observation.center_um) - self._target_um
        if abs(err_um) <= self._tolerance_um:
            self._update_belief_from_observation(observation)
            self.decision_trace.append(dict(trace, action="hold", err_um=err_um, reason="within_target_band"))
            return ControllerAction(kind="hold", reason="within_target_band")

        # 5. For feedback correction (after nominal move), require persistent deviation across consecutive valid windows.
        if self._nominal_issued:
            recent_valid = [
                w for w in history[-self._persistent_error_windows :]
                if w.is_valid(self._min_coverage) and w.epoch == observation.epoch and w.center_um is not None
                and (w.filament_frame_fraction is None or w.filament_frame_fraction <= self._event_cfg.max_filament_fraction)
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

            if observation.epoch in self._observed_epochs:
                self._reanchor_for_persistent_drift(current_idx, observation)

        obs_noise_log = self._update_belief_from_observation(observation)

        # Plan again from the verified operating point after each action.
        assert self._belief is not None
        lo_log = self._to_log_ratio(max(1e-6, self._target_um - self._tolerance_um))
        hi_log = self._to_log_ratio(self._target_um + self._tolerance_um)
        target_pool = authorized if authorized is not None else supported
        candidates = [i for i, flow in enumerate(self._grid_pairs)
                      if i != current_idx and (target_pool is None or flow in target_pool)]
        if not candidates:
            return ControllerAction(kind="hold", reason="no_alternative_grid_setting")

        quality = self._quality if supported is None else np.array([
            value if flow in supported else -1.
            for flow, value in zip(self._grid_pairs, self._quality, strict=True)
        ])
        chosen_idx, meta = select_decoupled_target_index(
            self._belief,
            (lo_log, hi_log),
            candidates,
            quality,
            self._grid_tuples,
            current_idx,
            quality_mode="floor_gate",
            quality_floor=self._quality_floor,
            probability_equivalence=self._prob_eq,
            max_step_ul_min=self._max_step,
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
                planned_restarts=len(meta["trajectory"]),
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
        first_hop = FlowPair(*meta["trajectory"][0])
        encoded_first_hop = FlowPair(*(encode_ts_pump_flow(value) for value in first_hop.as_tuple()))
        first_hop_idx = self._grid_tuples.index(first_hop.as_tuple())
        kind = "nominal_step" if not self._nominal_issued else "feedback_correction"
        try:
            pred_d = self._to_diameter_um(float(self._belief.weights @ self._belief.means[:, first_hop_idx]))
        except (ValueError, OverflowError):
            return ControllerAction(kind="hold", reason="invalid_conditional_diameter_prediction")
        self._nominal_issued = True
        self._windows_since_move = 0
        self.decision_trace.append(
            {
                **trace,
                "action": kind,
                "goal_flow": goal_flow.to_dict(),
                "first_hop": first_hop.to_dict(),
                "first_hop_encoded": encoded_first_hop.to_dict(),
                "remaining_planned_hops": len(meta["trajectory"]) - 1,
                "predicted_diameter_um": pred_d,
                "metrology": dict(self.metrology),
                "quality_prior_source": self._quality_source,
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
