"""Executable bounds for the normal operating domain of Tier 1 control."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from .tier1_control import Tier1Settings


@dataclass(frozen=True, slots=True)
class ISSInputs:
    measurement_um: float
    restart_mismatch_um: float
    static_mismatch_um: float
    unmodeled_dynamics_um: float
    drift_per_second_um: float
    max_accepted_gap_s: float
    terminal_band_um: float

    def __post_init__(self) -> None:
        values = (self.measurement_um, self.restart_mismatch_um, self.static_mismatch_um,
                  self.unmodeled_dynamics_um, self.drift_per_second_um, self.max_accepted_gap_s,
                  self.terminal_band_um)
        if not all(math.isfinite(x) and x >= 0 for x in values) or self.max_accepted_gap_s == 0:
            raise ValueError("Nonnegative finite disturbance bounds and positive observation gap required")

    @property
    def innovation_um(self) -> float:
        return self.measurement_um + self.restart_mismatch_um + self.static_mismatch_um + self.unmodeled_dynamics_um


def iss_envelope(settings: Tier1Settings, bounds: ISSInputs, initial_error_um: float, updates: int) -> dict:
    if not math.isfinite(initial_error_um) or initial_error_um < 0 or updates < 0:
        raise ValueError("Nonnegative initial error and update count required")
    rho = 1.0 - settings.observer_k_min
    drift = bounds.drift_per_second_um * bounds.max_accepted_gap_s
    bias_final = bounds.innovation_um + rho * drift / (1.0 - rho)
    bias_bound = bias_final + rho**updates * max(0.0, initial_error_um - bias_final)
    tracking_addition = (bounds.terminal_band_um + bounds.static_mismatch_um + bounds.unmodeled_dynamics_um
                         + bounds.restart_mismatch_um + drift)
    return dict(rho_upper=rho, bias_invariant_um=bias_final, bias_bound_um=bias_bound,
                tracking_invariant_um=bias_final + tracking_addition,
                tracking_bound_um=bias_bound + tracking_addition)


def verify_transactions(case: dict, settings: Tier1Settings) -> dict:
    confirmed = [tx for tx in case["transitions"] if tx["ok"]][:case["confirmed_restarts"]]
    spacing = [right["stop_started_s"] - left["run_verified_s"] for left, right in zip(confirmed, confirmed[1:])]
    windows = case["trace"]
    # Include preflight and final transaction in the observation period.
    start = case["baseline"][0]["window"]["source_start_s"] if case["baseline"] else 0.0
    end = max([start, *(row["window"]["source_end_s"] for row in windows),
               *(tx["run_verified_s"] for tx in confirmed)])
    duration = end - start
    strict_bound = 1.0 + duration / settings.response_wait_s
    legal = [row["decision"]["hold_feasible"] for row in windows]
    updates = [row["decision"] for row in windows if "observer_gain" in row["decision"]]
    gains = [row["observer_gain"] for row in updates]
    steady = [row["observer_gain"] for row in updates if row["flow_progress"] >= settings.observer_settled_fraction]
    rho_upper = 1 - min(settings.observer_k_max, settings.observer_process_variance /
                        (settings.observer_process_variance + settings.observer_measurement_variance))
    return dict(hold_pass=sum(x is True for x in legal), hold_total=len(legal),
                confirmed=len(confirmed), minimum_confirmed_separation_s=min(spacing, default=None),
                minimum_response_wait_s=settings.response_wait_s,
                dead_time_verified=all(t >= settings.response_wait_s - 1e-8 for t in spacing),
                interval_s=duration, count_strict_upper=strict_bound, count_verified=len(confirmed) < strict_bound,
                rho_observed=max((1 - k for k in steady), default=None),
                rho_upper=rho_upper, accepted_updates=len(gains), steady_updates=len(steady),
                observer_gain_verified=(all(0 < k <= settings.observer_k_max + 1e-12 for k in gains)
                                        and all(1 - k <= rho_upper + 1e-12 for k in steady)))


def verify_bias_sequence(rows: Sequence[tuple[float, float, float, float]], settings: Tier1Settings,
                         bounds: ISSInputs, *, initial_time_s: float, initial_bias_um: float) -> dict:
    """Audit accepted (time, latent bias, signed innovation disturbance, resulting estimate)."""
    previous = initial_time_s
    previous_bias = initial_bias_um
    measurements = []
    for index, (time, latent, noise, estimate) in enumerate(rows, 1):
        gap = time - previous
        if gap <= 0 or not all(math.isfinite(x) for x in (gap, latent, noise, estimate)):
            raise ValueError("Finite and chronological accepted observations required")
        drift = abs(latent - previous_bias)
        eligible = (gap <= bounds.max_accepted_gap_s + 1e-9 and abs(noise) <= bounds.innovation_um + 1e-9
                    and drift <= gap * bounds.drift_per_second_um + 1e-9
                    and abs(latent) <= settings.bias_limit_um and abs(previous_bias) <= settings.bias_limit_um)
        envelope = iss_envelope(settings, bounds, abs(initial_bias_um), index)
        error = abs(latent - estimate)
        measurements.append(dict(index=index, time_s=time, error_um=error, bound_um=envelope["bias_bound_um"],
                                 gap_s=gap, assumptions_verified=eligible,
                                 within_bound=error <= envelope["bias_bound_um"] + 1e-9))
        previous, previous_bias = time, latent
    return dict(samples=measurements, count=len(measurements),
                all_assumptions_verified=bool(rows) and all(r["assumptions_verified"] for r in measurements),
                all_within_bound=bool(rows) and all(r["within_bound"] for r in measurements))


def verify_joint_tracking(rows: Sequence[dict], settings: Tier1Settings, bounds: ISSInputs, *,
                          initial_time_s: float, initial_bias_um: float, equilibrium_gain: float) -> dict:
    """Propagate the two-state observer's output ISS bound along the actual closed loop."""
    gain_span = settings.gain_bounds[1] - settings.gain_bounds[0]
    prev_time, prev_x, prev_bias = initial_time_s, 0.0, initial_bias_um
    envelope = abs(initial_bias_um)
    samples = []
    previous_estimate = None
    prefix_valid = True
    for index, row in enumerate(rows, 1):
        d = row["decision"]
        e = row["plant_evidence"]
        time = row["window"]["source_end_s"]
        gap = time - prev_time
        x, steady_x = d["observer_log_flow_delta"], d["log_flow_delta"]
        b = e["initial_steady_um"] - d["anchor_um"] + e["drift_um"]
        k = d["observer_gain"]
        k_b, k_g = d["observer_joint_gain"]
        p_b, p_g = d["projection_delta"]
        projection = abs(p_b + x * p_g)
        current_prior = (d["prior_bias_um"], d["prior_slope_um"])
        noise = d["innovation_um"] + current_prior[0] + x * current_prior[1] - b - x * equilibrium_gain
        residual_mean = d["restart_residual_um"]
        truth = row["true_diameter_um"]
        measurement = row["window"]["median_um"]
        static_error = abs(e["steady_um"] - e["initial_steady_um"] - steady_x * equilibrium_gain)
        sensor_error = abs(measurement - truth)
        restart_error = abs(e["pulse_um"] - residual_mean)
        dynamic_error = abs(truth - e["steady_um"] - e["drift_um"] - e["pulse_um"]
                            + (steady_x - x) * equilibrium_gain)
        recursion_ok = (math.isclose(k, k_b + x * k_g, abs_tol=1e-11)
                        and (previous_estimate is None or current_prior == previous_estimate)
                        and math.isclose(d["bias_um"], current_prior[0] + k_b*d["innovation_um"] + p_b, abs_tol=1e-10)
                        and math.isclose(d["slope_um"], current_prior[1] + k_g*d["innovation_um"] + p_g, abs_tol=1e-10))
        eligible = (recursion_ok and 0 < gap <= bounds.max_accepted_gap_s + 1e-9
                    and abs(b - prev_bias) <= bounds.drift_per_second_um * gap + 1e-9
                    and abs(b) <= settings.bias_limit_um and settings.gain_bounds[0] <= equilibrium_gain <= settings.gain_bounds[1]
                    and 0 < k <= settings.observer_k_max + 1e-9 and abs(noise) <= bounds.innovation_um + 1e-9
                    and sensor_error <= bounds.measurement_um and restart_error <= bounds.restart_mismatch_um
                    and static_error <= bounds.static_mismatch_um and dynamic_error <= bounds.unmodeled_dynamics_um)
        prefix_valid &= eligible
        transfer = abs(x - prev_x) * gain_span
        envelope = ((1 - k) * (envelope + bounds.drift_per_second_um * gap + transfer)
                    + k * bounds.innovation_um + projection)
        error = abs(b + x * equilibrium_gain - d["bias_um"] - x * d["slope_um"])
        # Algebraic transfer to actual flow cancels the modelled FOPDT term when recovering plant output.
        predicted_window = d["anchor_um"] + d["bias_um"] + x * d["slope_um"] + residual_mean
        band = abs(predicted_window - row["target_um"])
        tracking_bound = band + envelope + bounds.static_mismatch_um + bounds.restart_mismatch_um + bounds.unmodeled_dynamics_um
        tracking_error = abs(truth - row["target_um"])
        samples.append(dict(index=index, time_s=time, error_um=error, bound_um=envelope, rho=1 - k, gap_s=gap,
                            noise_um=noise, measurement_error_um=sensor_error, restart_error_um=restart_error,
                            dynamic_error_um=dynamic_error, static_error_um=static_error, recursion_verified=recursion_ok,
                            assumptions_verified=eligible, within_bound=error <= envelope + 1e-9,
                            tracking_applicable=prefix_valid, tracking_error_um=tracking_error,
                            tracking_bound_um=tracking_bound, tracking_within_bound=prefix_valid and tracking_error <= tracking_bound + 1e-9,
                            terminal_band=abs(d["steady_um"] - row["target_um"]) <= bounds.terminal_band_um))
        previous_estimate = d["bias_um"], d["slope_um"]
        prev_time, prev_x, prev_bias = time, x, b
    return dict(samples=samples, accepted_updates=len(samples),
                recursions_verified=sum(r["recursion_verified"] for r in samples),
                assumptions_verified=sum(r["assumptions_verified"] for r in samples),
                tracking_applicable=sum(r["tracking_applicable"] for r in samples),
                tracking_within=sum(r["tracking_within_bound"] for r in samples))
