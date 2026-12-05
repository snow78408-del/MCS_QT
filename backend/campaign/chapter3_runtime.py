"""Time, observation and transaction checks for the Chapter 3 campaign."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

from .gates import check_baseline_ready, check_steady_windows, evaluate_hold_qualification
from .live_gateway import encode_ts_pump_flow
from .models import CampaignProtocol, FlowPair, PumpTransactionRecord, WindowObservation
from .protocols import BenchGateway, CampaignController


@dataclass(frozen=True, slots=True)
class Chapter3Timing:
    baseline_wait_s: float
    baseline_timeout_s: float
    main_duration_s: float
    watch_duration_s: float
    max_transaction_s: float
    max_step_ul_min: float | None
    record_baseline_drift: bool
    max_adjustments: int | None
    min_post_adjustment_s: float
    post_adjustment_stable_windows: int
    end_after_confirmed_hold: bool

    @classmethod
    def from_protocol(cls, protocol: CampaignProtocol) -> Chapter3Timing:
        options = protocol.metadata.get("chapter3", {})
        if protocol.window_period_s != 10.0:
            raise ValueError("Chapter 3 uses ten-second observation windows")
        baseline_wait = float(options.get("baseline_wait_s", 0.0))
        baseline_timeout = float(options.get("baseline_timeout_s", baseline_wait + 120.0))
        main = protocol.max_acquisition_s + protocol.hold_windows * protocol.window_period_s
        watch = float(options.get("watch_duration_s", main))
        transaction = float(options.get("max_transaction_s", 10.0))
        step = options.get("max_step_ul_min")
        record_drift = options.get("record_baseline_drift", False)
        max_adjustments = options.get("max_adjustments")
        adjustment_wait = float(options.get("min_post_adjustment_s", 0.0))
        steady_windows = options.get("post_adjustment_stable_windows", 0)
        end_on_hold = options.get("end_after_confirmed_hold", False)
        if not all(math.isfinite(v) for v in (baseline_wait, baseline_timeout, watch, transaction, adjustment_wait)):
            raise ValueError("Chapter 3 timing must be finite")
        if (baseline_wait < 0 or baseline_timeout < baseline_wait + protocol.hold_windows * 10
                or watch < main or transaction <= 0):
            raise ValueError("Invalid Chapter 3 timing")
        if step is not None and (not math.isfinite(float(step)) or float(step) <= 0):
            raise ValueError("Invalid Chapter 3 maximum step")
        if type(record_drift) is not bool:
            raise ValueError("record_baseline_drift must be a boolean")
        if max_adjustments is not None and (type(max_adjustments) is not int or max_adjustments < 1):
            raise ValueError("max_adjustments must be a positive integer")
        if adjustment_wait < 0 or type(steady_windows) is not int or steady_windows < 0:
            raise ValueError("Invalid post-adjustment stability requirements")
        if type(end_on_hold) is not bool:
            raise ValueError("end_after_confirmed_hold must be a boolean")
        return cls(baseline_wait, baseline_timeout, main, watch, transaction,
                   None if step is None else float(step), record_drift, max_adjustments,
                   adjustment_wait, steady_windows, end_on_hold)


def accepted_window(observation: WindowObservation, protocol: CampaignProtocol) -> bool:
    filament_limit = float(protocol.metadata.get("chapter3", {}).get("max_filament_fraction", 0.25))
    fraction = observation.filament_frame_fraction
    return (
        observation.is_valid(protocol.min_window_coverage)
        and observation.flow_readback is not None
        and math.isclose(observation.source_end_s - observation.source_start_s,
                         protocol.window_period_s, abs_tol=protocol.max_window_gap_s)
        and (fraction is None or math.isfinite(fraction) and fraction <= filament_limit)
    )


def _gated_window(observation: WindowObservation, protocol: CampaignProtocol) -> WindowObservation:
    if accepted_window(observation, protocol):
        return observation
    return replace(observation, measurement_quality="chapter3_rejected")


def encoded_flow(flow: FlowPair) -> FlowPair:
    return FlowPair(*(encode_ts_pump_flow(value) for value in flow.as_tuple()))


def _validate_q2(flow: FlowPair, protocol: CampaignProtocol) -> None:
    fixed_q2 = protocol.fixed_q2_ul_min
    if not protocol.allow_q2_control and fixed_q2 is not None and not math.isclose(
        flow.q2_ul_min, fixed_q2, abs_tol=1e-6,
    ):
        raise ValueError("Chapter 3 transaction violates fixed Q2")


def _validate_step(flow: FlowPair, before: FlowPair, limit: float | None) -> None:
    if limit is not None and any(abs(a - b) > limit + 1e-9 for a, b in zip(flow.as_tuple(), before.as_tuple())):
        raise ValueError("Chapter 3 transaction exceeds the allowed single step")


def request_encoding(
    requested: FlowPair, before: FlowPair, protocol: CampaignProtocol, *, max_step: float | None,
) -> FlowPair:
    encoded = encoded_flow(requested)
    for flow in (requested, encoded):
        _validate_q2(flow, protocol)
        _validate_step(flow, before, max_step)
    return encoded


def transaction_error(
    tx: PumpTransactionRecord, requested: FlowPair, encoded: FlowPair, before: FlowPair,
    protocol: CampaignProtocol, *, max_step: float | None, max_duration_s: float,
) -> str | None:
    if not tx.ok:
        return tx.error or "unconfirmed_transaction"
    if not tx.requested.matches(requested) or not tx.encoded.matches(encoded) or not tx.readback.matches(encoded):
        return "request_encoding_or_readback_mismatch"
    try:
        _validate_q2(tx.readback, protocol)
        _validate_step(tx.readback, before, max_step)
    except ValueError as exc:
        return str(exc)
    return "transaction_deadline_exceeded" if float(tx.duration_s) > max_duration_s else None


def transaction_evidence(tx: PumpTransactionRecord, dispatched_s: float | None) -> dict[str, Any]:
    def interval(start: float | None, end: float | None) -> float | None:
        return None if start is None or end is None or end < start else end - start

    return {
        **tx.to_dict(),
        "stages_s": {
            "dispatch_to_stop_started": interval(dispatched_s, tx.stop_started_s),
            "stop_and_verify": interval(tx.stop_started_s, tx.stop_verified_s),
            "write_and_verify_parameters": interval(tx.stop_verified_s, tx.params_verified_s),
            "verified_parameters_to_start": interval(tx.params_verified_s, tx.start_called_s),
            "start_and_verify_run": interval(tx.start_called_s, tx.run_verified_s),
        },
    }


def reserve_ok(gateway: BenchGateway, protocol: CampaignProtocol) -> bool:
    oil, water = gateway.remaining_volume_ul()
    return oil >= protocol.min_oil_reserve_ul and water >= protocol.min_water_reserve_ul


def collect_baseline(
    gateway: BenchGateway, protocol: CampaignProtocol, timing: Chapter3Timing,
    reference_um: float | None, reset_verified_s: float | None,
) -> tuple[list[WindowObservation], dict[str, Any]]:
    windows = []
    eligible = []
    initial_s = reset_verified_s
    baseline = {"ready": False, "reason": "baseline_timeout", "baseline_median_um": None}
    for _ in range(math.ceil(timing.baseline_timeout_s / protocol.window_period_s) + 1):
        if not reserve_ok(gateway, protocol):
            return windows, {**baseline, "ready": False, "reason": "low_reserve"}
        window = gateway.observe_window()
        windows.append(window)
        if initial_s is None:
            initial_s = window.source_start_s
        if window.source_end_s > initial_s + timing.baseline_timeout_s + 1e-9:
            break
        if window.source_start_s < initial_s + timing.baseline_wait_s - 1e-9:
            continue
        eligible.append(_gated_window(window, protocol))
        baseline = check_baseline_ready(
            eligible, required_windows=protocol.hold_windows, min_coverage=protocol.min_window_coverage,
            expected_flow=encoded_flow(protocol.baseline_flow), reference_um=reference_um,
            max_drift_um=protocol.max_baseline_drift_um, max_spread_um=protocol.max_steady_spread_um,
            max_trend_um=protocol.max_steady_trend_um, max_gap_s=protocol.max_window_gap_s,
        )
        if baseline["reason"] == "baseline_drift_exceeded" and timing.record_baseline_drift:
            baseline = {**baseline, "ready": True, "reason": "baseline_drift_recorded",
                        "drift_exceeded": True}
        if baseline["ready"] and not all(
            abs(float(w.center_um) - protocol.target_diameter_um) > protocol.tolerance_um
            and (float(w.center_um) - protocol.target_diameter_um)
            * (float(eligible[-1].center_um) - protocol.target_diameter_um) > 0
            for w in eligible[-protocol.hold_windows:]
        ):
            baseline = {**baseline, "ready": False, "reason": "baseline_not_on_one_side_of_target"}
            return windows, baseline
        if baseline["ready"] or baseline["reason"] == "baseline_drift_exceeded":
            break
    return windows, baseline


def run_timeline(
    gateway: BenchGateway, protocol: CampaignProtocol, controller: CampaignController,
    timing: Chapter3Timing, start_s: float, *, startup_adjustment: bool = False,
) -> dict[str, Any]:
    observed = []
    gated = []
    receipts = []
    all_transactions = []
    decisions = []
    confirmed = []
    origin = gateway.remaining_volume_ul()
    main_end = start_s + timing.main_duration_s
    end = start_s + timing.watch_duration_s
    latest_time = start_s
    first_hold = None
    after_change = 0 if startup_adjustment else None
    main_state = None
    failure = None
    waiting_windows = 0

    def snapshot() -> tuple[FlowPair, float, int, int, float]:
        flow = gateway.current_flow()
        oil = max(0.0, origin[0] - gateway.remaining_volume_ul()[0])
        return flow, oil, len(confirmed), sum(tx.kind == "feedback_correction" for tx in confirmed), latest_time - start_s

    for _ in range(math.ceil(timing.watch_duration_s / protocol.window_period_s) + 1):
        if main_state is None and latest_time + protocol.window_period_s > main_end + 1e-9:
            main_state = snapshot()
        phase_end = main_end if main_state is None else end
        if latest_time + protocol.window_period_s > phase_end + 1e-9:
            break
        try:
            if not reserve_ok(gateway, protocol):
                failure = "aborted_low_reserve"
                break
            observation = gateway.observe_window()
        except Exception as exc:
            failure = f"observation_interrupted:{exc}"
            break
        latest_time = observation.source_end_s
        observed.append(observation)
        window = _gated_window(observation, protocol)
        gated.append(window)
        if first_hold is None and main_state is None and after_change is not None and latest_time <= main_end + 1e-9:
            candidates = gated[after_change:]
            hold = evaluate_hold_qualification(
                candidates, target_um=protocol.target_diameter_um, tolerance_um=protocol.tolerance_um,
                required_windows=protocol.hold_windows, min_coverage=protocol.min_window_coverage,
                max_gap_s=protocol.max_window_gap_s,
            )
            if hold["qualified"]:
                last = hold["first_hold_end_index"]
                begin = candidates[last - protocol.hold_windows + 1]
                if begin.source_end_s - start_s <= protocol.max_acquisition_s + 1e-9:
                    first_hold = {**hold, "first_in_band_end_s": begin.source_end_s - start_s,
                                  "confirmed_s": latest_time - start_s}
        last_adjustment = float(confirmed[-1].run_verified_s) if confirmed else start_s if startup_adjustment else None
        post_move_elapsed = latest_time - last_adjustment if last_adjustment is not None else 0.0
        adjustment_count = len(confirmed) + int(startup_adjustment)
        if (timing.end_after_confirmed_hold and first_hold and last_adjustment is not None
                and post_move_elapsed >= timing.min_post_adjustment_s - 1e-9):
            recent = gated[-protocol.hold_windows:]
            if evaluate_hold_qualification(
                recent, target_um=protocol.target_diameter_um, tolerance_um=protocol.tolerance_um,
                required_windows=protocol.hold_windows, min_coverage=protocol.min_window_coverage,
                max_gap_s=protocol.max_window_gap_s,
            )["qualified"]:
                break
        if (timing.end_after_confirmed_hold and timing.max_adjustments is not None
                and adjustment_count >= timing.max_adjustments
                and post_move_elapsed >= timing.min_post_adjustment_s - 1e-9):
            break
        if not window.is_valid(protocol.min_window_coverage):
            continue
        if timing.max_adjustments is not None and adjustment_count >= timing.max_adjustments:
            continue
        if last_adjustment is not None:
            if post_move_elapsed < timing.min_post_adjustment_s - 1e-9:
                waiting_windows += 1
                continue
            count = timing.post_adjustment_stable_windows
            if count and (after_change is None or len(gated) - after_change < count or not check_steady_windows(
                gated[-count:], expected_flow=window.flow_readback, min_coverage=protocol.min_window_coverage,
                max_spread_um=protocol.max_steady_spread_um, max_trend_um=protocol.max_steady_trend_um,
                max_gap_s=protocol.max_window_gap_s,
            )["steady"]):
                waiting_windows += 1
                continue
        # Once acquisition closes, only an already qualified arm may change its main-stage flow.
        if (main_state is None and first_hold is None
                and latest_time + timing.max_transaction_s > start_s + protocol.max_acquisition_s):
            continue
        if latest_time + timing.max_transaction_s > phase_end + 1e-9:
            continue
        action = controller.propose(window, gated, receipts)
        decisions.append({"kind": action.kind, "reason": action.reason, "window_index": window.window_index,
                          "target_flow": action.target_flow.to_dict() if action.target_flow else None})
        if action.kind == "safe_stop":
            failure = f"controller_safe_stop:{action.reason}"
            break
        if action.kind == "hold" or action.target_flow is None:
            continue
        before = window.flow_readback
        assert before is not None
        try:
            encoded = request_encoding(action.target_flow, before, protocol, max_step=timing.max_step_ul_min)
        except ValueError as exc:
            failure = f"invalid_flow_proposal:{exc}"
            break
        if encoded.matches(before):
            continue
        if timing.min_post_adjustment_s:
            if latest_time + timing.max_transaction_s + timing.min_post_adjustment_s > phase_end + 1e-9:
                continue
            remaining = gateway.remaining_volume_ul()
            rates = zip(before.as_tuple(), encoded.as_tuple())
            needed = [(max(prior, proposed) + .5) * timing.max_transaction_s / 60.0
                      + (proposed + .5) * (timing.min_post_adjustment_s + 30.0) / 60.0
                      for prior, proposed in rates]
            if any(available - use < reserve for available, use, reserve in zip(
                remaining, needed, (protocol.min_oil_reserve_ul, protocol.min_water_reserve_ul),
            )):
                failure = "aborted_insufficient_reserve_for_next_observation"
                break
        try:
            tx = gateway.apply_flow(action.target_flow, kind=action.kind)
        except Exception as exc:
            failure = f"pump_transaction_interrupted:{exc}"
            break
        receipts.append(tx)
        all_transactions.append(transaction_evidence(tx, latest_time))
        error = transaction_error(tx, action.target_flow, encoded, before, protocol,
                                  max_step=timing.max_step_ul_min, max_duration_s=timing.max_transaction_s)
        if error is not None:
            failure = f"pump_transaction_failed:{error}"
            break
        latest_time = max(latest_time, float(tx.run_verified_s))
        confirmed.append(tx)
        if not tx.readback.matches(before):
            after_change = len(gated)

    final_flow, oil, restarts, corrections, observed_time = main_state or snapshot()
    watch_windows = [w for w in gated if w.source_start_s >= main_end]
    in_band = sum(w.is_valid(protocol.min_window_coverage) and
                  abs(float(w.center_um) - protocol.target_diameter_um) <= protocol.tolerance_um for w in watch_windows)
    return {
        "entered_closed_loop": True,
        "status": failure or ("achieved_and_held" if first_hold else "timed_out"),
        "safety_abort": failure is not None,
        "active_arrival_proven": first_hold is not None and failure is None,
        "achieved_and_held": first_hold is not None and failure is None,
        "time_to_confirmed_hold_s": first_hold["confirmed_s"] if first_hold else None,
        "hold_summary": first_hold,
        "confirmed_restarts": restarts,
        "feedback_corrections": corrections,
        "final_flow": final_flow.to_dict(),
        "final_q1_q2_ratio": final_flow.ratio,
        "cumulative_oil_ul": oil,
        "main_observed_s": observed_time,
        "watch_windows": len(watch_windows),
        "watch_in_band_windows": in_band,
        "watch_confirmed_restarts": len(confirmed) - restarts,
        "startup_adjustments": int(startup_adjustment),
        "confirmed_adjustments": len(confirmed) + int(startup_adjustment),
        "adjustment_limit_reached": timing.max_adjustments is not None
        and len(confirmed) + int(startup_adjustment) >= timing.max_adjustments,
        "adjustment_wait_windows": waiting_windows,
        "total_oil_ul": max(0.0, origin[0] - gateway.remaining_volume_ul()[0]),
        "transactions": all_transactions,
        "windows": [w.to_dict() for w in observed],
        "decisions": decisions,
    }
