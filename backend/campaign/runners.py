"""Four standardized, safety-gated campaign runners shared across sjr1/sjr2/sjr3."""
from __future__ import annotations

import math
from itertools import combinations
from typing import Any, Mapping, Sequence

from . import chapter3_runtime as chapter3
from .gates import (
    check_baseline_ready,
    check_steady_windows,
    compare_paired_win_ratio,
    evaluate_hold_qualification,
)
from .models import (
    CampaignProtocol,
    FlowPair,
    PumpTransactionRecord,
    WindowObservation,
)
from .protocols import BenchGateway, CampaignController, ChangeDetector


def _check_reserves(gateway: BenchGateway, protocol: CampaignProtocol) -> tuple[bool, tuple[float, float]]:
    oil_ul, water_ul = gateway.remaining_volume_ul()
    ok = oil_ul >= protocol.min_oil_reserve_ul and water_ul >= protocol.min_water_reserve_ul
    return ok, (float(oil_ul), float(water_ul))


def _check_q2_constraint(flow: FlowPair, protocol: CampaignProtocol) -> None:
    if not protocol.allow_q2_control and protocol.fixed_q2_ul_min is not None:
        if not math.isclose(flow.q2_ul_min, protocol.fixed_q2_ul_min, abs_tol=1e-6):
            raise ValueError(
                f"Protocol forbids Q2 changes (fixed={protocol.fixed_q2_ul_min}, requested={flow.q2_ul_min})"
            )


def _collect_windows(gateway: BenchGateway, count: int) -> list[WindowObservation]:
    return [gateway.observe_window() for _ in range(count)]


def _stop_is_verified(stop_record: dict[str, Any] | None) -> bool:
    return bool(stop_record is not None and stop_record.get("verified") is True)


class SealedScanOracle:
    """Blind query interface over a sealed single-pass chip scan (Scheme B).

    Enforces strict separation between exploration stations and reserved
    validation stations, deduplicates unique admitted nodes, and tracks
    repeat queries separately while charging every query to the budget.
    """

    def __init__(
        self,
        stations: Sequence[dict[str, Any]],
        *,
        max_budget: int = 3,
        reserved_validation_flows: Sequence[FlowPair] = (),
    ) -> None:
        if max_budget < 1:
            raise ValueError("max_budget must be >= 1")
        self._reserved_keys = {self._key(f) for f in reserved_validation_flows}
        self._all_by_key = {self._key(row["requested"]): dict(row) for row in stations}
        self._exploration_by_key = {
            k: v for k, v in self._all_by_key.items() if k not in self._reserved_keys
        }
        self._max_budget = max_budget
        self._arm_logs: dict[str, list[dict[str, Any]]] = {}

    @staticmethod
    def _key(flow: dict[str, float] | FlowPair) -> tuple[float, float]:
        if isinstance(flow, FlowPair):
            return (round(flow.q1_ul_min, 3), round(flow.q2_ul_min, 3))
        return (round(float(flow["q1_ul_min"]), 3), round(float(flow["q2_ul_min"]), 3))

    def query(self, arm_name: str, flow: FlowPair) -> dict[str, Any]:
        log = self._arm_logs.setdefault(arm_name, [])
        if len(log) >= self._max_budget:
            raise RuntimeError(f"Arm {arm_name!r} exceeded exploration budget ({self._max_budget})")
        key = self._key(flow)
        if key in self._reserved_keys:
            raise PermissionError(
                f"Flow {flow.as_tuple()} is reserved for independent validation and cannot be queried during calibration"
            )
        seen_keys = {self._key(item["requested"]) for item in log}
        is_repeat = key in seen_keys
        if key not in self._exploration_by_key:
            record = {
                "attempt_index": len(log) + 1,
                "requested": flow.to_dict(),
                "status": "out_of_sealed_grid",
                "admitted": False,
                "median_um": None,
                "is_repeat_query": is_repeat,
            }
            log.append(record)
            return dict(record)
        station = self._exploration_by_key[key]
        record = {
            "attempt_index": len(log) + 1,
            "requested": flow.to_dict(),
            "status": station["status"],
            "admitted": bool(station["admitted"]),
            "median_um": station["median_um"],
            "coverage": station["coverage"],
            "regime_label": station["regime_label"],
            "is_repeat_query": is_repeat,
        }
        log.append(record)
        return dict(record)

    def evaluate_reserved(self, flow: FlowPair) -> dict[str, Any]:
        """Evaluator-only readback for a reserved validation flow (never called by arms)."""
        key = self._key(flow)
        if key not in self._reserved_keys:
            raise ValueError(f"Flow {flow.as_tuple()} is not in reserved_validation_flows")
        station = self._all_by_key.get(key)
        if station is None:
            return {"requested": flow.to_dict(), "status": "reserved_missing", "admitted": False, "median_um": None}
        return dict(station)

    def accounting(self, arm_name: str) -> dict[str, Any]:
        log = list(self._arm_logs.get(arm_name, []))
        unique_admitted_keys = {
            self._key(item["requested"]) for item in log if item["admitted"]
        }
        repeats = sum(1 for item in log if item.get("is_repeat_query"))
        failed = sum(1 for item in log if not item["admitted"])
        return {
            "arm": arm_name,
            "exploration_attempts": len(log),
            "repeat_attempts": repeats,
            "admitted_nodes": len(unique_admitted_keys),
            "failed_or_low_coverage_attempts": failed,
            "history": log,
        }


def run_sealed_scan(
    gateway: BenchGateway,
    protocol: CampaignProtocol,
    grid_flows: Sequence[FlowPair],
    *,
    reverse_check_flow: FlowPair | None = None,
    dwell_windows: int = 6,
) -> dict[str, Any]:
    """Scan a pre-registered 1D or 2D grid once with strict steadiness & stop verification."""
    if not grid_flows:
        raise ValueError("grid_flows must not be empty")
    stations: list[dict[str, Any]] = []
    transactions: list[PumpTransactionRecord] = []
    reverse_check: dict[str, Any] | None = None
    aborted_reason: str | None = None
    stop_record: dict[str, Any] | None = None

    try:
        for flow in grid_flows:
            _check_q2_constraint(flow, protocol)
            reserves_ok, reserves = _check_reserves(gateway, protocol)
            if not reserves_ok:
                aborted_reason = f"insufficient_fluid_reserve:{reserves}"
                break
            tx = gateway.apply_flow(flow, kind="calibration_explore")
            transactions.append(tx)
            if not tx.ok:
                stations.append(
                    {
                        "requested": flow.to_dict(),
                        "status": "pump_transaction_failed",
                        "admitted": False,
                        "median_um": None,
                        "coverage": 0.0,
                        "regime_label": "undetermined",
                        "windows": [],
                    }
                )
                continue
            windows = _collect_windows(gateway, dwell_windows)
            steady = check_steady_windows(
                windows,
                expected_flow=tx.readback,
                min_coverage=protocol.min_window_coverage,
                max_spread_um=protocol.max_steady_spread_um,
                max_trend_um=protocol.max_steady_trend_um,
                max_gap_s=protocol.max_window_gap_s,
            )
            coverage = steady["valid_windows"] / steady["total_windows"] if steady["total_windows"] > 0 else 0.0
            admitted = bool(steady["steady"])
            regime = "complete_droplet" if admitted else windows[-1].regime_label
            stations.append(
                {
                    "requested": flow.to_dict(),
                    "readback": tx.readback.to_dict(),
                    "status": steady["status"],
                    "admitted": admitted,
                    "median_um": steady["median_um"],
                    "spread_um": steady["spread_um"],
                    "trend_um": steady["trend_um"],
                    "coverage": coverage,
                    "regime_label": regime,
                    "regime_counts": steady["regime_counts"],
                    "windows": [w.to_dict() for w in windows],
                }
            )

        if aborted_reason is None and reverse_check_flow is not None:
            _check_q2_constraint(reverse_check_flow, protocol)
            reserves_ok, _reserves = _check_reserves(gateway, protocol)
            if reserves_ok:
                tx = gateway.apply_flow(reverse_check_flow, kind="calibration_explore")
                transactions.append(tx)
                if tx.ok:
                    windows = _collect_windows(gateway, dwell_windows)
                    steady_rev = check_steady_windows(
                        windows,
                        expected_flow=tx.readback,
                        min_coverage=protocol.min_window_coverage,
                        max_spread_um=protocol.max_steady_spread_um,
                        max_trend_um=protocol.max_steady_trend_um,
                        max_gap_s=protocol.max_window_gap_s,
                    )
                    rev_med = steady_rev["median_um"] if steady_rev["steady"] else None
                    orig = next(
                        (
                            s["median_um"]
                            for s in stations
                            if s["admitted"]
                            and math.isclose(s["requested"]["q1_ul_min"], reverse_check_flow.q1_ul_min, abs_tol=1e-3)
                            and math.isclose(s["requested"]["q2_ul_min"], reverse_check_flow.q2_ul_min, abs_tol=1e-3)
                        ),
                        None,
                    )
                    delta = None if (rev_med is None or orig is None) else abs(rev_med - orig)
                    reverse_check = {
                        "flow": reverse_check_flow.to_dict(),
                        "reverse_status": steady_rev["status"],
                        "original_median_um": orig,
                        "reverse_median_um": rev_med,
                        "abs_hysteresis_um": delta,
                        "path_independent": bool(delta is not None and delta <= protocol.max_baseline_drift_um),
                    }
    finally:
        stop_record = gateway.verify_stop()

    stop_verified = _stop_is_verified(stop_record)
    if not stop_verified and aborted_reason is None:
        aborted_reason = "stop_verification_failed"

    admitted_sizes = [float(s["median_um"]) for s in stations if s["admitted"] and s["median_um"] is not None]
    return {
        "mode": "sealed_scan",
        "completed": bool(aborted_reason is None and stop_verified),
        "aborted_reason": aborted_reason,
        "stop_verified": stop_verified,
        "stations": stations,
        "confirmed_range_um": [min(admitted_sizes), max(admitted_sizes)] if admitted_sizes else None,
        "reverse_path_check": reverse_check,
        "transactions": [t.to_dict() for t in transactions],
        "stop": stop_record,
    }


def run_isolated_restart(
    gateway: BenchGateway,
    protocol: CampaignProtocol,
    step_flows: Sequence[FlowPair],
    *,
    baseline_windows: int = 6,
    post_restart_windows: int = 12,
) -> dict[str, Any]:
    """Capture event-aligned same-flow restarts or step changes for sjr2 identification."""
    if not step_flows:
        raise ValueError("step_flows must not be empty")
    episodes: list[dict[str, Any]] = []
    aborted_reason: str | None = None
    stop_record: dict[str, Any] | None = None
    try:
        for idx, flow in enumerate(step_flows, start=1):
            _check_q2_constraint(flow, protocol)
            reserves_ok, reserves = _check_reserves(gateway, protocol)
            if not reserves_ok:
                aborted_reason = f"insufficient_fluid_reserve:{reserves}"
                episodes.append({"episode_index": idx, "status": f"aborted_low_reserve:{reserves}"})
                break
            flow_before = gateway.current_flow()
            pre = _collect_windows(gateway, baseline_windows)
            tx = gateway.apply_flow(flow, kind="isolated_restart")
            if not tx.ok:
                episodes.append(
                    {
                        "episode_index": idx,
                        "status": "transaction_failed",
                        "flow_before": flow_before.to_dict(),
                        "transaction": tx.to_dict(),
                        "pre_windows": [w.to_dict() for w in pre],
                        "post_windows": [],
                    }
                )
                continue
            post = _collect_windows(gateway, post_restart_windows)
            t0 = float(tx.run_verified_s) if tx.run_verified_s is not None else 0.0
            aligned = [
                {
                    "relative_start_s": w.source_start_s - t0,
                    "relative_end_s": w.source_end_s - t0,
                    "center_um": w.center_um,
                    "valid": w.is_valid(protocol.min_window_coverage),
                    "regime_label": w.regime_label,
                }
                for w in post
            ]
            episodes.append(
                {
                    "episode_index": idx,
                    "status": "completed",
                    "flow_before": flow_before.to_dict(),
                    "flow_after": tx.readback.to_dict(),
                    "same_flow_restart": flow_before.matches(tx.readback, tol_ul_min=1e-3),
                    "transaction": tx.to_dict(),
                    "pre_windows": [w.to_dict() for w in pre],
                    "post_windows": [w.to_dict() for w in post],
                    "aligned_recovery": aligned,
                }
            )
    finally:
        stop_record = gateway.verify_stop()

    stop_verified = _stop_is_verified(stop_record)
    if not stop_verified and aborted_reason is None:
        aborted_reason = "stop_verification_failed"

    return {
        "mode": "isolated_restart",
        "completed": bool(aborted_reason is None and stop_verified),
        "aborted_reason": aborted_reason,
        "stop_verified": stop_verified,
        "episode_count": len(episodes),
        "episodes": episodes,
        "stop": stop_record,
    }


def _run_single_closed_loop_arm(
    gateway: BenchGateway,
    protocol: CampaignProtocol,
    controller: CampaignController,
    *,
    reference_baseline_um: float | None,
    chapter3_timing: chapter3.Chapter3Timing | None = None,
    reset_verified_s: float | None = None,
) -> dict[str, Any]:
    max_windows = max(protocol.hold_windows, int(math.ceil(protocol.max_acquisition_s / protocol.window_period_s)))
    if chapter3_timing is not None:
        baseline_windows, baseline = chapter3.collect_baseline(
            gateway, protocol, chapter3_timing, reference_baseline_um, reset_verified_s,
        )
    else:
        baseline_windows = _collect_windows(gateway, protocol.hold_windows)
        baseline = check_baseline_ready(
            baseline_windows,
            required_windows=protocol.hold_windows,
            min_coverage=protocol.min_window_coverage,
            expected_flow=protocol.baseline_flow,
            reference_um=reference_baseline_um,
            max_drift_um=protocol.max_baseline_drift_um,
            max_spread_um=protocol.max_steady_spread_um,
            max_trend_um=protocol.max_steady_trend_um,
            max_gap_s=protocol.max_window_gap_s,
        )
    if not baseline["ready"]:
        return {
            "arm": controller.name,
            "entered_closed_loop": False,
            "status": f"baseline_rejected:{baseline['reason']}",
            "baseline": baseline,
            "achieved_and_held": False,
            "active_arrival_proven": False,
            "confirmed_restarts": 0,
            "feedback_corrections": 0,
            "time_to_confirmed_hold_s": None,
            "final_q1_q2_ratio": gateway.current_flow().ratio,
            "windows": [w.to_dict() for w in baseline_windows],
            "transactions": [],
            "decisions": [],
        }

    baseline_um = float(baseline["baseline_median_um"])
    baseline_metrology = baseline_windows[-1].metrology
    if any(window.metrology != baseline_metrology for window in baseline_windows):
        raise ValueError("Inconsistent metrology across baseline windows")
    start_out_of_band = abs(baseline_um - protocol.target_diameter_um) > protocol.tolerance_um
    controller.reset(
        {
            "protocol": protocol.to_dict(),
            "baseline_um": baseline_um,
            "baseline_metrology": baseline_metrology,
            "baseline_flow": gateway.current_flow().to_dict(),
        }
    )

    if chapter3_timing is not None:
        result = chapter3.run_timeline(gateway, protocol, controller, chapter3_timing,
                                       baseline_windows[-1].source_end_s)
        return {"arm": controller.name, "baseline": baseline, "start_out_of_band": start_out_of_band,
                "baseline_windows": [w.to_dict() for w in baseline_windows], **result}

    windows: list[WindowObservation] = []
    transactions: list[PumpTransactionRecord] = []
    decisions: list[dict[str, Any]] = []
    t_start: float | None = None
    status = "timed_out"
    achieved_and_held = False
    time_to_hold: float | None = None

    for _ in range(max_windows):
        reserves_ok, reserves = _check_reserves(gateway, protocol)
        if not reserves_ok:
            status = f"aborted_low_reserve:{reserves}"
            break
        obs = gateway.observe_window()
        if t_start is None:
            t_start = obs.source_start_s
        windows.append(obs)

        hold = evaluate_hold_qualification(
            windows,
            target_um=protocol.target_diameter_um,
            tolerance_um=protocol.tolerance_um,
            required_windows=protocol.hold_windows,
            min_coverage=protocol.min_window_coverage,
            max_gap_s=protocol.max_window_gap_s,
        )
        confirmed_changes = sum(1 for t in transactions if t.ok and t.kind in {"nominal_step", "feedback_correction"})
        if hold["qualified"] and (not start_out_of_band or confirmed_changes >= 1):
            achieved_and_held = True
            status = "achieved_and_held"
            time_to_hold = obs.source_end_s - t_start
            break

        if not obs.is_valid(protocol.min_window_coverage):
            continue
        action = controller.propose(obs, windows, transactions)
        decisions.append({
            "window_index": obs.window_index,
            "epoch": obs.epoch,
            "kind": action.kind,
            "reason": action.reason,
            "target_flow": action.target_flow.to_dict() if action.target_flow is not None else None,
            "predicted_diameter_um": action.predicted_diameter_um,
        })
        if action.kind == "safe_stop":
            status = f"controller_safe_stop:{action.reason}"
            break
        if action.kind == "hold" or action.target_flow is None:
            continue
        _check_q2_constraint(action.target_flow, protocol)
        tx = gateway.apply_flow(action.target_flow, kind=action.kind)
        transactions.append(tx)
        if not tx.ok:
            status = f"pump_transaction_failed:{tx.error}"
            break

    hold_summary = evaluate_hold_qualification(
        windows,
        target_um=protocol.target_diameter_um,
        tolerance_um=protocol.tolerance_um,
        required_windows=protocol.hold_windows,
        min_coverage=protocol.min_window_coverage,
        max_gap_s=protocol.max_window_gap_s,
    )
    confirmed_restarts = sum(1 for t in transactions if t.ok and t.kind in {"nominal_step", "feedback_correction"})
    feedback_corrections = sum(1 for t in transactions if t.ok and t.kind == "feedback_correction")
    return {
        "arm": controller.name,
        "decisions": decisions,
        "entered_closed_loop": True,
        "status": status,
        "baseline": baseline,
        "start_out_of_band": start_out_of_band,
        "active_arrival_proven": bool(achieved_and_held and start_out_of_band and confirmed_restarts >= 1),
        "achieved_and_held": achieved_and_held,
        "confirmed_restarts": confirmed_restarts,
        "feedback_corrections": feedback_corrections,
        "time_to_confirmed_hold_s": time_to_hold,
        "final_q1_q2_ratio": gateway.current_flow().ratio,
        "final_flow": gateway.current_flow().to_dict(),
        "hold_summary": hold_summary,
        "windows": [w.to_dict() for w in windows],
        "transactions": [t.to_dict() for t in transactions],
    }


def run_paired_closed_loop(
    gateway: BenchGateway,
    protocol: CampaignProtocol,
    arm_a_name: str,
    controller_a: CampaignController,
    arm_b_name: str,
    controller_b: CampaignController,
    *,
    order: tuple[str, str] | None = None,
    time_threshold_s: float = 20.0,
    ratio_threshold: float = 0.10,
) -> dict[str, Any]:
    """Execute AB or BA same-baseline reset-paired closed-loop comparison."""
    arms_map = {arm_a_name: controller_a, arm_b_name: controller_b}
    run_order = order or (arm_a_name, arm_b_name)
    if set(run_order) != set(arms_map) or len(run_order) != 2:
        raise ValueError(f"order must be a permutation of ({arm_a_name!r}, {arm_b_name!r})")

    results: dict[str, dict[str, Any]] = {}
    reset_transactions: list[dict[str, Any]] = []
    stop_record: dict[str, Any] | None = None

    try:
        ref_baseline_um: float | None = None
        for idx, arm_name in enumerate(run_order):
            need_reset = idx == 1 or not gateway.current_flow().matches(protocol.baseline_flow, tol_ul_min=0.05)
            if need_reset:
                reset_tx = gateway.apply_flow(protocol.baseline_flow, kind="baseline_reset")
                reset_transactions.append(reset_tx.to_dict())
                if not reset_tx.ok or not reset_tx.readback.matches(protocol.baseline_flow, tol_ul_min=0.05):
                    results[arm_name] = {
                        "arm": arm_name,
                        "entered_closed_loop": False,
                        "status": "baseline_reset_failed",
                        "baseline": {"ready": False, "reason": "baseline_reset_failed"},
                        "achieved_and_held": False,
                        "confirmed_restarts": 0,
                        "time_to_confirmed_hold_s": None,
                        "final_q1_q2_ratio": gateway.current_flow().ratio,
                    }
                    continue
            arm_res = _run_single_closed_loop_arm(
                gateway,
                protocol,
                arms_map[arm_name],
                reference_baseline_um=ref_baseline_um,
            )
            results[arm_name] = arm_res
            if idx == 0 and arm_res["baseline"].get("ready"):
                ref_baseline_um = float(arm_res["baseline"]["baseline_median_um"])
    finally:
        stop_record = gateway.verify_stop()

    stop_verified = _stop_is_verified(stop_record)
    comparable = all(bool(results[name].get("entered_closed_loop")) for name in (arm_a_name, arm_b_name))
    comparison = compare_paired_win_ratio(
        arm_a_name,
        results[arm_a_name],
        arm_b_name,
        results[arm_b_name],
        time_threshold_s=time_threshold_s,
        ratio_threshold=ratio_threshold,
    )
    return {
        "mode": "paired_closed_loop",
        "completed": bool(stop_verified),
        "stop_verified": stop_verified,
        "comparable": comparable,
        "execution_order": list(run_order),
        "arms": results,
        "reset_transactions": reset_transactions,
        "win_ratio": comparison,
        "stop": stop_record,
    }


def run_multi_arm_closed_loop(
    gateway: BenchGateway,
    protocol: CampaignProtocol,
    arms: Mapping[str, CampaignController],
    *,
    order: Sequence[str] | None = None,
    time_threshold_s: float = 20.0,
    ratio_threshold: float = 0.10,
) -> dict[str, Any]:
    """Rotate named arms on one baseline and apply the Chapter 3 outcome hierarchy."""
    run_order = tuple(arms) if order is None else tuple(order)
    if len(arms) < 2 or len(run_order) != len(arms) or set(run_order) != set(arms):
        raise ValueError("order must be a permutation of at least two arms")
    timing = chapter3.Chapter3Timing.from_protocol(protocol)
    results = {name: {"arm": name, "status": "not_run", "entered_closed_loop": False,
                      "active_arrival_proven": False} for name in run_order}
    reset_transactions = []
    aborted_reason = None
    reference = None
    active_name = run_order[0]
    campaign_oil_start = None
    campaign_oil_end = None
    try:
        campaign_oil_start = gateway.remaining_volume_ul()[0]
        for index, active_name in enumerate(run_order):
            if not chapter3.reserve_ok(gateway, protocol):
                aborted_reason = "aborted_low_reserve_before_reset"
                results[active_name]["status"] = aborted_reason
                break
            before = gateway.current_flow()
            requested = protocol.baseline_flow
            encoded = chapter3.request_encoding(requested, before, protocol, max_step=None)
            reset_end = None
            if index or not before.matches(encoded):
                tx = gateway.apply_flow(requested, kind="baseline_reset")
                reset_transactions.append({"for_arm": active_name, **chapter3.transaction_evidence(tx, None)})
                error = chapter3.transaction_error(tx, requested, encoded, before, protocol, max_step=None,
                                                   max_duration_s=timing.max_transaction_s)
                if error is not None:
                    aborted_reason = f"baseline_reset_failed:{error}"
                    results[active_name]["status"] = aborted_reason
                    break
                reset_end = tx.run_verified_s
            arm_result = _run_single_closed_loop_arm(
                gateway, protocol, arms[active_name], reference_baseline_um=reference,
                chapter3_timing=timing, reset_verified_s=reset_end,
            )
            results[active_name] = {**arm_result, "arm": active_name}
            if not arm_result["entered_closed_loop"] or arm_result.get("safety_abort"):
                aborted_reason = arm_result["status"]
                break
            if index == 0:
                reference = arm_result["baseline"]["baseline_median_um"]
        campaign_oil_end = gateway.remaining_volume_ul()[0]
    except Exception as exc:
        aborted_reason = f"campaign_error:{type(exc).__name__}:{exc}"
        results[active_name]["status"] = aborted_reason
    finally:
        try:
            stop_record = gateway.verify_stop()
        except Exception as exc:
            stop_record = {"verified": False, "reason": str(exc)}

    stop_verified = _stop_is_verified(stop_record)
    comparable = stop_verified and aborted_reason is None and all(
        result["entered_closed_loop"] for result in results.values()
    )
    all_arms_comparable = comparable
    comparisons = []
    for name_a, name_b in combinations(run_order, 2):
        a, b = results[name_a], results[name_b]
        result = compare_paired_win_ratio(
            name_a, a, name_b, b, time_threshold_s=time_threshold_s,
            ratio_threshold=ratio_threshold, chapter3=True,
        )
        baseline_a = a.get("baseline", {}).get("baseline_median_um")
        baseline_b = b.get("baseline", {}).get("baseline_median_um")
        pair_drift = None if baseline_a is None or baseline_b is None else abs(baseline_a - baseline_b)
        if not comparable:
            result = {"winner": "incomparable", "decided_at_tier": 0,
                      "criterion": aborted_reason or "stop_unverified"}
        elif timing.record_baseline_drift and pair_drift is not None and pair_drift > protocol.max_baseline_drift_um:
            all_arms_comparable = False
            result = {"winner": "incomparable", "decided_at_tier": 0, "criterion": "baseline_drift_recorded",
                      "exploratory_result": result}
        time_a, time_b = a.get("time_to_confirmed_hold_s"), b.get("time_to_confirmed_hold_s")
        comparisons.append({"arm_a": name_a, "arm_b": name_b, **result,
                            "baseline_difference_um": pair_drift,
                            "hold_time_difference_s": None if time_a is None or time_b is None else time_b - time_a,
                            "hold_time_threshold_s": time_threshold_s})
    return {
        "mode": "multi_arm_closed_loop",
        "completed": stop_verified and aborted_reason is None,
        "stop_verified": stop_verified,
        "comparable": all_arms_comparable,
        "execution_order": list(run_order),
        "arms": results,
        "reset_transactions": reset_transactions,
        "pairwise_win_ratio": comparisons,
        "cumulative_oil_ul": None if campaign_oil_start is None or campaign_oil_end is None
        else max(0.0, campaign_oil_start - campaign_oil_end),
        "aborted_reason": aborted_reason,
        "stop": stop_record,
    }


def run_long_horizon_watch(
    gateway: BenchGateway,
    protocol: CampaignProtocol,
    controller: CampaignController,
    *,
    max_windows: int,
    change_detector: ChangeDetector | None = None,
) -> dict[str, Any]:
    """Long-duration unattended watch with try/finally stop protection on all failures."""
    if max_windows < 1:
        raise ValueError("max_windows must be >= 1")
    windows: list[WindowObservation] = []
    transactions: list[PumpTransactionRecord] = []
    change_events: list[dict[str, Any]] = []
    abstained_windows = 0
    aborted_reason: str | None = None
    stop_record: dict[str, Any] | None = None

    try:
        controller.reset({"protocol": protocol.to_dict(), "baseline_flow": gateway.current_flow().to_dict()})
        for idx in range(max_windows):
            reserves_ok, reserves = _check_reserves(gateway, protocol)
            if not reserves_ok:
                aborted_reason = f"insufficient_fluid_reserve:{reserves}"
                break
            obs = gateway.observe_window()
            windows.append(obs)

            if not obs.is_valid(protocol.min_window_coverage):
                abstained_windows += 1
                continue

            if change_detector is not None:
                cp = change_detector.update(obs)
                if cp.get("change_detected"):
                    change_events.append({"window_step": idx, "source_end_s": obs.source_end_s, **cp})

            action = controller.propose(obs, windows, transactions)
            if action.kind == "safe_stop":
                aborted_reason = f"controller_safe_stop:{action.reason}"
                break
            if action.kind == "hold" or action.target_flow is None:
                continue
            _check_q2_constraint(action.target_flow, protocol)
            tx = gateway.apply_flow(action.target_flow, kind=action.kind)
            transactions.append(tx)
            if not tx.ok:
                aborted_reason = f"pump_transaction_failed:{tx.error}"
                break
    finally:
        stop_record = gateway.verify_stop()

    stop_verified = _stop_is_verified(stop_record)
    if not stop_verified and aborted_reason is None:
        aborted_reason = "stop_verification_failed"

    valid_windows = [w for w in windows if w.is_valid(protocol.min_window_coverage) and w.center_um is not None]
    in_band = [w for w in valid_windows if abs(float(w.center_um) - protocol.target_diameter_um) <= protocol.tolerance_um]
    return {
        "mode": "long_horizon_watch",
        "completed": bool(aborted_reason is None and stop_verified),
        "aborted_reason": aborted_reason,
        "stop_verified": stop_verified,
        "total_windows": len(windows),
        "valid_windows": len(valid_windows),
        "abstained_windows": abstained_windows,
        "in_band_fraction_all_windows": (len(in_band) / len(windows)) if windows else 0.0,
        "confirmed_restarts": sum(1 for t in transactions if t.ok),
        "change_events": change_events,
        "transactions": [t.to_dict() for t in transactions],
        "stop": stop_record,
    }
