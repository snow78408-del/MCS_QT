"""A single campaign execution path for replay, simulation and injected gateways."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from time import perf_counter_ns

from .chapter3_runtime import request_encoding, transaction_error, transaction_evidence
from .gates import check_steady_windows
from .models import CampaignProtocol, PumpTransactionRecord, WindowObservation
from .protocols import BenchGateway
from .tier1_control import PriorGuidedRestartMPCController
from .tier1_supervision import FaultTolerantSupervisoryGate

OIL_RESERVE_UL = 150.0


@dataclass(frozen=True, slots=True)
class ReferenceSchedule:
    """One or more (elapsed seconds, reference in micrometres) pairs."""

    steps: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if (not self.steps or self.steps[0][0] != 0.0
                or any(not (math.isfinite(t) and math.isfinite(d) and d > 0) for t, d in self.steps)
                or any(right[0] <= left[0] for left, right in zip(self.steps, self.steps[1:]))):
            raise ValueError("Reference schedule starts at zero and uses ordered finite changes")

    def index_at(self, elapsed_s: float) -> int:
        return max(i for i, (start, _) in enumerate(self.steps) if elapsed_s >= start)


def run_tier1_campaign(gateway: BenchGateway, controller: PriorGuidedRestartMPCController,
                       schedule: ReferenceSchedule, *, chip_id: str, windows: int,
                       mode: str = "simulation", baseline_attempts: int = 3,
                       steady_baseline_windows: int = 1, steady_baseline_min_duration_s: float = 0.0,
                       steady_baseline_max_duration_s: float | None = None,
                       max_elapsed_s: float | None = None,
                       settle_after_start: bool = False,
                       shared_baseline_um: float | None = None,
                       allow_in_chip_bias_observed: bool = False) -> dict:
    """Check all observations before updates and verify every confirmed actuation.

    Multi-window baselines use a continuous, steady suffix at the initial flow.
    A configured duration cap supersedes the attempt budget in multi-window mode.
    Without a duration cap, the attempt budget allows at least one full candidate.
    """
    if mode not in {"simulation", "recorded", "live"} or windows < 1 or baseline_attempts < 1:
        raise ValueError("Valid mode and positive finite window budgets required")
    if max_elapsed_s is not None and (not math.isfinite(max_elapsed_s) or max_elapsed_s <= 0):
        raise ValueError("Maximum elapsed time must be finite and positive")
    if shared_baseline_um is not None and (not math.isfinite(shared_baseline_um) or shared_baseline_um <= 0):
        raise ValueError("Shared baseline must be finite and positive")
    if (type(steady_baseline_windows) is not int or steady_baseline_windows < 1
            or not math.isfinite(steady_baseline_min_duration_s) or steady_baseline_min_duration_s < 0
            or (steady_baseline_max_duration_s is not None
                and (not math.isfinite(steady_baseline_max_duration_s) or steady_baseline_max_duration_s <= 0
                     or steady_baseline_max_duration_s < steady_baseline_min_duration_s))):
        raise ValueError("Invalid steady baseline limits")
    if mode == "live" and not controller.metrology.live_hardware_authorized(
        allow_in_chip_bias_observed=allow_in_chip_bias_observed
    ):
        raise ValueError("Live gateway requires independently validated metrology")
    if mode == "live":
        preflight = getattr(gateway, "require_tier1_live_preflight", None)
        if preflight is None:
            raise ValueError("Live Tier 1 requires a gateway with documented preflight support")
        if allow_in_chip_bias_observed:
            preflight(controller.metrology, allow_in_chip_bias_observed=True)
        else:
            preflight(controller.metrology)
    s = controller.settings
    baseline = []
    history: list[WindowObservation] = []
    transactions: list[PumpTransactionRecord] = []
    dispatches: list[float] = []
    trace: list[dict] = []
    validated_transactions = 0
    targets: list[dict] = []
    status = "completed"
    completion_reason = "window_budget_completed"
    elapsed_at_limit_s = None
    anchor_gate = FaultTolerantSupervisoryGate(min_coverage=s.min_coverage, filament_windows=s.filament_windows)

    def can_sample() -> bool:
        oil, water = gateway.remaining_volume_ul()
        flow = gateway.current_flow()
        return (oil >= OIL_RESERVE_UL + flow.q1_ul_min * s.period_s / 60.0
                and water >= flow.q2_ul_min * s.period_s / 60.0)

    def qualify_clock(window: WindowObservation, previous_end: float) -> None:
        duration = window.source_end_s - window.source_start_s
        if window.source_start_s < previous_end - 1e-6:
            raise ValueError("Tier 1 requires causal, nonoverlapping observation windows")
        if mode == "live":
            if not (s.period_s - 0.25 <= duration <= s.period_s + 1.5):
                raise ValueError("Tier 1 requires causal, nonoverlapping observation windows")
        elif not math.isclose(duration, s.period_s, abs_tol=.25):
            raise ValueError("Tier 1 requires causal, nonoverlapping observation windows")
        if mode == "live":
            meta = window.metrology or {}
            if controller.metrology.physical_diameter_validated:
                if meta.get("physical_diameter_validated") is not True:
                    raise ValueError("Live window metrology provenance is missing")
            elif not (
                allow_in_chip_bias_observed
                and meta.get("acceptance_status") == "accepted_in_chip_bias_observed"
                and meta.get("physical_diameter_validated") is False
            ):
                raise ValueError("Live window metrology provenance is missing")

    run_error = None
    try:
        initial = gateway.current_flow()
        protocol = CampaignProtocol("control-tier1-v1", "sjr1", "multi_arm_closed_loop", chip_id,
                                    "fluorinated_oil_water", initial, schedule.steps[0][1], s.tolerance_um,
                                    window_period_s=s.period_s, min_window_coverage=s.min_coverage,
                                    fixed_q2_ul_min=initial.q2_ul_min, min_water_reserve_ul=0.0)
        start_oil, _ = gateway.remaining_volume_ul()
        anchor = None
        previous_end = -math.inf
        multi_window = steady_baseline_windows > 1 and shared_baseline_um is None
        baseline_max_s = steady_baseline_max_duration_s if multi_window or shared_baseline_um is not None else None
        attempt_limit = baseline_attempts
        if multi_window:
            attempt_limit = max(attempt_limit, steady_baseline_windows, math.ceil(steady_baseline_min_duration_s / s.period_s))
        baseline_start = None
        consecutive: list[WindowObservation] = []
        while baseline_max_s is not None or len(baseline) < attempt_limit:
            if not can_sample():
                status = "oil_or_water_reserve_stop"
                break
            window = gateway.observe_window()
            qualify_clock(window, previous_end)
            previous_end = window.source_end_s
            if baseline_start is None:
                baseline_start = window.source_start_s
            # The first verified infusion can have the same transient as a restart.
            settling = settle_after_start and window.source_start_s - baseline_start < s.response_wait_s - 1e-9
            decision = anchor_gate.evaluate(window, restarting=settling, exploring=False, safe_anchor=None)
            baseline.append(dict(window=window.to_dict(), gate=decision.state))
            if decision.state == "safe_stop_required":
                status = decision.state
                break
            elapsed_baseline_s = window.source_end_s - baseline_start
            if baseline_max_s is not None and elapsed_baseline_s > baseline_max_s + 1e-8:
                break
            qualified = (decision.allow_measurement and window.flow_readback is not None
                         and window.flow_readback.matches(initial, tol_ul_min=1e-4))
            if qualified and not multi_window:
                anchor = window
                break
            if qualified:
                consecutive.append(window)
                while (len(consecutive) > steady_baseline_windows
                       and window.source_end_s - consecutive[1].source_start_s >= steady_baseline_min_duration_s - 1e-8):
                    consecutive.pop(0)
                held_s = window.source_end_s - consecutive[0].source_start_s
                if len(consecutive) >= steady_baseline_windows and held_s >= steady_baseline_min_duration_s - 1e-8:
                    audit = check_steady_windows(consecutive, expected_flow=initial, min_coverage=s.min_coverage,
                                                 flow_tol_ul_min=1e-4)
                    baseline[-1]["steady_anchor_audit"] = dict(audit, duration_s=held_s)
                    if audit["steady"]:
                        anchor = replace(window, median_um=audit["median_um"])
                        break
            else:
                consecutive.clear()
            if baseline_max_s is not None and elapsed_baseline_s >= baseline_max_s - 1e-8:
                break
        if anchor is None:
            if status == "completed":
                status = "baseline_rejected"
        else:
            controller.reset(dict(protocol=protocol.to_dict(),
                                  baseline_um=anchor.center_um if shared_baseline_um is None else shared_baseline_um,
                                  baseline_flow=initial.to_dict()))
            origin = anchor.source_end_s
            active_step = -1
            reference_status = "uninitialized"
            for _ in range(windows):
                if not can_sample():
                    status = "oil_or_water_reserve_stop"
                    break
                window = gateway.observe_window()
                qualify_clock(window, previous_end)
                previous_end = window.source_end_s
                elapsed = window.source_start_s - origin
                if max_elapsed_s is not None and elapsed >= max_elapsed_s - 1e-8:
                    completion_reason = "max_elapsed_s_reached"
                    elapsed_at_limit_s = elapsed
                    break
                step = schedule.index_at(max(0.0, elapsed))
                target = schedule.steps[step][1]
                if step != active_step:
                    active_step = step
                    reference_status = controller.set_target(target)
                    targets.append(dict(step=step, elapsed_s=elapsed, target_um=target, status=reference_status))
                history.append(window)
                clock = perf_counter_ns()
                action = controller.propose(window, history, transactions)
                solve_ms = (perf_counter_ns() - clock) / 1e6
                current = gateway.current_flow()
                row = dict(window=window.to_dict(), elapsed_s=elapsed, ref_step=step, target_um=target,
                           target_status=reference_status, true_diameter_um=getattr(gateway, "last_truth_um", None),
                           plant_event=getattr(gateway, "last_event", None),
                           plant_evidence=getattr(gateway, "last_plant_evidence", None),
                           oil_used_ul=start_oil - gateway.remaining_volume_ul()[0], action=action.kind,
                           action_reason=action.reason, command=action.target_flow.to_dict() if action.target_flow else None,
                           solve_ms=solve_ms, decision=controller.last_audit, transaction_id=None,
                           latency_ms={**(window.latency_ms or {}), "controller_solve_ms": solve_ms})
                trace.append(row)
                if action.kind == "safe_stop":
                    status = action.reason
                    break
                if action.target_flow is None or action.kind == "hold":
                    continue
                encoded = request_encoding(action.target_flow, current, protocol, max_step=s.max_step_ul_min)
                oil, water = gateway.remaining_volume_ul()
                if (oil < OIL_RESERVE_UL + max(encoded.q1_ul_min, current.q1_ul_min) * s.transaction_deadline_s / 60.0
                        or water < current.q2_ul_min * s.transaction_deadline_s / 60.0):
                    status = "oil_or_water_reserve_stop"
                    break
                tx = gateway.apply_flow(action.target_flow, kind=action.kind)
                transactions.append(tx)
                dispatches.append(window.source_end_s)
                row["transaction_id"] = tx.transaction_id
                row["latency_ms"]["transaction_ms"] = {
                    stage: None if duration is None else 1000 * duration
                    for stage, duration in transaction_evidence(tx, window.source_end_s)["stages_s"].items()
                }
                failure = transaction_error(tx, action.target_flow, encoded, current, protocol,
                                            max_step=s.max_step_ul_min, max_duration_s=s.transaction_deadline_s)
                if (failure or not tx.readback.matches(encoded, tol_ul_min=1e-4)
                        or not gateway.current_flow().matches(tx.readback, tol_ul_min=1e-4)):
                    status = f"pump_transaction_failed:{failure or 'noncanonical_readback'}"
                    break
                validated_transactions += 1
    except BaseException as exc:
        run_error = exc
        raise
    finally:
        try:
            stop = gateway.verify_stop()
        except Exception as stop_error:
            if run_error is not None:
                raise run_error from stop_error
            raise
    oil_remaining, _ = gateway.remaining_volume_ul()
    if stop.get("verified") is not True:
        status = "safe_stop_unverified"
    if oil_remaining < OIL_RESERVE_UL - 1e-8:
        status = "oil_reserve_breached"
    return dict(chip=chip_id, arm=controller.name, status=status, simulation_only=mode != "live",
                physical_diameter_validated=mode == "live" and controller.metrology.physical_diameter_validated,
                mode=mode, metrology=controller.metrology.evidence(wall_status="per_window"),
                planned_windows=windows, completed_windows=len(trace), baseline=baseline, reference=targets,
                shared_baseline_um=shared_baseline_um,
                min_window_coverage=s.min_coverage,
                max_elapsed_s=max_elapsed_s, elapsed_at_limit_s=elapsed_at_limit_s,
                stop_reason=completion_reason if status == "completed" else status,
                schedule=schedule.steps, transitions=[transaction_evidence(t, d) for t, d in zip(transactions, dispatches, strict=True)],
                confirmed_restarts=validated_transactions, trace=trace, stop=stop,
                oil_used_ul=start_oil - oil_remaining, oil_remaining_ul=oil_remaining)
