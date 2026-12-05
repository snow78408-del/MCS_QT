from __future__ import annotations

from dataclasses import replace
import json
import math

import pytest

from backend.campaign import FlowPair, WindowObservation, compare_paired_win_ratio, run_multi_arm_closed_loop
from backend.campaign.chapter3_controllers import (
    AdaptiveSparseMPCController,
    CalibratedPIController,
    FixedModelMPCController,
    StandardOnlineMPCController,
)
from backend.campaign.chapter3_runtime import Chapter3Timing, run_timeline
from backend.campaign.decoupled_controller import diameter_um_to_log_ratio
from backend.pid_control.model_library.steady_specialization import SteadyNode
from tools.benchmark_chapter3_local_mpc import benchmark
from tools.validate_sjr1_lab_session import validate_session_directory
from test_campaign_kernel import MockBenchGateway, ScriptedController, _protocol


def test_multi_arm_rotates_and_excludes_reset_from_restart_count() -> None:
    base = FlowPair(50.0, 20.0)
    goal = FlowPair(40.0, 20.0)
    gateway = MockBenchGateway(initial_flow=base, flow_to_diameter={base.as_tuple(): 76.0, goal.as_tuple(): 72.0})
    names = ("pi", "fixed_mpc", "adaptive_mpc")
    arms = {name: ScriptedController(name, [goal]) for name in names}
    result = run_multi_arm_closed_loop(gateway, _protocol("multi_arm_closed_loop"), arms, order=names[::-1])
    assert result["completed"] and result["comparable"] and result["stop_verified"]
    assert result["execution_order"] == list(names[::-1])
    assert [row["for_arm"] for row in result["reset_transactions"]] == list(names[-2::-1])
    assert len(result["pairwise_win_ratio"]) == 3
    assert all(row["winner"] == "tie" for row in result["pairwise_win_ratio"])
    assert gateway.stop_calls == 1
    for arm in result["arms"].values():
        assert arm["active_arrival_proven"]
        assert arm["confirmed_restarts"] == 1
        assert len(arm["windows"]) > arm["hold_summary"]["assessed_windows"]
        assert arm["cumulative_oil_ul"] > 0
        assert len(arm["transactions"][0]["stages_s"]) == 5


def test_multi_arm_drift_aborts_and_retains_unexecuted_arms() -> None:
    base, goal = FlowPair(50.0, 20.0), FlowPair(40.0, 20.0)
    gateway = MockBenchGateway(initial_flow=base, flow_to_diameter={base.as_tuple(): 76.0, goal.as_tuple(): 72.0},
                               drift_after_reset_um=1.0)
    arms = {name: ScriptedController(name, [goal]) for name in ("a", "b", "c")}
    result = run_multi_arm_closed_loop(gateway, _protocol("multi_arm_closed_loop"), arms)
    assert result["stop_verified"] and not result["comparable"]
    assert result["arms"]["b"]["status"] == "baseline_rejected:baseline_drift_exceeded"
    assert result["arms"]["c"]["status"] == "not_run"
    assert all(row["winner"] == "incomparable" for row in result["pairwise_win_ratio"])


def test_record_only_drift_completes_arms_and_flags_affected_pairs() -> None:
    base, goal = FlowPair(50.0, 20.0), FlowPair(40.0, 20.0)
    gateway = MockBenchGateway(initial_flow=base, flow_to_diameter={base.as_tuple(): 76.0, goal.as_tuple(): 72.0},
                               drift_after_reset_um=1.0)
    protocol = replace(_protocol("multi_arm_closed_loop"), metadata={"chapter3": {"record_baseline_drift": True}})
    arms = {name: ScriptedController(name, [goal]) for name in ("a", "b", "c")}
    result = run_multi_arm_closed_loop(gateway, protocol, arms)
    assert result["completed"] and result["stop_verified"] and not result["comparable"]
    assert all(arm["entered_closed_loop"] for arm in result["arms"].values())
    assert result["arms"]["b"]["baseline"]["reason"] == "baseline_drift_recorded"
    first, _, unaffected = result["pairwise_win_ratio"]
    assert first["winner"] == "incomparable" and first["baseline_difference_um"] == 1.0
    assert first["exploratory_result"]["winner"] == "a"
    assert unaffected["winner"] == "tie" and unaffected["baseline_difference_um"] == 0.0


def test_multi_arm_verifies_stop_after_controller_exception() -> None:
    base = FlowPair(50.0, 20.0)
    gateway = MockBenchGateway(initial_flow=base, flow_to_diameter={base.as_tuple(): 76.0})
    arms = {"a": ScriptedController("a", [], fail_on_reset=True), "b": ScriptedController("b", [])}
    result = run_multi_arm_closed_loop(gateway, _protocol("multi_arm_closed_loop"), arms)
    assert result["stop_verified"] and not result["completed"]
    assert "controller init boom" in result["aborted_reason"]


def test_chapter3_uses_active_coverage_and_corrections_before_auxiliary_time() -> None:
    first = dict(active_arrival_proven=True, confirmed_restarts=3, feedback_corrections=1,
                 time_to_confirmed_hold_s=190, final_q1_q2_ratio=2.5)
    second = dict(first, feedback_corrections=2, time_to_confirmed_hold_s=100, final_q1_q2_ratio=1.5)
    result = compare_paired_win_ratio("a", first, "b", second, chapter3=True)
    assert (result["winner"], result["criterion"]) == ("a", "feedback_corrections")
    result = compare_paired_win_ratio("a", first, "b", dict(second, feedback_corrections=1), chapter3=True)
    assert (result["winner"], result["criterion"]) == ("b", "final_q1_q2_ratio")


@pytest.mark.parametrize("arm_name", ["pi", "fixed_mpc", "adaptive_mpc", "online_mpc_no_gate"])
def test_arms_share_invalid_window_silence_and_encoded_single_step(arm_name: str) -> None:
    grid = [FlowPair(q, 20.0) for q in (40.0, 50.0, 62.5, 80.0)]
    protocol = _protocol("multi_arm_closed_loop")
    nodes = tuple(SteadyNode(
        chip=protocol.chip_id, domain="test", flow=flow.as_tuple(),
        mean_ratio=math.exp(diameter_um_to_log_ratio(diameter)), standard_error=0.01,
        source_sha256=("a" * 64,), quality_scope="synthetic",
    ) for flow, diameter in zip(grid, (76.0, 74.0, 72.0, 68.0)))
    if arm_name == "pi":
        controller = CalibratedPIController(grid_flows=grid, local_gain_um_per_ul_min=-0.2,
                                            delay_s=10., tau_s=20., max_step_ul_min=15.)
    else:
        cls = {"fixed_mpc": FixedModelMPCController, "adaptive_mpc": AdaptiveSparseMPCController,
               "online_mpc_no_gate": StandardOnlineMPCController}[arm_name]
        controller = cls(grid_flows=grid, calibration_nodes=nodes, delay_s=10.0, max_step_ul_min=15.)
    controller.reset({"protocol": protocol.to_dict(), "baseline_um": 74., "baseline_flow": grid[1].to_dict()})
    window = WindowObservation(1, 1, 10.0, 20.0, 5, 5, 74.0, 74.0,
                               flow_readback=grid[1], cv_percent=0.4)
    for invalid in (replace(window, valid_frames=4), replace(window, regime_label="occluded"),
                    replace(window, filament_frame_fraction=0.8), replace(window, flow_readback=None)):
        assert controller.propose(invalid, [invalid], []).kind == "hold"
    decision = controller.propose(window, [window], [])
    assert decision.kind == "nominal_step"
    assert decision.target_flow in grid
    assert 0.2 <= decision.target_flow.q1_ul_min - decision.target_flow.q2_ul_min
    assert abs(decision.target_flow.q1_ul_min - grid[1].q1_ul_min) <= 15.0


def test_archive_benchmark_repeats_and_refuses_overwrite(tmp_path) -> None:
    chips = []
    for i, values in enumerate(((79.0, 76.2, 73.4, 69.0), (81.0, 76.1, 72.2, 70.0))):
        chip = f"chip-{i}"
        attempts = [dict(state="usable", node=dict(
            chip=chip, domain="source axial L/W", flow=[q, 20.0],
            mean_ratio=math.exp(diameter_um_to_log_ratio(d)), standard_error=.01,
            source_sha256=["a" * 64], quality_scope="synthetic",
        )) for q, d in zip((40.0, 50.0, 62.5, 80.0), values)]
        chips.append(dict(chip=chip, donor_eligible=True, attempts=attempts))
    source = tmp_path / "cohort.json"
    source.write_text(json.dumps({"chips": chips}), encoding="utf-8")
    first, second = tmp_path / "first", tmp_path / "second"
    assert benchmark(source, first, 42) == benchmark(source, second, 42)
    for filename in ("protocol.json", "summary.json", "per_scenario.csv", "trajectories.ndjson", "report.md"):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        benchmark(source, first, 42)


def test_auditor_checks_arm_and_reset_transactions(tmp_path) -> None:
    good = {"q1_ul_min": 50.0, "q2_ul_min": 20.0}
    invalid = {"q1_ul_min": 20.1, "q2_ul_min": 20.0}
    transaction = dict(transaction_id="tx-1", requested=good, encoded=good, readback=invalid, ok=True,
                       stop_started_s=1., stop_verified_s=2., params_verified_s=3., start_called_s=4., run_verified_s=5.)
    result = dict(mode="multi_arm_closed_loop", stop_verified=True,
                  reset_transactions=[dict(transaction, transaction_id="reset", readback=good)],
                  arms={"a": {"transactions": [transaction]}})
    (tmp_path / "result.json").write_text(json.dumps(result), encoding="utf-8")
    audit = validate_session_directory(tmp_path)
    check = next(row for row in audit["checks"] if row["name"] == "pump_flow_gap_and_transaction_audit")
    assert not check["passed"]
    assert "transactions_audited=2" in check["detail"]
    assert any("arm:a:tx-1:readback" in v for v in check["violations"])


def test_arm_waits_for_two_minutes_of_post_move_stability_and_keeps_observing_at_cap() -> None:
    base, next_flow, final = (FlowPair(q, 20.0) for q in (50.0, 40.0, 62.5))
    gateway = MockBenchGateway(initial_flow=base, flow_to_diameter={
        base.as_tuple(): 76.0, next_flow.as_tuple(): 74.5, final.as_tuple(): 72.0,
    })
    protocol = replace(_protocol("multi_arm_closed_loop"), hold_windows=12, max_acquisition_s=300.0,
                       metadata={"chapter3": {"max_adjustments": 2, "min_post_adjustment_s": 120.0,
                                              "post_adjustment_stable_windows": 12}})
    arm = ScriptedController("a", [next_flow, final, base])
    arm.reset({})
    result = run_timeline(gateway, protocol, arm, Chapter3Timing.from_protocol(protocol), 100.0)
    assert result["adjustment_limit_reached"] and result["confirmed_restarts"] == 2
    first, second = result["transactions"]
    assert second["stop_started_s"] - first["run_verified_s"] >= 120.0
    assert result["hold_summary"]["assessed_windows"] == 12
    assert result["main_observed_s"] > result["time_to_confirmed_hold_s"]


def test_three_minute_arm_respects_six_adjustments_and_last_observation_block() -> None:
    first, second = FlowPair(50.0, 20.0), FlowPair(40.0, 20.0)
    gateway = MockBenchGateway(initial_flow=first, flow_to_diameter={
        first.as_tuple(): 76.0, second.as_tuple(): 75.0,
    }, oil_ul=5000.0, water_ul=5000.0)
    protocol = replace(_protocol("multi_arm_closed_loop"), hold_windows=12, max_acquisition_s=1160.0,
                       metadata={"chapter3": {"max_adjustments": 6, "min_post_adjustment_s": 180.0,
                                              "end_after_confirmed_hold": True}})
    arm = ScriptedController("a", [second, first] * 4)
    arm.reset({})
    result = run_timeline(gateway, protocol, arm, Chapter3Timing.from_protocol(protocol), 100.0)
    receipts = result["transactions"]
    assert result["adjustment_limit_reached"] and len(receipts) == 6
    assert all(cur["stop_started_s"] - prev["run_verified_s"] >= 180.0 - 1e-9
               for prev, cur in zip(receipts, receipts[1:]))
    assert result["windows"][-1]["source_end_s"] - receipts[-1]["run_verified_s"] >= 180.0 - 1e-9
    assert not result["active_arrival_proven"]
