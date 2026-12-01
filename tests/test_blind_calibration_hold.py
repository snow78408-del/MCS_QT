from __future__ import annotations

from dataclasses import asdict

from backend.pid_control.model_library.local_transition_goal import TransitionReference
from backend.pid_control.model_library.steady_specialization import SteadyNode
from tools.benchmark_blind_calibration_hold import COMMON_GRID, calibrate
from tools.benchmark_target_range import START_FLOW


def test_calibration_does_not_read_sealed_flows_and_extra_budget_keeps_a_valid_prefix():
    sealed = COMMON_GRID[0], COMMON_GRID[2]
    available = COMMON_GRID[3]
    rows = {}
    for flow, ratio in ((START_FLOW, 2.4), (available, 2.3)):
        node = SteadyNode("new", "L/W", flow, ratio, .005, ("a"*64,), "synthetic")
        rows[flow] = dict(state="usable", node=asdict(node))
    windows = {START_FLOW: [78.] * 6, available: [77.] * 6}
    result = list(calibrate(rows, windows, TransitionReference([]), [], sealed, "local"))
    assert len(result[0][1]) == 1 and not result[0][-1]
    assert result[1][2] == (START_FLOW, available)
    assert all(action["flow"] not in sealed for _, trace, *_ in result for action in trace)


def test_measured_but_unresolved_attempt_consumes_budget_without_training():
    sealed = COMMON_GRID[0], COMMON_GRID[3]
    probe = COMMON_GRID[2]
    anchor = SteadyNode("new", "L/W", START_FLOW, 2.4, .005, ("a"*64,), "synthetic")
    rows = {START_FLOW: dict(state="usable", node=asdict(anchor)), probe: dict(state="measurement_unresolved")}
    result = list(calibrate(rows, {START_FLOW: [78.] * 6}, TransitionReference([]), [], sealed, "local"))
    _, attempts, nodes, belief, _, _ = result[1]
    assert attempts[-1] == dict(flow=probe, status="measurement_unresolved")
    assert nodes == (START_FLOW,)
    assert belief is result[0][3]
