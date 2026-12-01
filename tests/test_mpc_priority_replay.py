from __future__ import annotations

from dataclasses import asdict

import numpy as np

from backend.pid_control.model_library.local_transition_goal import TransitionReference
from backend.pid_control.model_library.steady_specialization import SteadyNode
from tools.benchmark_mpc_priorities import COMMON_GRID, choose_move, stable_evidence_band, tracking, within_hold
from tools.benchmark_target_range import START_FLOW


class Scores:
    def __init__(self, values):
        self.values = np.asarray(values)

    def band_probabilities(self, _):
        return self.values


def test_oil_water_ratio_only_breaks_comparable_target_predictions():
    assert choose_move(Scores([.90, 0, .92, 0, 0]), np.ones(5), 78., .78, 1, [0, 2]) == 0
    assert choose_move(Scores([.60, 0, .92, 0, 0]), np.ones(5), 78., .78, 1, [0, 2]) == 2


def test_target_hold_requires_all_six_windows_inside_band():
    assert within_hold([78.] * 6, 78., .78)
    assert not within_hold([78.] * 5, 78., .78)
    assert not within_hold([78.] * 5 + [79.], 78., .78)


def test_new_range_requires_a_common_band_across_all_hold_windows():
    assert stable_evidence_band([78.] * 5, .02) is None
    assert stable_evidence_band([77.] * 3 + [79.] * 3, .01) is None
    low, high = stable_evidence_band([77.] * 3 + [79.] * 3, .02)
    assert low < 78. < high


def test_confirmed_hold_does_not_trigger_a_move_to_reduce_oil():
    current = COMMON_GRID[2]
    rows = {}
    for flow in (START_FLOW, current):
        node = SteadyNode("test", "L/W", flow, 2.4, .005, ("a"*64,), "synthetic")
        rows[flow] = dict(state="usable", node=asdict(node))
    prefix = [dict(action=dict(flow=flow, status="usable"), censored=False,
                   bands_um=[(77., 79.)], admitted=index)
              for index, flow in enumerate((START_FLOW, current), 1)]
    result = tracking(prefix, rows, {current: [78.] * 6}, TransitionReference([]), [], "local", 78., .01)
    assert result["held"] and not result["independent_flow_hold"]
    assert result["modeled_flow_changes"] == 0 and result["feedback_corrections"] == 0
    assert result["final_flow"] == current
