from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from backend.pid_control.model_library.goal_calibration_design import (
    CalibrationBelief, choose_calibration_index, initial_belief,
)
from backend.pid_control.model_library.local_transition_goal import TransitionReference
from backend.pid_control.model_library.steady_goal_transfer import HistoricalShape
from backend.pid_control.model_library.steady_specialization import SteadyNode
from tools.benchmark_active_calibration import replay_session
from tools.benchmark_first_action_mpc import diameter


def node(chip, flow, ratio):
    return SteadyNode(chip, "test L/W", flow, ratio, .005, ("a"*64,), "synthetic")


def test_public_belief_anchors_and_updates_opposing_experts_with_one_measurement():
    start, probe, query = (50., 20.), (55., 20.), (60., 20.)
    growing = HistoricalShape([node("up", q, y) for q, y in zip((start, probe, query), (2., 2.25, 2.4))])
    falling = HistoricalShape([node("down", q, y) for q, y in zip((start, probe, query), (2., 1.75, 1.6))])
    reference = TransitionReference([growing, falling])
    belief = initial_belief(node("new", start, 2.2), [start, probe, query], reference)
    assert np.exp(belief.means[:, 0]) == pytest.approx([2.2, 2.2, 2.2])
    assert np.exp(belief.means[:, 2]) == pytest.approx([2.2, 2.64, 1.76])
    updated = belief.observe(1, math.log(2.2 * 2.25 / 2.))
    assert updated.weights[1] > updated.weights[2]
    assert np.all(updated.predictive_sd()[:, 2] <= belief.predictive_sd()[:, 2])
    with pytest.raises(ValueError, match="complete replay chip"):
        initial_belief(node("up", start, 2.), [start, probe, query], reference)


def test_lookahead_sees_second_reachable_setting_without_reading_its_label():
    means = np.array([[0., .055, -.12, 0.]])
    belief = CalibrationBelief(means, np.eye(4)[None, :, :] * .01**2, np.array([0.]), .005)
    band = (-.04, .04)
    assert choose_calibration_index(belief, band, [1, 2], {}) == 1
    assert choose_calibration_index(belief, band, [1, 2], {2: [3]}) == 2


def test_first_action_does_not_use_hidden_measured_sizes():
    start, left, right = (50., 20.), (45., 20.), (55., 20.)
    nodes = {q: node("new", q, y) for q, y in zip((start, left, right), (2., 1.9, 2.3))}
    permuted = {**nodes, left: replace(nodes[left], mean_ratio=2.3), right: replace(nodes[right], mean_ratio=1.9)}
    args = dict(width=50., tolerance=.3, max_step=12., action_limit=1)
    target = diameter(nodes[right], 50.)
    first = replay_session(nodes, start, target, None, "active_local", **args)
    second = replay_session(permuted, start, target, None, "active_local", **args)
    assert first["trace"][0]["flow"] == second["trace"][0]["flow"]
    assert first["trace"][0]["observed_um"] != second["trace"][0]["observed_um"]


def test_sealed_second_target_is_not_sampled_before_primary_target_check():
    start, extra, held = (50., 20.), (55., 20.), (52., 20.)
    nodes = {q: node("new", q, y) for q, y in zip((start, extra, held), (2., 2.2, 2.35))}
    outcome = replay_session(nodes, start, diameter(nodes[extra], 50.), None, "fixed_local",
                             width=50., tolerance=.3, max_step=12., action_limit=2, reserved=held)
    assert outcome["trace"][0]["flow"] == list(extra)
    assert outcome["additional_nodes_to_target"] == 1
    assert outcome["labeled_nodes_total"] == 2
    assert outcome["second_goal"]["chosen_flow"] == list(held)
    assert outcome["second_goal"]["first_move_hit"]
