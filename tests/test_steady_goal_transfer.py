from __future__ import annotations

import numpy as np
import pytest

from backend.pid_control.model_library.local_transition_goal import (
    LocalTransitionGoalModel, TransitionReference, choose_local_transition_goal,
)
from backend.pid_control.model_library.steady_goal_transfer import HistoricalShape, SteadyGoalModel, choose_first_goal
from backend.pid_control.model_library.steady_specialization import SteadyNode
from backend.vision.plug_geometry import equivalent_sphere_diameter_px


def node(chip, flow, ratio):
    return SteadyNode(chip, "test L/W", flow, ratio, .005, ("a"*64,), "synthetic")


def diameter(ratio):
    return equivalent_sphere_diameter_px(50. * ratio, 50., 50.)


def goal(model, target, candidates):
    return choose_first_goal(model, candidates, start=model.reference, target_um=target,
                             width_um=50., max_step_ul_min=12., tolerance_um=.35)


def test_one_anchor_borrows_an_actual_historical_change():
    flows = [(47., 20.), (50., 20.), (55., 20.), (60., 20.)]
    shape = HistoricalShape([node("old", q, v) for q, v in zip(flows, [2.1, 2., 1.85, 1.7])])
    anchors = [node("current", flows[1], 2.4)]
    local = goal(SteadyGoalModel(anchors), diameter(1.85*1.2), flows)
    assisted = goal(SteadyGoalModel(anchors, [shape]), diameter(1.85*1.2), flows)
    assert local["status"] == "closest_outside_band" and local["moves"] == 0
    assert assisted["flow"] == [55., 20.]
    assert assisted["one_move_supported"] and not assisted["execute"]
    assert assisted["oil_water_ratio"] == 2.75


def test_two_anchors_keep_the_actual_measured_sizes():
    flows = [(50., 20.), (55., 20.), (60., 20.)]
    shape = HistoricalShape([node("old", q, v) for q, v in zip(flows, [2., 1.9, 1.8])])
    model = SteadyGoalModel([node("current", flows[0], 2.4), node("current", flows[2], 2.3)], [shape])
    predicted, _, _ = model.predict(np.array(flows))
    assert np.exp(predicted[[0, 2]]) == pytest.approx([2.4, 2.3])
    assert goal(model, diameter(2.4), flows)["moves"] == 0


def test_two_channel_inversion_distinguishes_equal_ratios_with_different_total_flow():
    start, same_ratio, other = (50.,20.), (55.,22.), (52.,21.)
    shape = HistoricalShape([node("old", q, v) for q,v in
        [(start, 2.), (same_ratio, 2.3), (other, 1.8), ((55.,20.), 1.9)]])
    model = SteadyGoalModel([node("current", start, 2.4)], [shape])
    result = goal(model, diameter(2.3 * 1.2), [same_ratio,other])
    assert result["flow"] == [55.,22.]
    assert result["oil_water_ratio"] == 2.5 and result["total_ul_min"] == 77.
    with pytest.raises(ValueError, match="exclude this chip"):
        SteadyGoalModel([node("old", start, 2.)], [shape])


def historical(chip, samples):
    return HistoricalShape([node(chip, flow, size) for flow, size in samples])


def test_local_expert_survives_unrelated_anchor_and_does_not_extrapolate():
    start, second, query, beyond = (50., 20.), (40., 20.), (55., 20.), (65., 20.)
    shape = historical("old", [(start, 2.), (query, 2.2), ((60., 20.), 2.4)])
    private = [node("new", second, 2.1), node("new", start, 2.4)]
    model = LocalTransitionGoalModel(private, TransitionReference([shape]))
    forecasts = model.scenarios(start, [query, beyond])
    assert np.exp(forecasts[query][0].center_log) == pytest.approx(2.4 * 2.2 / 2.)
    assert forecasts[beyond] == ()
    with pytest.raises(ValueError, match="exclude this chip"):
        LocalTransitionGoalModel([node("old", start, 2.)], model.reference)


def test_local_expert_preserves_opposing_hypotheses_and_suggests_a_probe():
    start, query = (50., 20.), (55., 20.)
    rising = historical("up", [(start, 2.), (query, 2.2)])
    falling = historical("down", [(start, 2.), (query, 1.8)])
    model = LocalTransitionGoalModel([node("new", start, 2.)], TransitionReference([rising, falling]))
    forecasts = model.scenarios(start, [query])[query]
    assert [np.exp(item.center_log) for item in forecasts] == pytest.approx([2.2, 1.8])
    assert [item.weight for item in forecasts] == pytest.approx([.5, .5])
    plan = choose_local_transition_goal(model, [query], start=start, target_um=diameter(2.2),
                                       width_um=50., max_step_ul_min=12., tolerance_um=.2)
    assert plan["calibration_probe_flow"] == list(query)
    assert not plan["one_move_supported"] and not plan["execute"]


def test_local_response_updates_expert_score_and_constrains_adjacent_forecast():
    start, anchor, query = (50., 20.), (55., 20.), (56., 20.)
    rising = historical("up", [(start, 2.), (anchor, 2.3), (query, 2.36)])
    falling = historical("down", [(start, 2.), (anchor, 1.8), (query, 1.76)])
    reference = TransitionReference([rising, falling])
    model = LocalTransitionGoalModel([node("new", start, 2.), node("new", anchor, 2.2)], reference)
    forecasts = model.scenarios(start, [anchor, query])
    assert np.exp(forecasts[anchor][0].center_log) == pytest.approx(2.2)
    up, down = forecasts[query]
    assert up.weight > down.weight
    assert 2.2 < np.exp(up.center_log) < 2.3


def test_verification_can_use_closer_unmeasured_response_when_no_expert_hits_band():
    start, known, query = (50., 20.), (54., 20.), (56., 20.)
    shape = historical("old", [(start, 2.), (known, 2.15), (query, 2.2)])
    model = LocalTransitionGoalModel([node("new", start, 2.), node("new", known, 2.15)],
                                     TransitionReference([shape]))
    args = dict(start=start, target_um=diameter(2.3), width_um=50., max_step_ul_min=12., tolerance_um=.1)
    plan = choose_local_transition_goal(model, [known, query], **args)
    assert not plan["one_move_supported"] and not plan["execute"]
    assert plan["calibration_probe_flow"] == list(query)
    assert plan["calibration_probe_reason"] == "closer_supported_response"
    assert choose_local_transition_goal(model, [known], **args)["calibration_probe_flow"] is None


def test_local_inverse_uses_both_flows_and_keeps_pump_gap_and_move_limit():
    start, goal_flow, other = (50., 20.), (55., 22.), (52., 21.)
    shape = historical("old", [(start, 2.), (goal_flow, 2.3), (other, 1.8), ((55., 20.), 1.9)])
    model = LocalTransitionGoalModel([node("new", start, 2.4)], TransitionReference([shape]))
    plan = choose_local_transition_goal(
        model, [goal_flow, other, (30., 29.9), (80., 32.)], start=start,
        target_um=diameter(2.3 * 1.2), width_um=50., max_step_ul_min=12., tolerance_um=.35)
    assert plan["flow"] == list(goal_flow)
    assert plan["available_options"] == 3
    assert plan["oil_water_ratio"] == 2.5 and plan["total_ul_min"] == 77.
    assert plan["one_move_supported"] and not plan["execute"]


@pytest.mark.parametrize("start, expected, desired_ratio", [
    ((50., 20.), (40., 20.), 2.3),
    ((50., 20.), (60., 20.), 1.7),
    ((50., 20.), (48., 22.), 2.5),
    ((40., 20.), (30., 20.), 1.5),
])
def test_local_inverse_selects_either_side_or_a_two_channel_action(start, expected, desired_ratio):
    evidence = [((30., 20.), 1.5), ((40., 20.), 2.3), ((50., 20.), 2.0),
                ((60., 20.), 1.7), ((70., 20.), 1.8), ((48., 22.), 2.5), ((52., 20.), 1.9)]
    baseline = dict(evidence)[start]
    model = LocalTransitionGoalModel([node("new", start, baseline)],
                                     TransitionReference([historical("old", evidence)]))
    target = diameter(desired_ratio)
    plan = choose_local_transition_goal(model, [flow for flow, _ in evidence], start=start,
                                       target_um=target, width_um=50., max_step_ul_min=22.,
                                       tolerance_um=target * .01)
    assert plan["flow"] == list(expected)
    assert plan["one_move_supported"] and not plan["execute"]
