from __future__ import annotations

from dataclasses import asdict

import pytest

from backend.pid_control.model_library.local_transition_goal import TransitionReference
from backend.pid_control.model_library.steady_specialization import SteadyNode
from tools.benchmark_quality_calibration import GRID, evidence_band, quality_profiles, replay
from tools.benchmark_target_range import START_FLOW


def node(chip, flow, ratio, error=.005):
    return SteadyNode(chip, "test L/W", flow, ratio, error, ("a"*64,), "synthetic")


def record(flow, state, observation=None):
    return dict(flow=flow, state=state, node=asdict(observation) if observation is not None else None)


def test_relative_target_band_respects_uncertainty_and_target_denominator():
    observation = node("test", START_FLOW, 2.5, .035)
    assert evidence_band(observation, .02) is not None
    assert evidence_band(observation, .005) is None
    low, high = evidence_band(node("test", START_FLOW, 2.5, 0.), .02)
    assert low * 1.02 == pytest.approx(high * .98)


def test_quality_does_not_treat_a_missing_archive_as_a_negative():
    flow = GRID[0]
    unknown = [dict(attempts=[record(flow, "interrupted")])]
    negative = [dict(attempts=[record(flow, "measurement_unresolved")])]
    positive = [dict(attempts=[record(flow, "usable", node("other", flow, 2.5))])]
    assert quality_profiles(unknown, .02)[0] == quality_profiles([], .02)[0]
    assert quality_profiles(negative, .02)[0] < quality_profiles(unknown, .02)[0]
    assert quality_profiles(positive, .02)[0] > quality_profiles(unknown, .02)[0]


def test_unresolved_attempt_counts_and_sealed_setting_stays_unread():
    probe, reserved = GRID[2], GRID[3]
    rows = [record(START_FLOW, "usable", node("new", START_FLOW, 2.)),
            record(probe, "measurement_unresolved"),
            record(reserved, "usable", node("new", reserved, 2.1))]
    result = replay(dict(attempts=rows), TransitionReference([]), [], "local", .02, 2,
                    (START_FLOW, probe, reserved), reserved)
    second = result["steps"][1]
    assert second["action"] == {"flow": probe, "status": "measurement_unresolved"}
    assert second["admitted"] == 1
    assert second["target"]["suggested_flow"] == reserved


def test_unrecorded_selection_is_censored_instead_of_being_scored_as_failure():
    gap, reserved = GRID[2], GRID[3]
    rows = [record(START_FLOW, "usable", node("new", START_FLOW, 2.)),
            record(reserved, "usable", node("new", reserved, 2.1))]
    result = replay(dict(attempts=rows), TransitionReference([]), [], "local", .02, 3,
                    (START_FLOW, gap, reserved), reserved)
    assert result["stop"] == "archive_missing"
    assert result["steps"][1]["censored"]
    assert result["steps"][2]["action"] is None
    assert result["steps"][2]["target"]["suggested_outcome"] == "no_candidate"
