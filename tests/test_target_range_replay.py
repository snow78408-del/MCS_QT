from __future__ import annotations

from dataclasses import replace

import pytest

from backend.pid_control.model_library.local_transition_goal import TransitionReference
from backend.pid_control.model_library.steady_specialization import SteadyNode
from tools.benchmark_first_action_mpc import diameter
from tools.benchmark_target_range import START_FLOW, band_width, merge_bands, observed_band, replay, supported_bands


def node(flow, ratio, error=.005):
    return SteadyNode("new", "test L/W", flow, ratio, error, ("a"*64,), "synthetic")


def test_measured_target_bands_preserve_gaps_and_exclude_uncertain_means():
    reference = node(START_FLOW, 2.)
    farther = node((50., 20.), 2.4)
    bands = supported_bands([reference, farther], 50., .5)
    middle = (diameter(reference, 50.) + diameter(farther, 50.)) / 2
    assert len(bands) == 2 and not any(lo <= middle <= hi for lo, hi in bands)
    assert band_width(bands) < 2.
    assert observed_band(replace(reference, standard_error=.2), 50., .5) is None
    assert merge_bands([(3., 4.), (1., 2.), (2., 3.)]) == [(1., 4.)]


def test_expanding_range_does_not_read_the_independent_target():
    records = [node(START_FLOW, 2.), node((45., 20.), 2.05), node((50., 20.), 2.2), node((55., 20.), 2.3)]
    nodes = {n.flow: n for n in records}
    reserved = records[1].flow
    changed = {**nodes, reserved: replace(nodes[reserved], mean_ratio=2.5)}
    params = dict(reference=TransitionReference([]), held=(reserved,), method="active_local",
                  width=50., tolerance=.5, max_step=22., budget=3)
    original = replay(nodes, **params)
    adjusted = replay(changed, **params)
    for old, new in zip(original, adjusted):
        assert old["measured_flows"] == new["measured_flows"]
        assert old["supported_target_bands_um"] == new["supported_target_bands_um"]
        assert list(reserved) not in old["measured_flows"]
        assert old["heldout"][0]["target_um"] != new["heldout"][0]["target_um"]
    assert original[-1]["nodes_measured"] == 3
    assert original[-1]["covered_width_um"] >= original[0]["covered_width_um"]


def test_range_budget_preserves_step_constraint_and_counts_only_measured_nodes():
    start = node(START_FLOW, 2.)
    unreachable = node((70., 20.), 2.4)
    result = replay({r.flow: r for r in (start, unreachable)}, TransitionReference([]), (), "fixed_local",
                    width=50., tolerance=.5, max_step=22., budget=3)
    assert [row["nodes_measured"] for row in result] == [1, 1, 1]
    assert result[0]["covered_width_um"] == pytest.approx(result[-1]["covered_width_um"])
