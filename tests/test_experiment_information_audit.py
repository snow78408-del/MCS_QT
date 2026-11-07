from __future__ import annotations

import json
import pytest

from tools.experiment_information_audit import (
    budget, design_diagnostics, historical_background, planned_blocks,
)


def test_block_offsets_destroy_q2_main_effect_identifiability():
    r = design_diagnostics(planned_blocks())
    assert r['static_rank'] == 4
    assert r['block_adjusted_flow_rank'] == 2
    assert r['block_adjusted_identifiable'] == dict(q1=True, q2=False, q1_q2_interaction=True)
    assert r['flow_and_common_stage_rank'] == 3
    assert json.loads(json.dumps(r)) == r


def test_validation_points_do_not_change_design_diagnostics():
    blocks = planned_blocks()
    expected = design_diagnostics(blocks)
    blocks[-1]['after'] = [10000, 10000]
    assert design_diagnostics(blocks) == expected


def test_rank_alone_does_not_prove_a_reverse_block_is_redundant():
    r = design_diagnostics([b for b in planned_blocks() if b['id'] != 'X20_down'])
    assert r['static_rank'] == 4
    assert r['directional_repeats']['20.0'] == dict(up=1, down=0)


def test_per_pump_budget_includes_startup_transaction_and_headroom():
    values = [budget(b) for b in planned_blocks()]
    assert all(r['below_900_ul'] for r in values)
    assert max(r['upper_ul'][0] for r in values) == pytest.approx(822.125)
    assert sum(r['nominal_ul'][0] for r in values) == pytest.approx(5400.)
    assert sum(r['upper_ul'][0] for r in values) == pytest.approx(6533.25)
    assert not values[0]['hardware_executable']


def test_no_background_samples_is_not_zero_noise_and_exclusions_preserved():
    assert historical_background([])['sample_sd_px'] is None
    points = [dict(date='20261026', window='tail', block='A', uid=f'A_{i}',
                   q1=70, q2=20, value=v, excluded=None) for i, v in [(1, 70), (2, 73)]]
    r = historical_background(points)
    assert r['maximum_absolute_shift_px'] == 3
    assert r['sample_sd_px'] is None
    points[1]['excluded'] = 'unusable'
    assert historical_background(points)['samples'] == 0
