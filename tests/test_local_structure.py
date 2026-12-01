from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from backend.pid_control.model_library.local_structure import (
    STRUCTURES, LocalStructureExperts, PrivateFit, Structure, fit_private, select_structure,
)
from test_trajectory_learning import sequence
from tools.benchmark_private_structure_mpc import select_action
from tools.benchmark_structure_guided_calibration import select_probe


def recording(chip, uid, after):
    capture = sequence(chip, uid, after)
    inputs = (dict(capture.inputs[0], kind='isolated_recorded_step'),)
    return replace(capture, inputs=inputs)


def test_historical_structure_advice_can_break_near_tie_and_retains_private_parameters():
    simple = PrivateFit(Structure(1, False), 10., 0., (.2,), .000100)
    slower = PrivateFit(Structure(2, False), 30., 10., (-.4,), .000101)
    fits = [simple, slower]
    advice = {'historical': {simple.structure: .001, slower.structure: .000020}}
    assert select_structure(fits, {}) is simple
    assert select_structure(fits, advice) is slower
    clear_private_evidence = replace(slower, selection_loss=.000300)
    assert select_structure([simple, clear_private_evidence], advice) is simple
    assert select_structure(fits, advice, historical_share=0.) is simple
    assert select_structure([simple, clear_private_evidence], advice, historical_share=1.) is clear_private_evidence
    with pytest.raises(ValueError, match='between zero and one'):
        select_structure(fits, advice, historical_share=1.01)


def test_private_fit_rejects_unidentified_two_flow_structure_and_does_not_read_query_outputs():
    first = recording('new', 'first', (40., 20.))
    second = recording('new', 'second', (60., 20.))
    assert fit_private((first, second), Structure(1, True)) is None
    fitted = fit_private((first, second), Structure(1, False))
    assert fitted is not None
    query = recording('new', 'query', (45., 20.))
    masked = replace(query, lengths_px=(None,) * len(query.end_times_s))
    assert select_action(fitted, first.initial_flow, [query], .97) == select_action(
        fitted, first.initial_flow, [masked], .97)
    np.testing.assert_equal(fitted.forecast(query, (10., 20.)), fitted.forecast(masked, (10., 20.)))


def test_experts_reject_current_chip_and_measurement_mismatch():
    s = recording('donor', 'donor-one', (45., 20.))
    bank = LocalStructureExperts((s,), STRUCTURES)
    with pytest.raises(ValueError, match='exclude'):
        bank.opinions((s,))
    new = replace(recording('private', 'private-one', (45., 20.)), measurement_domain='other')
    with pytest.raises(ValueError, match='compatible'):
        bank.opinions((new,))


def test_probe_opinion_can_choose_a_matched_ratio_action_without_overriding_excitation():
    start, anchor = (70., 20.), (50., 20.)
    separate_action, equal_ratio = (79., 31.5), (54.25, 15.5)
    assert select_probe(start, anchor, [separate_action, equal_ratio], separate_total=False) == separate_action
    assert select_probe(start, anchor, [separate_action, equal_ratio], separate_total=True) == equal_ratio
    assert select_probe(start, anchor, [separate_action, (69.3, 19.8)], separate_total=True) == separate_action


def test_control_region_uses_valid_settings_and_preserves_independent_excitation():
    start, anchor = (70., 20.), (50., 20.)
    separate_action, equal_ratio = (79., 31.5), (54.25, 15.5)
    result = select_probe(start, anchor, [separate_action, equal_ratio], separate_total=True,
                          control_flows=[(90., 20.), (85., 24.3)])
    assert result == separate_action
