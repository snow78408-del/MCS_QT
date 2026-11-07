from __future__ import annotations

from dataclasses import replace

from tools.replay_bo_measurement import build_period, match_intervals, qualify_periods


def frame(values):
    return dict(diameters_um_estimate=values, raw_candidates=len(values))


def test_matching_is_one_to_one_and_rejects_cross_body_intervals():
    result = match_intervals([(10, 30), (10, 90)], [(10, 30), (70, 90)])
    assert (result['tp'], result['fp'], result['fn']) == (1, 1, 1)


def test_missing_sample_does_not_become_zero_diameter_or_valid_period():
    period = build_period([frame([72., 72.])] * 9, 50, 20)
    assert period.diameter_um == 72.
    assert not period.measurement_valid
    empty = build_period([frame([])] * 10, 50, 20)
    assert empty.diameter_um is None
    assert not empty.measurement_valid


def test_intermittent_empty_sample_breaks_window_evidence():
    period = build_period([frame([72.])] * 9 + [frame([])], 50, 20)
    assert not period.measurement_valid
    result = qualify_periods([period] * 9, 72.)
    assert not result['diagnostic_point_qualification']


def test_three_distinct_windows_needed_and_no_actual_search_claimed():
    period = build_period([frame([72., 72.])] * 10, 50, 20)
    assert not qualify_periods([period] * 8, 72.)['diagnostic_point_qualification']
    result = qualify_periods([period] * 9, 72.)
    assert result['diagnostic_point_qualification']
    assert not result['actual_bo_search_executed']
    assert not result['calibrated_control_qualification']


def test_bad_period_is_not_hidden_by_median_of_good_periods():
    period = build_period([frame([72.])] * 10, 50, 20)
    periods = [period] * 9
    periods[4] = replace(period, diameter_um=85.)
    assert not qualify_periods(periods, 72.)['diagnostic_point_qualification']


def test_unknown_input_changes_cannot_be_used_as_bo_responses():
    import pytest
    period = build_period([frame([72.])] * 10, 50, 20)
    with pytest.raises(AssertionError):
        qualify_periods([period, replace(period, q1=60.), period], 72.)
