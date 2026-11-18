from __future__ import annotations

from dataclasses import replace

import pytest

from backend.pid_control.model_library.observed_range import SizeFrame, observed_envelope


def frame(index, ratios=(2., 3.), flow=(50., 20.), **kwargs):
    return SizeFrame('chip-a', 'capture-a', float(index*10+1), flow, f'{index:064x}', ratios,
                     'source-channel-metric-v1', **kwargs)


def test_repeated_small_drops_expand_population_beyond_node_means():
    result = observed_envelope([frame(i) for i in range(5)])
    assert result['recurring_lower']['value_ratio'] == 2.
    assert result['recurring_upper']['value_ratio'] == 3.
    assert result['operating_point_mean_range_ratio'] == [2.5, 2.5]
    assert not result['sustained_control_range_proven']


def test_isolated_small_detection_and_duplicate_images_cannot_set_recurring_minimum():
    rows = [frame(i) for i in range(5)] + [frame(8, (0.9,))]*20
    result = observed_envelope(rows)
    assert result['observed_extrema_ratio'][0] == .9
    assert result['recurring_lower']['value_ratio'] == 2.
    assert result['duplicates_removed'] == 19


def test_crowded_single_picture_is_not_repeated_temporal_evidence():
    rows = [replace(frame(i, (1.,)*100), offset_s=1.) for i in range(5)]
    assert observed_envelope(rows)['recurring_lower'] is None


def test_unknown_frames_stay_unresolved_and_interior_flow_may_have_smallest_drop():
    rows = [frame(i, (3.,), (30., 20.)) for i in range(5)]
    rows += [frame(i+10, (1.5, 2.), (45., 20.)) for i in range(5)]
    rows += [frame(i+20, (2.5,), (90., 20.)) for i in range(5)]
    rows += [frame(99, ())]
    result = observed_envelope(rows)
    assert result['recurring_lower']['value_ratio'] == 1.5
    assert result['edge_flow_recurring_upper']['value_ratio'] == 3.
    assert result['unresolved_frames'] == 1


def test_window_mean_weights_frames_instead_of_number_of_visible_drops():
    result = observed_envelope([frame(1, (1.,)*50), replace(frame(2, (3.,)), offset_s=11.)])
    assert result['sampled_window_means'][0]['mean_ratio'] == 2.


def test_cannot_mix_chips_or_conflicting_source_attribution():
    with pytest.raises(ValueError, match='One chip'):
        observed_envelope([frame(1), replace(frame(2), chip_group='chip-b')])
    with pytest.raises(ValueError, match='Conflicting'):
        observed_envelope([frame(1), replace(frame(1), flow=(90., 20.))])


def test_small_band_has_no_interpolated_observations():
    rows = [frame(i, (1.,), (40., 20.)) for i in range(5)]
    rows += [frame(i+10, (3.,), (50., 20.)) for i in range(5)]
    result = observed_envelope(rows)
    assert result['recurring_lower']['observed_band_ratio'] == [1., 1.]
    assert result['unsampled_between_flow_values']
