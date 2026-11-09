from __future__ import annotations

import pytest

from backend.vision.crossing_statistics import CrossingStatistics


def test_same_drop_in_many_frames_is_counted_once_at_crossing():
    stats = CrossingStatistics(gate_x=100., maximum_speed_px_s=50., bound_source="independent synthetic bound")
    for i in range(41):
        center = 80. + i
        result = stats.update(i * .05, [(center-10, center+10)], view_id="a", phase_accepted=True)
    assert result["total_qualified_image_crossings"] == 1
    assert result["diagnostic_frame_candidates"] == 41
    assert result["mean_length_px"] == 20.
    assert result["physical_generated_count"] is None


def test_variable_frame_interval_uses_actual_dt_not_a_fixed_pixel_cutoff():
    stats = CrossingStatistics(gate_x=100., maximum_speed_px_s=100., bound_source="independent synthetic bound")
    stats.update(0., [(70., 90.)], view_id="a", phase_accepted=True)
    stats.update(.1, [(80., 100.)], view_id="a", phase_accepted=True)
    result = stats.update(.3, [(100., 120.)], view_id="a", phase_accepted=True)
    assert result["total_qualified_image_crossings"] == 1
    assert result["events"][0]["estimated_crossing_s"] == pytest.approx(.2)
    assert result["events"][0]["crossing_time_bracket_s"] == [.1,.3]


def test_missing_bound_bad_phase_or_changed_view_cannot_produce_crossing():
    for kind in ("missing", "phase", "view"):
        stats = CrossingStatistics(gate_x=100., maximum_speed_px_s=100. if kind != "missing" else None,
                                   bound_source="synthetic" if kind != "missing" else "")
        stats.update(0., [(80., 100.)], view_id="a", phase_accepted=True)
        result = stats.update(.2, [(100., 120.)], view_id="b" if kind == "view" else "a",
                              phase_accepted=kind != "phase")
        assert result["total_qualified_image_crossings"] == 0


def test_motion_across_half_pitch_is_not_resolved_by_looking_at_nearest_drop():
    stats = CrossingStatistics(gate_x=100., maximum_speed_px_s=100., bound_source="synthetic")
    stats.update(0., [(30., 50.), (90., 110.)], view_id="a", phase_accepted=True)
    result = stats.update(1., [(40., 60.), (100., 120.)], view_id="a", phase_accepted=True)
    assert result["reason"] == "temporal_alias_risk"
    assert result["total_qualified_image_crossings"] == 0


def test_samples_are_bounded_and_time_regression_is_rejected():
    stats = CrossingStatistics(gate_x=100., maximum_speed_px_s=50., bound_source="synthetic", sample_capacity=2)
    for index in range(4):
        start = index * 2.
        stats.update(start, [], view_id="a", phase_accepted=True)
        stats.update(start+.1, [(80., 100.)], view_id="a", phase_accepted=True)
        result = stats.update(start+.6, [(100., 120.)], view_id="a", phase_accepted=True)
    assert result["total_qualified_image_crossings"] == 4
    assert result["rolling_crossing_samples"] == 2
    with pytest.raises(ValueError):
        stats.update(0., [], view_id="a", phase_accepted=True)
