from __future__ import annotations

import pytest

from backend.pid_control.survey_counterfactual import score_hold_windows


def windows():
    return [
        dict(start_s=float(t), end_s=float(t + 10), scoring_true_um=73.0, measured_um=73.0) for t in range(0, 120, 10)
    ]


def test_complete_hold_passes_and_unknown_twenty_second_gap_cannot_be_filtered_out():
    rows = windows()
    assert score_hold_windows(rows, 120.0, 73.0)["conditional_success"]
    missing = [r for i, r in enumerate(rows) if i not in (4, 5)]
    result = score_hold_windows(missing, 120.0, 73.0)
    assert not result["conditional_success"]
    assert result["source_coverage_fraction"] == pytest.approx(100 / 120)


def test_missing_measurement_or_outside_band_counts_against_full_time_not_remaining_samples():
    rows = windows()
    rows[2]["measured_um"] = None
    rows[3]["measured_um"] = 74.0
    assert not score_hold_windows(rows, 120.0, 73.0)["conditional_success"]
    rows = windows()
    rows[1]["start_s"] = 0.0
    with pytest.raises(ValueError):
        score_hold_windows(rows, 120.0, 73.0)
