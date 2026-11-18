from __future__ import annotations

import pytest

from tools.benchmark_production_band import score_run, scenario_cases


def saved_trajectory(target=70.0, baseline=75.0, tail_mean=68.0):
    rows = []
    for end in range(70, 1201, 10):
        rows.append(
            dict(
                start_s=end - 10.0,
                end_s=float(end),
                target_um=target,
                measurement_um=tail_mean,
                scoring_true_mean_um=tail_mean,
                scoring_abs_error_um=abs(tail_mean - target),
                transaction_committed=end == 70.0,
                current_flows=[60.0, 22.0] if end == 70.0 else [62.0, 22.0],
                parameters_after_feedback=dict(version=0),
            )
        )
    return dict(
        windows=rows,
        baseline_measured_um=baseline,
        summary=dict(forecast_rmse_um=0.1, transactions=1, parameter_updates=0),
    )


def test_long_production_requires_true_tail_band_coverage_after_measured_arrival():
    data = saved_trajectory()
    result = score_run(data)
    assert result["sustained_production_passed"] and result["active_production_passed"]
    for row in data["windows"][-60:]:
        row.update(scoring_true_mean_um=64.0, scoring_abs_error_um=6.0)
    result = score_run(data)
    assert result["goal"]["phase"] == "succeeded"
    assert not result["sustained_production_passed"] and result["tail_truth_band_fraction"] == 0.0


def test_initially_in_band_runs_cannot_count_as_active_arrivals():
    result = score_run(saved_trajectory(target=72.5, baseline=75.0, tail_mean=72.0))
    assert result["initial_in_band"] and result["sustained_production_passed"]
    assert not result["active_production_passed"]


def test_random_scenarios_are_deterministic_and_retain_different_transport_dynamics():
    first = scenario_cases(700, 3)
    assert first == scenario_cases(700, 3)
    assert first[-1] != scenario_cases(701, 3)[-1]
    assert len(first) == 11
    assert any(world.restart_rebound_um for world in first)


def test_relative_range_scoring_does_not_require_exact_target_center():
    result = score_run(saved_trajectory(target=70.0, tail_mean=68.0))
    assert result["tolerance_um"] == pytest.approx(3.5)
    assert result["tail_truth_band_fraction"] == 1.0


def test_late_recovery_keeps_its_original_timeout_and_reports_long_run_production():
    data = saved_trajectory()
    for row in data["windows"]:
        if row["end_s"] <= 400.0:
            row.update(measurement_um=75.0, scoring_true_mean_um=75.0, scoring_abs_error_um=5.0)
    result = score_run(data)
    assert not result["sustained_production_passed"]
    assert result["goal"]["phase"] == "timed_out"
    assert result["long_run_production_passed"]
    assert result["long_run_goal"]["first_qualified_at"] > 360.0
