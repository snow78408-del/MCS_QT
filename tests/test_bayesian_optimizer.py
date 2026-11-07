from __future__ import annotations

import pytest

from backend.optimization import (
    BayesianOptimizationConfig,
    OptimizationObservation,
    SafeBayesianOptimizer,
)


def _config(**overrides) -> BayesianOptimizationConfig:
    values = {
        "target_diameter_um": 50.0,
        "q1_min": 40.0,
        "q1_max": 80.0,
        "q2_min": 5.0,
        "q2_max": 35.0,
        "measured_response_delay_ms": 1200.0,
        "settling_time_ms": 3000.0,
        "response_delay_source": "visual_step_response",
        "initial_sample_count": 4,
        "maximum_observations": 10,
        "confirmation_count": 2,
        "minimum_valid_droplets": 3,
        "random_seed": 7,
    }
    values.update(overrides)
    return BayesianOptimizationConfig(**values)


def _observation(candidate, diameter: float, **overrides) -> OptimizationObservation:
    values = {
        "candidate_id": candidate.candidate_id,
        "q1": candidate.q1,
        "q2": candidate.q2,
        "diameter_um": diameter,
        "frequency_hz": 10.0,
        "diameter_cv_percent": 2.0,
        "valid_droplets": 10,
        "period_count": 3,
        "diameter_standard_error_um": 0.0,
    }
    values.update(overrides)
    return OptimizationObservation(**values)


def test_optimizer_requires_independently_measured_response_delay() -> None:
    with pytest.raises(ValueError, match="independently measured"):
        _config(response_delay_source="serial_reply")
    with pytest.raises(ValueError, match="independently measured"):
        _config(response_delay_source="串口应答时间")
    with pytest.raises(ValueError, match="measured physical/visual"):
        _config(measured_response_delay_ms=0.0)
    with pytest.raises(ValueError, match="shorter"):
        _config(measured_response_delay_ms=4000.0, settling_time_ms=3000.0)


def test_confirmation_repeats_target_feasible_point_not_objective_best() -> None:
    optimizer = SafeBayesianOptimizer(
        _config(
            initial_sample_count=2,
            maximum_observations=5,
            confirmation_count=2,
            cv_weight=100.0,
        ),
        initial_point=(50.0, 20.0),
    )
    first = optimizer.ask()
    optimizer.tell(_observation(first, diameter=60.0, diameter_cv_percent=0.0))
    feasible = optimizer.ask()
    optimizer.tell(_observation(feasible, diameter=50.0, diameter_cv_percent=4.0))

    confirmation = optimizer.ask()

    assert (confirmation.q1, confirmation.q2) == pytest.approx((feasible.q1, feasible.q2))
    optimizer.tell(_observation(confirmation, diameter=50.0, diameter_cv_percent=4.0))
    status = optimizer.status()
    assert status.completed
    assert status.confirmed_operating_point is not None
    assert status.best_operating_point is not None
    assert status.confirmed_operating_point.q1 == pytest.approx(feasible.q1)
    assert status.best_operating_point.q1 == pytest.approx(first.q1)


def test_every_candidate_obeys_joint_pump_constraints() -> None:
    optimizer = SafeBayesianOptimizer(_config())
    for index in range(6):
        candidate = optimizer.ask()
        assert optimizer.is_feasible(candidate.q1, candidate.q2)
        optimizer.tell(_observation(candidate, diameter=70.0 - index))


def test_optimizer_starts_from_current_verified_operating_point() -> None:
    optimizer = SafeBayesianOptimizer(_config(), initial_point=(50.0, 20.0))

    candidate = optimizer.ask()

    assert candidate.q1 == pytest.approx(50.0)
    assert candidate.q2 == pytest.approx(20.0)
    assert "verified operating-point seed" in candidate.reason


def test_default_total_flow_limit_matches_pid_envelope() -> None:
    assert _config().total_flow_max == 225.0


def test_q1_above_q2_invariant_survives_runtime_config_mutation() -> None:
    config = _config(q1_min=5.0)
    config.min_q1_q2_gap = -100.0
    optimizer = SafeBayesianOptimizer(config)

    assert not optimizer.is_feasible(20.0, 20.0)
    assert not optimizer.is_feasible(20.1, 20.0)
    assert optimizer.is_feasible(20.2, 20.0)


def test_successful_point_is_repeated_before_completion() -> None:
    optimizer = SafeBayesianOptimizer(_config())
    first = optimizer.ask()
    optimizer.tell(_observation(first, diameter=50.5))

    confirmation = optimizer.ask()
    assert confirmation.q1 == pytest.approx(first.q1)
    assert confirmation.q2 == pytest.approx(first.q2)
    optimizer.tell(_observation(confirmation, diameter=49.5))

    status = optimizer.status()
    assert status.completed
    assert status.best_operating_point is not None
    assert status.confirmation_count == 2


def test_invalid_measurements_retry_without_training_the_gp() -> None:
    optimizer = SafeBayesianOptimizer(_config(invalid_retry_limit=1))
    candidate = optimizer.ask()
    optimizer.tell(
        _observation(
            candidate,
            diameter=50.0,
            measurement_valid=False,
            invalid_reason="vision invalid",
        )
    )
    assert optimizer.ask() == candidate
    assert optimizer.status().observation_count == 0

    optimizer.tell(
        _observation(
            candidate,
            diameter=50.0,
            valid_droplets=0,
            invalid_reason="sample insufficient",
        )
    )
    assert optimizer.status().failed


def test_frequency_target_is_optional_but_enforced_when_configured() -> None:
    optimizer = SafeBayesianOptimizer(_config(target_frequency_hz=20.0))
    candidate = optimizer.ask()
    optimizer.tell(_observation(candidate, diameter=50.0, frequency_hz=10.0))
    assert optimizer.status().confirmation_count == 0

@pytest.mark.parametrize('diameter,accepted', [(74.0, True), (76.0, True), (71.93, False), (76.01, False)])
def test_absolute_tolerance_overrides_legacy_five_percent(diameter, accepted) -> None:
    optimizer = SafeBayesianOptimizer(_config(target_diameter_um=75., diameter_absolute_tolerance_um=1.))
    candidate = optimizer.ask()
    optimizer.tell(_observation(candidate, diameter))
    assert bool(optimizer.status().confirmation_count) is accepted


def test_explicit_relative_tolerance_fallback() -> None:
    optimizer = SafeBayesianOptimizer(_config(target_diameter_um=75., diameter_absolute_tolerance_um=None))
    candidate = optimizer.ask()
    optimizer.tell(_observation(candidate, 71.93))
    assert optimizer.status().confirmation_count == 1


@pytest.mark.parametrize('overrides', [
    {'diameter_cv_percent': 30.}, {'diameter_cv_percent': None},
    {'invalid_fraction': .11}, {'period_count': 1},
    {'maximum_period_cv_percent': 30.}, {'maximum_period_invalid_fraction': .5},
    {'minimum_period_diameter_um': 40.}, {'maximum_period_diameter_um': 60.},
])
def test_mean_on_target_cannot_hide_unstable_or_incomplete_window(overrides) -> None:
    optimizer = SafeBayesianOptimizer(_config())
    candidate = optimizer.ask()
    optimizer.tell(_observation(candidate, 50., **overrides))
    assert optimizer.status().confirmation_count == 0
    assert not optimizer.status().completed


@pytest.mark.parametrize('overrides', [{'invalid_fraction': float('nan')}, {'diameter_cv_percent': float('inf')}])
def test_nonfinite_quality_does_not_train_gp(overrides) -> None:
    optimizer = SafeBayesianOptimizer(_config())
    optimizer.tell(_observation(optimizer.ask(), 50., **overrides))
    assert optimizer.status().observation_count == 0


def test_bad_measurement_breaks_confirmation_streak() -> None:
    optimizer = SafeBayesianOptimizer(_config())
    optimizer.tell(_observation(optimizer.ask(), 50.))
    candidate = optimizer.ask()
    optimizer.tell(_observation(candidate, 50., measurement_valid=False))
    assert optimizer.status().confirmation_count == 0
    optimizer.tell(_observation(optimizer.ask(), 50.))
    assert optimizer.status().confirmation_count == 1
    assert not optimizer.status().completed


@pytest.mark.parametrize('settings', [
    {'diameter_absolute_tolerance_um': 0.}, {'diameter_absolute_tolerance_um': float('nan')},
    {'maximum_diameter_cv_percent': 0.}, {'maximum_invalid_fraction': 1.},
    {'maximum_invalid_fraction': -.1}, {'confirmation_count': 1},
])
def test_invalid_hard_gate_configuration_rejected(settings) -> None:
    with pytest.raises(ValueError):
        _config(**settings)

@pytest.mark.parametrize('sem,systematic,accepted', [(.1,0.,True),(.4,0.,False),(.1,.8,False),(None,0.,False)])
def test_uncertainty_must_fit_inside_target_band(sem,systematic,accepted):
    opt=SafeBayesianOptimizer(_config(measurement_uncertainty_um=systematic))
    opt.tell(_observation(opt.ask(),50.,diameter_standard_error_um=sem))
    assert bool(opt.status().confirmation_count) is accepted
    assert opt.status().confirmation_interval_um is None if sem is None else opt.status().confirmation_interval_um is not None


def test_wrong_flow_observation_does_not_train_or_confirm():
    optimizer=SafeBayesianOptimizer(_config(),initial_point=(50.,20.))
    c=optimizer.ask()
    optimizer.tell(_observation(c,50.,q1=60.))
    assert optimizer.status().observation_count==0
    assert optimizer.status().confirmation_count==0
    assert 'flows do not match' in optimizer.status().reason


def test_small_readback_jitter_repeats_commanded_point_and_preserves_readback():
    optimizer=SafeBayesianOptimizer(_config(confirmation_count=3),initial_point=(50.,20.))
    for actual_q1 in [50.1,49.9,50.05]:
        c=optimizer.ask()
        assert (c.q1,c.q2)==(50.,20.)
        optimizer.tell(_observation(c,50.,q1=actual_q1))
    point=optimizer.status().confirmed_operating_point
    assert optimizer.status().completed and point.q1==50.
    assert point.verified_q1==50.1
