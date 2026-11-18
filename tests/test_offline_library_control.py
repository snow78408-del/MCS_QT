from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

from backend.pid_control.model_library.offline_benchmark import simulation_protocol, run_simulation_benchmark
from backend.pid_control.model_library.offline_control import (
    DOMAIN, ORIGIN, MeasuredWindow, ScenarioMPC, SimulationCase, Surrogate, TwoLagPlant,
    calibrated_bank, collect_probes, declared_cases, diameters_from_log_length,
    initial_surrogates, select_probe, simulate_controller, synthetic_anchor,
)
from backend.pid_control.model_library.online_learning import CoefficientPosterior
from tools.benchmark_library_architecture import read_shared_records, main
from test_model_library import seeded_library


def test_vector_geometry_uses_existing_end_and_area_conventions():
    anchor = synthetic_anchor()
    values = np.array([-.1, 0., .1])
    expected = [anchor.diameter(anchor.length_px * np.exp(v)) for v in values]
    np.testing.assert_allclose(diameters_from_log_length(values, anchor), expected, atol=1e-12)


def test_world_parameters_stay_fixed_across_independent_probe_noise_seeds():
    case = declared_cases()[0]
    first = TwoLagPlant(case, 20, noise_seed=1)
    second = TwoLagPlant(case, 20, noise_seed=2)
    assert first.scoring_equilibrium((64., 23.)) == second.scoring_equilibrium((64., 23.))
    first.commit((64., 23.))
    second.commit((64., 23.))
    a, b = first.advance(), second.advance()
    assert a.true_mean_um == b.true_mean_um and a.mean_um != b.mean_um
    assert not hasattr(a.controller_view(), "true_mean_um")


def test_independent_plant_responds_differently_from_surrogate_and_obeys_virtual_clock():
    plant = TwoLagPlant(declared_cases()[0], 1)
    plant.commit((66., 22.))
    observation = plant.advance(30)
    model = ScenarioMPC(initial_surrogates(), mode="single")
    assert observation.end_s == 30.
    assert observation.true_mean_um != pytest.approx(75., abs=1e-3)
    assert model.last_observation_end == 60.
    with pytest.raises(ValueError):
        plant.commit((50., 20.))  # Request exceeds the six-unit transaction bound.


def test_worst_case_mpc_retains_opposite_experts_instead_of_averaging_them_away():
    positive = Surrogate((.5, -.25, 0., 0., 0.), 10., 0., 0.)
    negative = Surrogate((-.5, .25, 0., 0., 0.), 10., 0., 0.)
    robust = ScenarioMPC([positive, negative], mode="worst")
    single = ScenarioMPC([positive, negative], mode="single")
    robust_decision = robust.propose(60., 76.5)
    single_decision = single.propose(60., 76.5)
    np.testing.assert_allclose(robust_decision["flow"], ORIGIN)
    assert np.max(abs(np.asarray(single_decision["flow"]) - ORIGIN)) > .1
    assert len(robust_decision["predicted_scenarios_um"]) == 2


def test_controller_sees_only_fresh_measurements_and_missing_observation_holds():
    controller = ScenarioMPC(initial_surrogates(), mode="worst")
    controller.commit(60., ORIGIN)
    with pytest.raises(ValueError, match="commit"):
        controller.commit(60., ORIGIN)
    controller.observe(MeasuredWindow(60., 70., None))
    decision = controller.propose(70., 80.)
    assert decision["held_for_missing"] and decision["flow"] == list(ORIGIN)
    with pytest.raises(ValueError, match="fresh"):
        controller.observe(MeasuredWindow(60., 70., 75.))
    with pytest.raises(ValueError):
        controller.observe(TwoLagPlant(declared_cases()[0], 1).advance())


def test_probe_selection_is_bounded_and_has_no_access_to_oracle(monkeypatch):
    bank = initial_surrogates()
    posteriors = [CoefficientPosterior(m.coefficients) for m in bank]
    chosen = select_probe(bank, posteriors, [], "information")
    assert DOMAIN.contains(chosen) and np.max(abs(np.asarray(chosen) - ORIGIN)) <= DOMAIN.max_step
    def forbidden(*args):
        raise AssertionError("oracle must not be available during probe collection")
    monkeypatch.setattr(TwoLagPlant, "scoring_equilibrium", forbidden)
    curves = collect_probes(declared_cases()[0], 1, count=2)
    assert len(curves) == 2 and curves[0]["q_after"] == list(chosen)


def test_probe_budget_prefix_is_causal_and_does_not_depend_on_future_budget():
    case = declared_cases()[0]
    short = collect_probes(case, 1, count=2)
    long = collect_probes(case, 1, count=4)
    assert long[:2] == short
    bank, posteriors = calibrated_bank(short, "bayesian")
    assert len(bank) == 3 and posteriors[0].updates == 8
    assert not posteriors[0].evidence["confidence_calibrated"]


def test_scalar_or_uncalibrated_bank_does_not_claim_bayesian_update_evidence():
    curves = collect_probes(declared_cases()[0], 1, count=1)
    for method in ("none", "scalar"):
        bank, evidence = calibrated_bank(curves, method)
        assert all(p.updates == 0 for p in evidence)
        if method == "none":
            assert bank == initial_surrogates()


def test_simulation_is_repeatable_with_independent_clock_and_constraints():
    case = declared_cases()[-1]
    first = simulate_controller(case, 1, initial_surrogates(), mode="worst", duration_s=180)
    second = simulate_controller(case, 1, initial_surrogates(), mode="worst", duration_s=180)
    assert first["metrics"]["constraint_violations"] == 0
    assert first["metrics"]["missing_windows"] == 2
    assert [r["flow"] for r in first["trace"]] == [r["flow"] for r in second["trace"]]
    assert [r["observation"] for r in first["trace"]] == [r["observation"] for r in second["trace"]]
    for row in first["trace"]:
        if row["decision_at_s"] in (140., 150.):
            assert row["decision"]["held_for_missing"]
    json.dumps(first, allow_nan=False)


def test_protocol_roundtrips_and_modified_objectives_are_rejected():
    protocol = simulation_protocol(seeds=(1,), cases=[declared_cases()[0]], duration_s=180)
    assert json.loads(json.dumps(protocol)) == protocol
    protocol["control_probe_budget"] = 1
    with pytest.raises(ValueError, match="fixed benchmark"):
        run_simulation_benchmark(protocol)


def test_protocol_defines_structural_verification_cases_before_results():
    protocol = simulation_protocol()
    verification = {r["name"] for r in protocol["cases"] if r["split"] == "verification"}
    assert verification == {"hysteresis", "positive_restart", "response_switch_dropout"}
    assert not protocol["verification_is_blind"] and not protocol["hardware_requested"]


def test_readonly_library_access_does_not_change_database(tmp_path):
    import hashlib
    library, _ = seeded_library(tmp_path)
    before = hashlib.sha256(library.path.read_bytes()).hexdigest()
    assert len(read_shared_records(library.path)) == 3
    assert hashlib.sha256(library.path.read_bytes()).hexdigest() == before
    missing = tmp_path / "missing.sqlite3"
    with pytest.raises(FileNotFoundError):
        read_shared_records(missing)
    assert not missing.exists()


def test_cli_replay_saves_protocol_and_never_calls_hardware(tmp_path, monkeypatch):
    import serial
    import cv2
    def forbidden(*args, **kwargs):
        raise AssertionError("offline benchmark cannot open devices")
    monkeypatch.setattr(serial, "Serial", forbidden)
    monkeypatch.setattr(cv2, "VideoCapture", forbidden)
    library, _ = seeded_library(tmp_path)
    # The source session IDs intentionally lack dates: rejection must propagate,
    # leaving a frozen protocol rather than creating a false success artifact.
    output = tmp_path / "failed"
    with pytest.raises(ValueError, match="YYYYMMDD"):
        main(["--database", str(library.path), "--output", str(output), "--section", "replay"])
    assert (output / "protocol.json").is_file()
    assert not (output / "completion.json").exists()


@pytest.mark.parametrize("change", [dict(tau_first_s=(0., 10.)), dict(transport_delay_s=-1.),
                                    dict(q1_gain=float("nan")), dict(split="blind-real-chip"),
                                    dict(missing_period_ends_s=(13,))])
def test_invalid_synthetic_case_is_rejected(change):
    with pytest.raises(ValueError):
        replace(SimulationCase("test", "development"), **change)


@pytest.mark.parametrize("change", [dict(tau_s=0.), dict(delay_s=-1.), dict(restart_tau_s=0.),
                                    dict(coefficients=(1., 2.))])
def test_invalid_surrogate_cannot_generate_invalid_forecasts(change):
    with pytest.raises(ValueError):
        replace(initial_surrogates()[0], **change)
