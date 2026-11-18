from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

from backend.pid_control.model_library.change_detection import BayesianChangeDetector
from backend.pid_control.model_library.learning_policy import (
    PrivateReuseCache, ReuseIdentity, gated_calibration, learning_permission, state_learning_weights,
)
from backend.pid_control.model_library.offline_control import (
    ORIGIN, MeasuredWindow, ScenarioMPC, TwoLagPlant, declared_cases, initial_surrogates, simulate_probe,
)
from backend.pid_control.model_library.reuse_benchmark import (
    DemandSettings, assess_demand, collect_on_demand, reuse_protocol, run_reuse_benchmark,
    run_workload, task_context, workload_summary,
)
from tools.benchmark_private_reuse import main


def curve(node=(64., 22.), index=0):
    return simulate_probe(declared_cases()[0], 314, index, node)


def identity():
    return ReuseIdentity("chip1", "setup1", "batch1", "domain1", (1.5, 50., 50.))


def test_bayesian_change_recursion_detects_sustained_shift_without_stable_alarms():
    detector = BayesianChangeDetector()
    assert not any(detector.observe(z, 1.) for z in [0.1, -.1] * 30)
    alarms = [detector.observe(z, 1.) for z in [6.] * 10]
    assert alarms[1] and sum(alarms) == 1
    assert detector.evidence["method"] == "pruned_bayesian_change_point"
    assert not detector.evidence["confidence_calibrated"]


def test_isolated_spike_does_not_pass_persistence_gate():
    detector = BayesianChangeDetector()
    assert not any(detector.observe(z, 1.) for z in [0.] * 30 + [20.] + [0.] * 20)


def test_missing_slots_do_not_add_labels_or_force_numeric_failure():
    detector = BayesianChangeDetector(maximum_hypotheses=4)
    for i in range(40):
        detector.observe((-1.) ** i, 1.)
    before = detector.observations
    for _ in range(2000):
        detector.observe(0., 1., missing=True)
    assert detector.observations == before
    detector.observe(2., 1.)
    assert len(detector.run_lengths) <= 4
    assert np.isfinite(detector.log_weights).all()
    assert np.exp(detector.log_weights).sum() == pytest.approx(1.)


@pytest.mark.parametrize("args", [(float("nan"), 1.), (0., 0.), (1., float("inf"))])
def test_bad_detector_observation_does_not_mutate_state(args):
    detector = BayesianChangeDetector()
    before = detector.evidence
    with pytest.raises(ValueError):
        detector.observe(*args)
    assert detector.evidence == before


def test_detector_prefix_is_causal():
    first, second = BayesianChangeDetector(), BayesianChangeDetector()
    for z in [0., .1, .2, -.1, 0., 3., 4.]:
        assert first.observe(z, 1.) == second.observe(z, 1.)
        np.testing.assert_array_equal(first.log_weights, second.log_weights)
    second.observe(-20., 1.)
    assert first.observations == 7


def test_one_direction_cannot_unlock_two_gains_regardless_of_frame_count():
    one = curve()
    permission = learning_permission([one])
    assert permission["mode"] == "amplitude" and not permission["allow_independent_gains"]
    many = dict(one, times_s=list(range(1, 101)), log_lengths=[.1] * 100)
    assert learning_permission([many])["mode"] == "amplitude"


def test_independent_directions_unlock_gains_but_freeze_curvature_and_dynamics():
    bank, permission = gated_calibration([curve(), curve((60., 24.), 1)])
    assert permission["mode"] == "linear_gains" and not permission["allow_curvature"]
    for model, prior in zip(bank, initial_surrogates()):
        assert model.coefficients[2:] == prior.coefficients[2:]
        assert model.tau_s == prior.tau_s and model.delay_s == prior.delay_s
    assert len(permission["posterior_evidence"][0]["mean"]) == 2


def test_full_input_evidence_unlocks_curvature_without_control_qualification():
    nodes = [(54., 20.), (55., 24.), (60., 25.), (64., 24.), (66., 20.), (58., 23.)]
    bank, permission = gated_calibration([curve(q, i) for i, q in enumerate(nodes)])
    assert permission["allow_curvature"] and not permission["control_authorized"]
    assert len(permission["posterior_evidence"][0]["mean"]) == 5
    assert bank != initial_surrogates()


def test_duplicate_source_is_not_new_evidence_and_missing_labels_have_no_rank():
    one = curve()
    with pytest.raises(ValueError, match="duplicate"):
        learning_permission([one, one.copy()])
    assert learning_permission([dict(one, log_lengths=[None] * 4)])["mode"] == "state_only"


@pytest.mark.parametrize("flag", ["measurement_valid", "measurement_domain_matches", "input_history_known"])
def test_untrusted_measurement_evidence_rejected(flag):
    permission = learning_permission([curve()], **{flag: False})
    assert permission["mode"] == "rejected" and not permission["allow_amplitude"]


def test_pending_response_allocates_transient_instead_of_learning_static_bias():
    settled = state_learning_weights(0., .25)
    pending = state_learning_weights(5., .25)
    assert settled["bias"] == 1. and settled["transient"] == 0.
    assert pending["bias"] < .01 and pending["bias"] + pending["transient"] == pytest.approx(1.)
    assert state_learning_weights(1., .25, valid=False)["bias"] == 0.


def test_missing_window_decays_transient_but_does_not_train_bias():
    controller = ScenarioMPC(initial_surrogates(), mode="expected", learning_gates=True, change_detector="bocpd")
    controller.transient[:] = 2.
    controller.commit(60., ORIGIN)
    controller.observe(MeasuredWindow(60., 70., None))
    assert np.all(controller.transient < 2.) and not np.any(controller.bias)
    assert controller.last_state_allocation["bias"] == controller.last_state_allocation["transient"] == 0.
    assert controller.detector.observations == 0


def test_cache_does_not_accept_forged_excitation_permissions():
    cache = PrivateReuseCache()
    assert not cache.put(identity(), initial_surrogates(), [curve()], {"allow_independent_gains": True})
    assert cache.get(identity()) is None


def test_cache_partial_history_is_retained_and_context_must_match():
    cache = PrivateReuseCache()
    one = curve()
    assert cache.record_curves(identity(), [one]) and cache.get(identity()) is None
    recovered = cache.get_curves(identity())
    recovered[0]["q_after"][0] = 55.
    assert cache.get_curves(identity())[0]["q_after"][0] == 64.
    curves = cache.get_curves(identity()) + [curve((60., 24.), 1)]
    bank, permission = gated_calibration(curves)
    assert cache.put(identity(), bank, curves, permission)
    assert cache.get(identity())["bank"] == bank
    for change in [dict(fluid_batch="batch2"), dict(setup_id="setup2"), dict(geometry=(1.6, 50., 50.)),
                   dict(chip_id="chip2"), dict(measurement_domain="other")]:
        assert cache.get(replace(identity(), **change)) is None
    assert "transient" not in cache.get(identity()) and "bias" not in cache.get(identity())


def test_unknown_identity_and_bounded_eviction():
    cache = PrivateReuseCache(capacity=1)
    assert not cache.record_curves(replace(identity(), chip_id=" unknown "), [curve()])
    cache.record_curves(identity(), [curve()])
    cache.record_curves(replace(identity(), chip_id="second"), [curve()])
    assert cache.get_curves(identity()) == []
    assert identity().key == replace(identity(), geometry=(1.5, 50, 50)).key


def test_demand_can_skip_near_baseline_without_claiming_model_validation():
    check = assess_demand(initial_surrogates(), learning_permission([]), measured_baseline_um=75., targets=(75.2, 74.8))
    assert not check["need_probe"] and not check["calibration_sufficient"]


def test_insufficient_budget_remains_unresolved_not_qualified():
    result = collect_on_demand(declared_cases()[0], 314, 0, [], remaining_compatible_tasks=1,
                               measured_baseline_um=75., targets=(77., 73.))
    assert result["stop_reason"] == "diagnostic_budget_cap_unresolved"
    assert result["new_curves"] == [] and not result["control_authorized"]
    assert not result["permission"]["allow_independent_gains"]


def test_demand_uses_measurements_only_and_honors_budget(monkeypatch):
    def forbidden(*args):
        raise AssertionError("hidden equilibrium cannot inform acquisition")
    monkeypatch.setattr(TwoLagPlant, "scoring_equilibrium", forbidden)
    result = collect_on_demand(declared_cases()[0], 314, 0, [], remaining_compatible_tasks=10,
                               measured_baseline_um=75., targets=(77., 73.))
    assert 1 <= len(result["curves"]) <= 8
    assert result["diagnostic_cost_ul"] <= 1000.
    assert len({c["source_id"] for c in result["curves"]}) == len(result["curves"])


def test_declared_batch_change_cannot_reuse_previous_context():
    first, world1 = task_context(declared_cases()[0], 314, 9)
    second, world2 = task_context(declared_cases()[0], 314, 10)
    assert first.key != second.key and world1.q1_gain != world2.q1_gain


def test_fixed_private_cache_reuses_parameters_without_repeating_probes():
    run = run_workload(declared_cases()[0], 314, "fixed4_reuse_gated", 2, duration_s=180)
    assert [t["new_probes"] for t in run["tasks"]] == [4, 0]
    assert run["tasks"][1]["cache_hit"]
    assert run["tasks"][0]["bank"] == run["tasks"][1]["bank"]


def test_demand_global_budget_survives_repeated_tasks():
    run = run_workload(declared_cases()[0], 314, "demand_reuse_gated", 5, duration_s=180)
    assert sum(t["diagnostic_volume_ul"] for t in run["tasks"]) <= 500.
    assert sum(t["new_probes"] for t in run["tasks"]) > 0


def test_workload_baseline_skip_and_cost_accounting():
    run = run_workload(declared_cases()[0], 314, "demand_reuse_gated", 1, duration_s=180)
    score = workload_summary(run)
    task = run["tasks"][0]
    assert task["new_probes"] == 0 and score["constraint_violations"] == 0
    assert score["total_declared_volume_ul"] == pytest.approx(
        task["diagnostic_volume_ul"] + sum(task["metrics"]["control_requested_volume_ul"]) + sum(ORIGIN))
    assert not run["control_authorized"]
    json.dumps(run, allow_nan=False)


def test_frozen_protocol_detects_modification():
    protocol = reuse_protocol(seeds=(314,), counts=(1,), duration_s=180)
    assert protocol == json.loads(json.dumps(protocol))
    protocol["context_change_task"] = 3
    with pytest.raises(ValueError, match="modified"):
        run_reuse_benchmark(protocol)


@pytest.mark.parametrize("change", [dict(counts=(0,)), dict(seeds=(1, 1)), dict(duration_s=181)])
def test_invalid_workload_protocol_rejected(change):
    with pytest.raises(ValueError):
        reuse_protocol(**change)


def test_synthetic_cli_freezes_code_and_never_opens_devices(tmp_path, monkeypatch):
    import serial
    import cv2
    def forbidden(*args, **kwargs):
        raise AssertionError("offline tool cannot open devices")
    monkeypatch.setattr(serial, "Serial", forbidden)
    monkeypatch.setattr(cv2, "VideoCapture", forbidden)
    output = tmp_path / "run"
    assert main(["--output", str(output), "--seeds", "314", "--counts", "1", "--duration-s", "180"]) == 0
    completion = json.loads((output / "completion.json").read_text())
    assert completion["episode_runs"] == 30 and not completion["hardware_requested"]
    assert (output / "frozen_source/tools/benchmark_private_reuse.py").is_file()
    with pytest.raises(FileExistsError):
        main(["--output", str(output), "--counts", "1"])


def test_demand_settings_are_bounded():
    with pytest.raises(ValueError):
        DemandSettings(maximum_probes=100)
