from __future__ import annotations

from dataclasses import asdict, replace
import json

import numpy as np
import pytest

from backend.pid_control.model_library.active_design import (
    DesignSettings, assimilate_curves, collect_neural_probe, select_dual_probe,
)
from backend.pid_control.model_library.change_benchmark import detection_protocol, evaluate_change_detection
from backend.pid_control.model_library.integrated_benchmark import integrated_protocol, run_integrated_workload
from backend.pid_control.model_library.learning_policy import ReuseIdentity
from backend.pid_control.model_library.models import canonical
from backend.pid_control.model_library.multistage_mpc import MultistageMPC, TreeSettings, symbolic_features
from backend.pid_control.model_library.neural_prior import GaussianBelief, MetaSettings, NeuralPrior, train_neural_prior
from backend.pid_control.model_library.neural_private import NeuralPrivateLibrary
from backend.pid_control.model_library.offline_control import DOMAIN, ORIGIN, MeasuredWindow, ScenarioMPC, TwoLagPlant, declared_cases, initial_surrogates
from backend.pid_control.model_library.offline_environment import OfflineDropletEnv, run_episode
from backend.pid_control.model_library.physical_features import PhysicalContext, context_similarity
from backend.pid_control.model_library.research_tasks import (
    assert_task_holdout, evaluate_meta_adaptation, read_task_manifest, synthetic_context, synthetic_meta_tasks,
)


@pytest.fixture(scope="module")
def trained():
    torch = pytest.importorskip("torch")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    tasks, _ = synthetic_meta_tasks(1011, 4, prefix="unit-training", samples=12)
    model, log = train_neural_prior(tasks, MetaSettings(iterations=5))
    yield model, tasks, log
    torch.set_num_threads(previous)


def test_physical_units_match_si_formula_and_require_phase_channel():
    values = dict(width_um=50., depth_um=40., orifice_um=25., continuous_viscosity_pa_s=.002,
                  dispersed_viscosity_pa_s=.001, interfacial_tension_n_m=.02,
                  continuous_density_kg_m3=1000., continuous_channel=1)
    context = PhysicalContext("measurement", **values, sources={k: "measured-source" for k in values})
    d = context.describe((60., 22.))
    velocity = 60e-9 / 60 / (50e-6 * 40e-6)
    assert d["continuous_velocity_m_s"] == pytest.approx(velocity)
    assert d["capillary_number"] == pytest.approx(.002 * velocity / .02)
    assert d["viscosity_ratio"] == .5
    no_channel = replace(context, continuous_channel=None)
    assert no_channel.describe((60., 22.))["capillary_number"] is None


def test_missing_physics_is_a_mask_not_imputed_measurement():
    context = PhysicalContext("domain")
    x = context.encode((60., 22.))
    assert len(x) == 20 and not np.any(x[2:10]) and not np.any(x[12:20])
    assert context.describe((60., 22.))["reynolds_number"] is None
    result = context_similarity(context, context, ORIGIN)
    assert result["distance"] is None and result["common_physical_features"] == 0


@pytest.mark.parametrize("change", [dict(width_um=50.), dict(continuous_channel=3), dict(depth_um=-1.),
                                    dict(depth_um=float("nan")), dict(sources={"unrecognized": "source"})])
def test_invalid_or_unsourced_physics_rejected(change):
    with pytest.raises(ValueError):
        PhysicalContext("domain", **change)


def test_measurement_domain_and_phase_identity_prevent_matching():
    c = synthetic_context(1)
    assert not context_similarity(c, replace(c, measurement_domain="other"), ORIGIN)["compatible"]
    assert not context_similarity(c, replace(c, continuous_channel=2), ORIGIN)["compatible"]
    assert context_similarity(c, c, ORIGIN)["distance"] == 0.


def test_training_really_updates_neural_features_and_prior(trained):
    model, tasks, log = trained
    assert log["meta_training"] and not log["fixed_features"]
    assert len(log["loss"]) == 5 and np.isfinite(log["loss"]).all()
    initialized, _ = train_neural_prior(tasks, MetaSettings(iterations=1))
    assert not np.allclose(model.w1, initialized.w1)
    assert not np.allclose(model.mean, initialized.mean)
    assert not np.allclose(model.covariance, initialized.covariance)
    np.linalg.cholesky(model.covariance)
    assert model.payload["training_data_hash"]


def test_meta_training_is_repeatable_without_mutating_global_rng(trained):
    import torch
    model, tasks, _ = trained
    before = torch.get_rng_state().clone()
    again, _ = train_neural_prior(tasks, MetaSettings(iterations=5))
    assert torch.equal(before, torch.get_rng_state())
    assert again.fingerprint == model.fingerprint


def test_neural_save_load_and_numpy_inference(trained, tmp_path):
    model, _, _ = trained
    path = tmp_path / "prior.json"
    model.save(path)
    loaded = NeuralPrior.load(path)
    np.testing.assert_array_equal(model.at(synthetic_context(1), (64., 24.)), loaded.at(synthetic_context(1), (64., 24.)))
    assert model.fingerprint == loaded.fingerprint
    with pytest.raises(FileExistsError):
        model.save(path)


def test_reference_prediction_is_zero_for_each_physical_context(trained):
    model, _, _ = trained
    for seed in (1, 2, 1000):
        np.testing.assert_allclose(model.at(synthetic_context(seed), ORIGIN), 0., atol=1e-14)
    with pytest.raises(ValueError, match="measurement domain"):
        model.at(replace(synthetic_context(1), measurement_domain="wrong"), ORIGIN)


def test_symbolic_and_numpy_neural_features_match(trained):
    ca = pytest.importorskip("casadi")
    model, _, _ = trained
    for context in (synthetic_context(1), PhysicalContext("synthetic-offline-v1", width_um=50., depth_um=50.,
                   sources={"width_um": "source", "depth_um": "source"})):
        flow = ca.SX.sym("q", 2)
        fn = ca.Function("neural_features", [flow], [symbolic_features(model, context, flow)])
        for q in ((54., 20.), ORIGIN, (66., 24.)):
            np.testing.assert_allclose(np.asarray(fn(q)).ravel(), model.at(context, q), atol=1e-13)


def test_without_physics_is_independent_of_condition_values(trained):
    _, tasks, _ = trained
    model, _ = train_neural_prior(tasks, MetaSettings(iterations=2), include_physics=False)
    np.testing.assert_array_equal(model.at(synthetic_context(1), (66., 24.)), model.at(synthetic_context(2), (66., 24.)))


def test_gaussian_update_matches_batch_linear_algebra():
    belief = GaussianBelief([.1, -.1], [[1., .2], [.2, 2.]], .01)
    initial = belief.covariance.copy()
    mean = belief.mean.copy()
    x = np.array([[1., 0.], [0., 1.], [1., 1.]])
    y = np.array([.2, -.2, .02])
    for a, b in zip(x, y):
        belief.observe(a, b)
    covariance = np.linalg.inv(np.linalg.inv(initial) + x.T @ x / .01)
    expected = covariance @ (np.linalg.solve(initial, mean) + x.T @ y / .01)
    np.testing.assert_allclose(belief.mean, expected, atol=1e-12)
    np.testing.assert_allclose(belief.covariance, covariance, atol=1e-12)


@pytest.mark.parametrize("weight", [0., -1., 2., float("nan")])
def test_bad_observation_does_not_mutate_belief(weight):
    belief = GaussianBelief([0.], [[1.]], .01)
    before = belief.evidence
    with pytest.raises(ValueError):
        belief.observe([1.], .1, weight=weight)
    assert belief.evidence == before


def test_task_and_source_holdout_checks(trained):
    model, training, _ = trained
    testing, _ = synthetic_meta_tasks(17, 2, prefix="unit-test", samples=12)
    assert_task_holdout(training, testing)
    evaluation = evaluate_meta_adaptation(model, training, testing)
    assert len(evaluation["rows"]) == 10
    leaked = replace(testing[0], chip_id=training[0].chip_id)
    with pytest.raises(ValueError, match="leaks"):
        assert_task_holdout(training, [leaked])
    with pytest.raises(ValueError, match="share"):
        train_neural_prior(training + [replace(testing[0], sample_ids=training[0].sample_ids)], MetaSettings(iterations=1))


def test_unregistered_real_task_and_unknown_chip_rejected(trained):
    _, training, _ = trained
    for change in (dict(source_kind="registered_experimental"), dict(chip_id="unknown"), dict(measurement_valid=False)):
        with pytest.raises(ValueError):
            replace(training[0], **change)
    with pytest.raises(ValueError, match="three"):
        train_neural_prior(training[:2], MetaSettings(iterations=1))


def manifest(training):
    context = synthetic_context(12)
    rows = []
    for task in training:
        rows.append(dict(task_id=task.task_id, chip_id=task.chip_id, physical_context=asdict(context),
                         post_replacement_registered=True, measurement_valid=True,
                         pump_status="verified_post_replacement", admission_evidence="synthetic test fixture, no real provenance claim",
                         samples=[dict(flow_ul_min=[60.+(i % 3), 22.], log_length_ratio=float(y),
                                       source_id=source, session_id=source, source="synthetic test fixture", source_sha256="a" * 64,
                                       quality_accepted=True, role="adaptation") for i, (y, source) in enumerate(zip(task.labels, task.sample_ids))]))
    return dict(schema="registered-neural-tasks-v1", reference_flow_ul_min=list(ORIGIN), output="log_length_ratio", tasks=rows)


def test_registered_manifest_requires_independent_sessions_and_reference(trained, tmp_path):
    _, tasks, _ = trained
    payload = manifest(tasks)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    admitted = read_task_manifest(path)
    assert all(t.source_kind == "registered_experimental" for t in admitted)
    payload["tasks"][0]["samples"][1]["session_id"] = payload["tasks"][0]["samples"][0]["session_id"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="session"):
        read_task_manifest(path)
    payload["reference_flow_ul_min"] = [1., 2.]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="reference"):
        read_task_manifest(path)


def test_diagnostic_sampling_density_has_fixed_information(trained):
    model, _, _ = trained
    context = synthetic_context(1)
    curve = collect_neural_probe(declared_cases()[0], 1, 0, (54., 22.), context)
    belief = model.belief()
    assimilate_curves(model, belief, context, [curve])
    assert belief.information_weight == 1.
    before = belief.evidence
    with pytest.raises(ValueError, match="duplicate"):
        assimilate_curves(model, belief, context, [curve, curve])
    assert belief.evidence == before


def test_dual_probe_budgets_and_no_truth_access(trained, monkeypatch):
    model, _, _ = trained
    context = synthetic_context(1)
    def forbidden(*args):
        raise AssertionError("latent equilibrium cannot inform experiment design")
    monkeypatch.setattr(TwoLagPlant, "scoring_equilibrium", forbidden)
    zero = select_dual_probe(model, model.belief(), context, target_um=77., used=[], remaining_liquid_ul=0., remaining_time_s=1000.)
    assert zero["flow"] is None and zero["reason"] == "budget_or_count_exhausted"
    result = select_dual_probe(model, model.belief(), context, target_um=77., used=[], remaining_liquid_ul=1000., remaining_time_s=720.)
    assert result["future_reoptimization"] and result["branch_observation_count"] == 3
    assert all(c["diagnostic_volume_ul"] <= 1000. for c in result["candidates"])
    assert not result["control_authorized"]


def test_dual_objective_contains_liquid_time_and_tracking_cost(trained):
    model, _, _ = trained
    result = select_dual_probe(model, model.belief(), synthetic_context(1), target_um=77., used=[],
                               remaining_liquid_ul=1000., remaining_time_s=720., settings=DesignSettings(horizon_tasks=2))
    row = result["candidates"][0]
    assert row["objective"] == pytest.approx(row["diagnostic_tracking_cost"] + 2 * row["future_expected_loss"]
                                            + .001 * row["diagnostic_volume_ul"] + .0005 * 180.)


def test_dual_design_can_choose_exploration_when_future_uncertainty_is_costly(trained):
    model, _, _ = trained
    belief = model.belief()
    belief.covariance *= 25.
    decision = select_dual_probe(model, belief, synthetic_context(1), target_um=77., used=[],
        remaining_liquid_ul=1000., remaining_time_s=720.,
        settings=DesignSettings(liquid_weight=0., time_weight=0., risk_weight=2., horizon_tasks=20))
    assert decision["flow"] is not None and decision["reason"] == "expected_control_value"
    assert decision["selected"]["objective"] < decision["no_diagnostic_objective"]


def test_episodic_environment_hides_truth_and_requires_reset():
    env = OfflineDropletEnv(declared_cases()[-1], 22, duration_s=180)
    with pytest.raises(ValueError):
        env.step(ORIGIN)
    baseline, info = env.reset()
    assert isinstance(baseline, MeasuredWindow) and not hasattr(baseline, "true_mean_um")
    with pytest.raises(ValueError, match="cannot"):
        env.scoring_trace()
    controller = ScenarioMPC(initial_surrogates(), mode="single", baseline_um=baseline.mean_um)
    run = run_episode(env, controller)
    assert run["metrics"]["missing_windows"] == 2
    assert run["metrics"]["constraint_violations"] == 0 and not run["control_authorized"]
    assert env.scoring_trace()[0]["observation"]["true_mean_um"]
    with pytest.raises(ValueError):
        env.step(ORIGIN)


def test_detection_scoring_has_actual_event_labels_and_repeatability():
    first = evaluate_change_detection(detection_protocol((1, 2)))
    assert first == evaluate_change_detection(detection_protocol((1, 2)))
    assert len(first["rows"]) == 28
    for method in ("cusum", "bocpd"):
        stable = first["summary"][f"stable_iid/{method}"]
        assert stable["labelled_events"] == 0 and stable["detection_rate"] is None
        assert first["summary"][f"mean_shift/{method}"]["labelled_events"] == 2
    assert not first["fault_diagnosis_validated"]


def identity(context):
    return ReuseIdentity("chip1", "setup1", "fluid1", context.measurement_domain, (1.5, context.width_um, context.depth_um))


def test_private_snapshot_roundtrip_and_identity_isolation(trained, tmp_path):
    model, _, _ = trained
    context = synthetic_context(1)
    library = NeuralPrivateLibrary()
    belief = model.belief()
    curve = collect_neural_probe(declared_cases()[0], 1, 0, (54., 22.), context)
    assimilate_curves(model, belief, context, [curve])
    snapshot = library.remember(identity(context), context, model, belief, [curve], measured_history=[], changes=[])
    library.export(tmp_path)
    loaded = NeuralPrivateLibrary()
    loaded.import_snapshot(tmp_path / (snapshot["version"] + ".json"), identity(context), context, model)
    restored, curves = loaded.restore(identity(context), context, model)
    assert restored.evidence == belief.evidence and curves == [curve]
    curves[0]["q_after"][0] = 60.
    assert loaded.restore(identity(context), context, model)[1][0]["q_after"][0] == 54.
    assert loaded.restore(replace(identity(context), fluid_batch="other"), context, model) is None
    assert loaded.restore(identity(context), replace(context, width_um=context.width_um + 1), model) is None
    assert not snapshot["validated_for_control"] and "bias" not in snapshot and "transient" not in snapshot


def test_private_snapshot_tampering_and_latent_truth_rejected(trained, tmp_path):
    model, _, _ = trained
    context = synthetic_context(1)
    library = NeuralPrivateLibrary()
    with pytest.raises(ValueError, match="only measured"):
        library.remember(identity(context), context, model, model.belief(), [], measured_history=[dict(true_mean_um=75.)], changes=[])
    snapshot = library.remember(identity(context), context, model, model.belief(), [], measured_history=[], changes=[])
    snapshot["posterior"]["mean"][0] += 1.
    path = tmp_path / "tampered.json"
    path.write_text(canonical(snapshot), encoding="utf-8")
    with pytest.raises(ValueError, match="version mismatch"):
        library.import_snapshot(path, identity(context), context, model)


def test_private_change_invalidates_reuse_but_preserves_archive(trained):
    model, _, _ = trained
    context = synthetic_context(1)
    library = NeuralPrivateLibrary()
    library.remember(identity(context), context, model, model.belief(), [], measured_history=[], changes=[])
    library.remember(identity(context), context, model, model.belief(), [], measured_history=[],
                     changes=[dict(kind="unexplained_response_change", at_s=100.)])
    assert library.restore(identity(context), context, model) is None and len(library.snapshots) == 2


def test_actual_multistage_solver_nonanticipativity_and_missing_hold(trained):
    pytest.importorskip("do_mpc")
    model, _, _ = trained
    controller = MultistageMPC(model, synthetic_context(1), settings=TreeSettings(horizon=4))
    decision = controller.propose(60., 76.5)
    assert decision["solver_success"] and decision["leaf_scenarios"] == 9
    assert decision["root_action_spread"] < 1e-8 and DOMAIN.contains(decision["flow"])
    actions = np.asarray(decision["scenario_actions"])
    assert actions.shape == (2, 4, 9)
    for stage in range(1, 4):
        assert np.max(abs(actions[:, stage] - actions[:, stage - 1])) <= 6. + 1e-5
    controller.commit(60., decision["flow"])
    with pytest.raises(ValueError):
        controller.commit(60., decision["flow"])
    controller.observe(MeasuredWindow(60., 70., None))
    assert controller.propose(70., 80.)["held_for_missing"]
    assert controller.belief.updates == 0 and controller.last_state_allocation["bias"] == 0.
    with pytest.raises(ValueError):
        controller.observe(TwoLagPlant(declared_cases()[0], 1).advance())


def test_actual_nominal_solver_one_scenario_and_failure_is_recorded(trained, monkeypatch):
    pytest.importorskip("do_mpc")
    model, _, _ = trained
    controller = MultistageMPC(model, synthetic_context(1), settings=TreeSettings(horizon=4, robust_horizon=0))
    decision = controller.propose(60., 76.)
    assert decision["leaf_scenarios"] == 1 and decision["solver_success"]
    original = controller.mpc.make_step
    def fail(*args):
        result = original(*args)
        controller.mpc.solver_stats["success"] = False
        return result
    monkeypatch.setattr(controller.mpc, "make_step", fail)
    failure = controller.propose(60., 76.)
    assert not failure["solver_success"] and failure["flow"] == list(ORIGIN)
    assert controller.events[-1]["kind"] == "solver_failure_hold"
    def exception(*args):
        raise RuntimeError("declared synthetic native solver failure")
    monkeypatch.setattr(controller.mpc, "make_step", exception)
    failed = controller.propose(60., 76.)
    assert failed["flow"] == list(ORIGIN) and not failed["solver_success"]


@pytest.mark.parametrize("change", [dict(robust_horizon=3), dict(horizon=100), dict(tau_s=0.), dict(detector="unknown")])
def test_tree_settings_bounded(change):
    with pytest.raises(ValueError):
        TreeSettings(**change)


def test_integrated_protocol_freezes_ablations(trained):
    model, _, _ = trained
    protocol = integrated_protocol(seeds=(1,), tasks=1, duration_s=180, training_iterations=1)
    assert len(protocol["profiles"]) == 8 and len(protocol["cases"]) == 6
    assert not protocol["hardware_requested"] and not protocol["real_chip_ids_inferred"]
    protocol["diagnostic_liquid_budget_per_context_ul"] += 1
    with pytest.raises(ValueError, match="modified"):
        run_integrated_workload(declared_cases()[0], 1, "legacy_single", protocol,
                                 {"with_physics": model, "without_physics": model})


def test_detection_cli_freezes_sources_and_never_opens_hardware(tmp_path, monkeypatch):
    from importlib.metadata import PackageNotFoundError, version
    for package in ("torch", "casadi", "do-mpc"):
        try:
            version(package)
        except PackageNotFoundError:
            pytest.skip("integrated research CLI runtime inventory requires the optional research-library extra")
    import cv2
    import serial
    from tools.benchmark_six_directions import main
    def forbidden(*args, **kwargs):
        raise AssertionError("research must not open devices")
    monkeypatch.setattr(cv2, "VideoCapture", forbidden)
    monkeypatch.setattr(serial, "Serial", forbidden)
    output = tmp_path / "detection"
    main(["--section", "detection", "--output", str(output), "--database", str(tmp_path / "absent.sqlite3")])
    assert (output / "completion.json").is_file()
    assert (output / "frozen_source/backend/pid_control/model_library/multistage_mpc.py").is_file()
    assert not (tmp_path / "absent.sqlite3").exists()


def test_real_manifest_training_cli_separates_heldout_chips(trained, tmp_path):
    from tools.train_neural_library import main
    _, training, _ = trained
    testing, _ = synthetic_meta_tasks(31, 1, prefix="manifest-test", samples=12)
    train_path, test_path = tmp_path / "train.json", tmp_path / "test.json"
    train_path.write_text(json.dumps(manifest(training)), encoding="utf-8")
    test_path.write_text(json.dumps(manifest(testing)), encoding="utf-8")
    output = tmp_path / "trained"
    assert main(["--train-manifest", str(train_path), "--test-manifest", str(test_path),
                 "--output", str(output), "--iterations", "1"]) == 0
    saved = NeuralPrior.load(output / "neural_prior.json")
    assert saved.payload["training_source_kind"] == "registered_experimental"
    assert not saved.payload["control_authorized"]
