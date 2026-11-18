from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from backend.pid_control.model_library import (
    ChipContext, MatchPolicy, ModelLibrary, ResponseExperiment, ResponseModel, match_models, fit_model, suggest_probes,
)
from backend.pid_control.model_library.bridge import (
    create_private_controller, prepare_private_adapter, promote_private_model,
)
from backend.pid_control.model_library.learning import predict_lengths
from backend.pid_control.model_library.models import digest
from backend.pid_control.historical_adapter import MeasurementAnchor
from backend.pid_control.config import PIDConfig
from backend.vision.plug_geometry import plug_length_px_from_equivalent_diameter
from test_commissioning_mpc import measurement
from test_settled_response import window


CONDITIONS = dict(fluid="synthetic-test-fluid", geometry="test-50x50")
CONTEXT = ChipContext("new-test-chip", "test-axial-length-v1", CONDITIONS, (1.5, 50., 50.))
BASE = plug_length_px_from_equivalent_diameter(75., 50., 50.) / 1.5


def expert(coefficients=(-.4, .2), family="linear", **kwargs):
    return ResponseModel(
        family=family, measurement_domain=CONTEXT.measurement_domain, conditions=dict(CONDITIONS),
        quadratic=False, coefficients=coefficients, tau_s=30., delay_s=0.,
        support_points=((50., 20.), (70., 20.), (50., 25.), (70., 25.)),
        training_ids=("shared-a", "shared-b", "shared-c"),
        training_sessions=("shared-session-a", "shared-session-b", "shared-session-c"),
        training_chips=("old-test-chip",), excitation_vectors=((20., 0.), (20., 0.), (0., 5.)), **kwargs,
    )


def experiment(uid, after=(65., 22.), *, session=None, role="adaptation", chip=CONTEXT.chip_id,
               geometry=CONTEXT.geometry, scale=1., model=None, before=(60., 22.)):
    record = ResponseExperiment(
        uid, session or uid, chip, CONTEXT.measurement_domain, dict(CONDITIONS),
        "synthetic-unit-test-only", digest(uid), "verified_post_replacement", True, role,
        before, after, BASE, (5., 15., 30., 60., 120.), (BASE,) * 5,
        "synthetic test fixture, not experimental evidence",
    )
    values = predict_lengths(model or expert(), record, scale=scale, geometry=geometry)
    return replace(record, lengths_px=tuple(values))


def private_records():
    return [experiment("a", (65., 22.)), experiment("b", (60., 24.)),
            experiment("v", (62., 23.), role="validation")]


def seeded_library(tmp_path):
    library = ModelLibrary(tmp_path / "library.sqlite3")
    library.add_experiments([
        experiment("shared-a", (70., 20.), before=(50., 20.), session="shared-session-a", chip="old-test-chip"),
        experiment("shared-b", (70., 25.), before=(50., 25.), session="shared-session-b", chip="old-test-chip"),
        experiment("shared-c", (70., 25.), before=(70., 20.), session="shared-session-c", chip="old-test-chip"),
    ])
    library.add_model(expert())
    library.add_model(expert((.4, .2), family="opposite-q1"))
    key = library.create_private(CONTEXT)
    library.add_experiments(private_records(), context_key=key)
    return library, key


def test_private_matching_and_independent_validation_choose_correct_expert(tmp_path):
    library, key = seeded_library(tmp_path)
    report = match_models(library.models(), CONTEXT, library.experiments(key))
    assert report["status"] == "matched"
    assert report["selected"]["version"] == expert().version
    assert report["validation"]["passed"]
    assert report["selected"]["scale"] == pytest.approx(1., abs=1e-4)
    assert not report["control_authorized"] and not report["confidence_calibrated"]
    for ranked in report["ranking"]:
        for fold in ranked["folds"]:
            assert fold["session_id"] not in fold["calibration_ids"]
            assert "v" not in fold["calibration_ids"]
    assert library.context(key) == CONTEXT


def test_validation_never_changes_candidate_selection_or_local_parameters():
    records = private_records()
    original = match_models([expert(), expert((.4, .2), family="other")], CONTEXT, records)
    records[-1] = replace(records[-1], lengths_px=(BASE * 1.5,) * 5)
    changed = match_models([expert(), expert((.4, .2), family="other")], CONTEXT, records)
    assert changed["ranking"] == original["ranking"]
    assert changed["selected"] == original["selected"]
    assert not changed["validation"]["passed"]


def test_session_split_rejects_adjacent_windows_disguised_as_validation():
    records = private_records()
    records[-1] = replace(records[-1], session_id=records[0].session_id)
    with pytest.raises(ValueError, match="separate complete sessions"):
        match_models([expert()], CONTEXT, records)


def test_ambiguous_unknown_and_insufficient_results_do_not_force_a_class():
    records = private_records()
    assert match_models([expert(), expert(family="identical")], CONTEXT, records)["status"] == "ambiguous"
    assert match_models([expert((.4, .2))], CONTEXT, records,
                        MatchPolicy(maximum_log_rmse=.00001))["status"] == "unmatched"
    report = match_models([expert()], CONTEXT, [records[0]])
    assert report["status"] == "insufficient_data" and report["selected"] is None


def test_training_overlap_and_incompatible_measurements_are_rejected():
    records = private_records()
    contaminated = replace(expert(), training_ids=("a",))
    other_domain = replace(expert(), measurement_domain="another-definition")
    report = match_models([contaminated, other_domain], CONTEXT, records)
    assert not report["ranking"]
    assert {r["reason"] for r in report["rejected"]} == {
        "private_data_in_shared_training", "measurement_or_conditions_mismatch",
    }


def test_parent_training_cannot_leak_private_validation_into_a_promoted_expert():
    contaminated = replace(expert(), family="contaminated-parent", training_ids=("v",))
    child = replace(expert(), family="innocent-looking-child", parent_version=contaminated.version)
    report = match_models([contaminated, child], CONTEXT, private_records())
    assert not report["ranking"]
    assert all(r["reason"] == "private_data_in_shared_training" for r in report["rejected"])
    missing = match_models([child], CONTEXT, private_records())
    assert missing["rejected"][0]["reason"] == "missing_parent_lineage"


@pytest.mark.parametrize("change", [dict(pump_status="unknown"), dict(pump_status="pre_replacement"),
                                          dict(quality_accepted=False), dict(role="archive")])
def test_unverified_or_fault_data_is_archived_but_cannot_fit_or_adapt(tmp_path, change):
    library, key = seeded_library(tmp_path)
    bad = replace(experiment("bad"), **change)
    library.add_experiments([bad], context_key=key)
    assert bad in library.experiments(key)
    report = match_models(library.models(), CONTEXT, library.experiments(key))
    assert "bad" not in report["adaptation_ids"]
    assert report["excluded"][0]["record_id"] == "bad"
    with pytest.raises(ValueError, match="admitted adaptation"):
        fit_model([bad], quadratic=False, family="bad")


def test_constant_flow_does_not_identify_gains_and_geometry_does_not_invent_input_excitation():
    constant = experiment("constant", (60., 22.))
    with pytest.raises(ValueError, match="constant-flow"):
        fit_model([constant], quadratic=False, family="constant")
    rank_one = replace(expert(), excitation_vectors=((1., 0.),))
    # Both endpoints are in the box, but this feature direction was never identified.
    assert not rank_one.supports_change((60., 22.), (60., 24.))
    triangle = replace(expert(), support_points=((50., 20.), (70., 20.), (70., 25.)))
    assert not triangle.supports_change((60., 22.), (50., 25.))


def test_small_data_calibration_learns_shared_gain_scale_without_changing_prior():
    model = expert()
    records = [experiment("a", (65., 22.), scale=1.6), experiment("b", (60., 24.), scale=1.6)]
    policy = MatchPolicy(calibration_regularization=1e-8)
    report = match_models([model], CONTEXT, records, policy)
    assert report["selected"]["scale"] == pytest.approx(1.6, abs=.002)
    assert model.coefficients == (-.4, .2)


def test_model_training_keeps_forms_and_missing_time_slots_explicit():
    records = [experiment("a", (65., 22.), geometry=None), experiment("b", (60., 24.), geometry=None)]
    records[0] = replace(records[0], lengths_px=(None,) + records[0].lengths_px[1:])
    model = fit_model(records, quadratic=False, family="linear")
    assert model.tau_s == 30.
    assert len(model.coefficients) == 2
    assert model.training_ids == ("a", "b")
    assert model.conditions == CONDITIONS
    with pytest.raises(ValueError, match="admitted adaptation"):
        fit_model([replace(records[0], role="validation")], quadratic=False, family="leak")


def test_records_and_models_are_immutable_versioned_and_batch_ingestion_is_atomic(tmp_path):
    library, key = seeded_library(tmp_path)
    first = library.experiments(key)[0]
    with pytest.raises(ValueError, match="identity conflict"):
        library.add_experiments([experiment("new"), replace(first, baseline_length_px=BASE + 1)], context_key=key)
    assert "new" not in {r.record_id for r in library.experiments(key)}
    library.add_model(expert())
    assert len(library.models()) == 2
    assert replace(expert(), tau_s=90.).version != expert().version
    payload = match_models(library.models(), CONTEXT, library.experiments(key))
    assert library.save_snapshot(key, payload) == library.save_snapshot(key, payload)
    assert library.summary()["snapshots"] == 1


def test_private_data_cannot_cross_chip_or_measurement_context(tmp_path):
    library, key = seeded_library(tmp_path)
    with pytest.raises(ValueError, match="mismatch"):
        library.add_experiments([replace(experiment("wrong-chip"), chip_id="another")], context_key=key)
    assert library.summary()["shared_records"] == 3


def test_probe_hints_retain_opposite_expert_responses_and_do_not_extrapolate():
    models = [expert(), expert((.4, -.2), family="opposite")]
    report = match_models(models, CONTEXT, [])
    hints = suggest_probes(models, report, (60., 22.), [(65., 22.), (100., 22.)])
    assert len(hints) == 1 and hints[0]["direction_disagreement"]
    assert not hints[0]["execute"] and not hints[0]["experiment_constraints_checked"]
    assert len(hints[0]["expert_log_length_changes"]) == 2


def test_bridge_uses_private_support_and_exact_mpc_prediction_space(tmp_path):
    library, key = seeded_library(tmp_path)
    adapter, _, report = prepare_private_adapter(library, key)
    assert report["prediction_space"] == "conditional_diameter_fopdt"
    assert adapter.supports((61., 22.5))
    assert not adapter.supports((55., 22.))  # Shared hull contains it; this private chip does not.
    matrix, lower, upper = adapter.support_constraints()
    for q in ((60., 22.), (65., 22.), (60., 24.)):
        assert np.all(matrix @ q >= lower - 1e-7) and np.all(matrix @ q <= upper + 1e-7)
    anchor = MeasurementAnchor(60., 22., BASE, *CONTEXT.geometry, CONTEXT.measurement_domain, "synthetic")
    controller = create_private_controller(library, key, PIDConfig(max_flow_change_per_cycle=2.), anchor, 10.,
                                           experiment_id="offline-test", experimental_authorized=True)
    assert controller.enforce_model_support and controller.model_observer is not None
    record = experiment("comparison", (62., 23.))
    start, steady = anchor.diameter(BASE), controller.static_diameter(record.q_after)
    actual = [anchor.diameter(length) for length in predict_lengths(adapter.source_model, record, geometry=CONTEXT.geometry)]
    expected = start + (steady - start) * controller._response(np.asarray(record.times_s))
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    direct = [adapter.predict(anchor, record.q_after, t)["conditional_diameter_um"] for t in record.times_s]
    np.testing.assert_allclose(direct, expected, atol=1e-10)
    assert controller.evidence["model_library"]["chip_id"] == CONTEXT.chip_id


def test_bridge_rejects_failed_or_missing_independent_validation_and_wrong_anchor(tmp_path):
    library, key = seeded_library(tmp_path)
    bad_geometry = MeasurementAnchor(60., 22., BASE, 2., 50., 50., CONTEXT.measurement_domain, "synthetic")
    with pytest.raises(ValueError, match="fresh anchor"):
        create_private_controller(library, key, PIDConfig(), bad_geometry, 10.,
                                  experiment_id="test", experimental_authorized=True)
    other = replace(CONTEXT, chip_id="unvalidated-chip")
    other_key = library.create_private(other)
    library.add_experiments([replace(r, chip_id=other.chip_id) for r in private_records()[:2]], context_key=other_key)
    with pytest.raises(ValueError, match="no_independent_validation"):
        prepare_private_adapter(library, other_key)


def test_mpc_online_feedback_stays_in_private_hull_and_keeps_proposals_transactional(tmp_path):
    library, key = seeded_library(tmp_path)
    anchor = MeasurementAnchor(60., 22., BASE, *CONTEXT.geometry, CONTEXT.measurement_domain, "synthetic")
    controller = create_private_controller(library, key, PIDConfig(max_flow_change_per_cycle=2.), anchor, 10.,
                                           experiment_id="offline-feedback", experimental_authorized=True)
    controller.initialize_baseline(window((60., 22.), 75., 0., 1), (60., 22.))
    candidate, command = controller.propose_at(measurement(current_diameter_um=75.6, target_diameter_um=77.),
                                                window_start=60., window_end=70., decision_at=70.)
    assert not command.freeze_feedback, command.reason
    assert candidate.adapter.supports((command.q1, command.q2))
    assert all(candidate.adapter.supports(q) for q in candidate.last_plan)
    assert candidate.model_observer.bias_um > 0.
    assert controller.model_observer.bias_um == 0.  # Uncommitted observation is isolated.
    with pytest.raises(ValueError):
        candidate.commit_applied("outside-private-support", 75., (55., 22.))
    assert len(controller.history.records) == 1
    assert library.summary()["snapshots"] == 1  # No database writes in propose/solve.


def test_one_input_private_experiments_do_not_allow_second_input_moves(tmp_path):
    library, _ = seeded_library(tmp_path)
    context = replace(CONTEXT, chip_id="q2-only-test")
    key = library.create_private(context)
    records = [experiment("q2-a", (60., 24.)), experiment("q2-b", (60., 23.5)),
               experiment("q2-v", (60., 23.), role="validation")]
    library.add_experiments([replace(r, chip_id=context.chip_id) for r in records], context_key=key)
    anchor = MeasurementAnchor(60., 22., BASE, *CONTEXT.geometry, CONTEXT.measurement_domain, "synthetic")
    controller = create_private_controller(library, key, PIDConfig(max_flow_change_per_cycle=2.), anchor, 10.,
                                           experiment_id="one-input", experimental_authorized=True)
    matrix, lower, upper = controller.adapter.support_constraints()
    assert int(np.sum(np.isfinite(lower) & (lower == upper))) == 1
    assert not controller.adapter.supports((60.01, 23.))
    controller.initialize_baseline(window((60., 22.), 75., 0., 1), (60., 22.))
    candidate, command = controller.propose_at(measurement(current_diameter_um=75.5, target_diameter_um=77.),
                                              window_start=60., window_end=70., decision_at=70.)
    assert not command.freeze_feedback, command.reason
    assert command.q1 == pytest.approx(60., abs=1e-7)
    assert all(candidate.adapter.supports(q) for q in candidate.last_plan)


def test_model_registration_cannot_expand_support_beyond_actual_training(tmp_path):
    library, _ = seeded_library(tmp_path)
    with pytest.raises(ValueError, match="actual training records"):
        library.add_model(replace(expert(), support_points=((50., 20.), (90., 20.), (50., 25.), (90., 25.))))


def test_forward_evaluation_preserves_coverage_failures_and_never_uses_future_dates():
    from backend.pid_control.model_library.evaluation import evaluate_forward_dates
    records = [replace(experiment("earlier-a", (65., 22.), geometry=None), session_id="20261001/a"),
               replace(experiment("earlier-b", (60., 24.), geometry=None), session_id="20261001/b"),
               replace(experiment("later", (62., 23.), geometry=None), session_id="20261002/a"),
               replace(experiment("outside", (68., 22.), geometry=None), session_id="20261002/b")]
    report = evaluate_forward_dates(records)
    assert not report["cross_chip_transfer_verified"]
    assert any(r["record_id"] == "outside" for r in report["rejected"])
    assert all(all(date < r["date"] for date in r["training_dates"]) for r in report["rows"])
    assert any(r["record_id"] == "earlier-a" for r in report["rejected"])


def test_promotion_preserves_parent_and_validation_holdout(tmp_path):
    library, key = seeded_library(tmp_path)
    version = promote_private_model(library, key)
    models = {m.version: m for m in library.models()}
    assert expert().version in models and version != expert().version
    promoted = models[version]
    assert promoted.parent_version == expert().version
    assert promoted.training_ids == ("a", "b")
    assert "v" not in {r.record_id for r in library.experiments()}
    assert not promoted.adapter().supports((55., 22.))
    # Its private source sessions cannot then validate themselves through this new shared expert.
    report = match_models(library.models(), CONTEXT, library.experiments(key))
    assert any(r["version"] == version and r["reason"] == "private_data_in_shared_training" for r in report["rejected"])


@pytest.mark.parametrize("bad", [dict(times_s=(5., 5., 30., 60., 120.)),
                                 dict(lengths_px=(BASE, -1., BASE, BASE, BASE)),
                                 dict(source_sha256="not-a-hash"), dict(q_after=(20., 25.))])
def test_invalid_response_records_are_rejected(bad):
    with pytest.raises(ValueError):
        replace(experiment("bad"), **bad)
