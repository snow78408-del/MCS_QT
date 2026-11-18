from __future__ import annotations

from dataclasses import asdict, replace
import json

import numpy as np
import pytest
from scipy.integrate import quad

from backend.pid_control.restart_identification import RestartObservation, fit_restart_response
from backend.pid_control.restart_response import RestartResidualModel
from backend.vision.review_dataset import sha256
from test_adaptive_predictive import adaptive, observations
from tools.fit_restart_response import fit_file, load_restart_profile


def restart_rows(tmp_path):
    rng = np.random.default_rng(81)
    rows = []
    for episode, role in [("train-one", "adaptation"), ("train-two", "adaptation"), ("check-one", "validation")]:
        source = tmp_path / f"{episode}.json"
        source.write_text(json.dumps(dict(synthetic_test_only=True, episode=episode)), encoding="utf-8")
        for start in range(0, 180, 10):
            residual = quad(lambda t: 3.2 * np.exp(-t / 12.0) - 1.8 * np.exp(-t / 70.0), start, start + 10)[0] / 10
            rows.append(
                RestartObservation(
                    episode,
                    "synthetic-chip",
                    "synthetic-diameter",
                    "synthetic-fluid",
                    "frozen-nominal-test-model",
                    str(source),
                    sha256(source),
                    "verified_post_replacement",
                    True,
                    True,
                    role,
                    float(start),
                    float(start + 10),
                    75.0 + residual + float(rng.normal(0, 0.025)),
                    75.0,
                )
            )
    return rows


def test_biphasic_recovery_changes_sign_and_returns_to_zero():
    model = RestartResidualModel(3.2, 12.0, rebound_amplitude_um=-1.8, rebound_tau_s=70.0)
    values = model.kernel(np.array([-1.0, 0.0, 30.0, 600.0]))
    assert values[0] == 0.0 and values[1] > 0 and values[2] < 0 and abs(values[3]) < 0.001
    assert model.recovery_tau_s == 70.0
    assert model.envelope(30.0) >= abs(values[2])
    numeric = (
        quad(lambda t: sum(float(model.kernel(np.array([t - c]))[0]) for c in (0.0, 23.0)), 20.0, 30.0, points=[23.0])[
            0
        ]
        / 10
    )
    assert model.window_mean(20.0, 30.0, [0.0, 23.0]) == pytest.approx(numeric, abs=1e-9)
    assert model.window_mean(0.0, 10.0, [20.0]) == 0.0


def test_recovery_fit_uses_separate_episodes_and_predicts_the_heldout_capture(tmp_path):
    result = fit_restart_response(restart_rows(tmp_path))
    assert result["selected_shape"] == "biphasic" and result["validation_passed"]
    assert result["validation_rmse_um"] < 0.05
    assert result["validation_rmse_um"] < result["uncorrected_validation_rmse_um"] / 5
    assert not set(result["training_episodes"]) & set(result["validation_episodes"])


def test_validation_outcomes_cannot_choose_model_shape_or_parameters(tmp_path):
    rows = restart_rows(tmp_path)
    first = fit_restart_response(rows)
    changed = [replace(r, measured_um=r.measured_um + 2.0) if r.role == "validation" else r for r in rows]
    second = fit_restart_response(changed)
    assert first["model"] == second["model"] and not second["validation_passed"]


@pytest.mark.parametrize("problem", ["quality", "pump", "overlap", "identity"])
def test_ineligible_or_mixed_recovery_data_cannot_produce_a_model(tmp_path, problem):
    rows = restart_rows(tmp_path)
    if problem == "quality":
        rows = [replace(r, quality_accepted=False) if r.role == "validation" else r for r in rows]
    if problem == "pump":
        rows = [replace(r, pump_status="unknown") for r in rows]
    if problem == "overlap":
        rows = [replace(r, episode_id="train-one") if r.role == "validation" else r for r in rows]
    if problem == "identity":
        rows[-1] = replace(rows[-1], chip_id="different-chip")
    with pytest.raises(ValueError):
        fit_restart_response(rows)


def test_source_bound_model_rechecks_bytes_and_synthetic_scope(tmp_path):
    rows = restart_rows(tmp_path)
    records = tmp_path / "records.json"
    records.write_text(
        json.dumps(
            dict(schema="audited-restart-windows-v1", synthetic_test_only=True, windows=[asdict(r) for r in rows])
        ),
        encoding="utf-8",
    )
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(fit_file(records)), encoding="utf-8")
    with pytest.raises(ValueError, match="experimental"):
        load_restart_profile(profile)
    assert load_restart_profile(profile, allow_synthetic=True).active
    from pathlib import Path

    Path(rows[0].source).write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="source"):
        load_restart_profile(profile, allow_synthetic=True)


def test_parameter_learning_accounts_for_known_restart_recovery():
    model = adaptive()
    model.restart_model = RestartResidualModel(3.2, 12.0, rebound_amplitude_um=-1.8, rebound_tau_s=70.0)
    for item, row in observations(model):
        model._update_model_parameters(item, row["start"], row["end"], row["end"])
    assert model.parameter_version > 0
    rows = [dict(start=420.0, end=430.0, inputs=[(r.committed_at_s, r.q1, r.q2) for r in model.history.records])]
    prediction = model._parameter_prediction(rows, model._parameters)[0] - model._parameters[2]
    assert prediction == pytest.approx(model.predict_window(420.0, 430.0), abs=1e-9)
