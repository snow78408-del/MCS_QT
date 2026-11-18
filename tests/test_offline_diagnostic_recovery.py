from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from backend.pid_control.input_history import AppliedInput
from backend.pid_control.models import PIDCommand
from backend.pid_control.offline_recovery import OfflineRecoveryMPC, RecoverySettings
from tools.benchmark_adaptive_predictive import cases, controller_for, initialize, run_case
from tools.benchmark_production_band import score_run
from backend.pid_control.model_library.offline_control import TwoLagPlant
from test_commissioning_mpc import measurement


PROFILE = dict(relative_tolerance=0.05, transaction_penalty_um2=0.3,
               mpc=dict(horizon=6, minimum_prediction_horizon_s=160.0, move_weight=0.3),
               learning=dict(minimum_windows=6, maximum_relative_step=0.1, validation_improvement_fraction=0.1),
               recovery=dict(deadline_s=1800.0))


def model_at_corner():
    model = controller_for("parameter_adaptive_mpc", PROFILE)
    initialize(model, TwoLagPlant(cases()[0], 1))
    model.history.commit(AppliedInput("corner", 100.0, 70.0, 20.0))
    for start in range(340, 400, 10):
        model._steady_rows.append(dict(start=float(start), end=float(start + 10),
                                      mean=75.0, flows=[70.0, 20.0], cv=10.0))
    return model


def item_at(q=(70.0, 20.0), mean=75.0):
    return measurement(current_q1=q[0], current_q2=q[1], current_diameter_um=mean,
                       target_diameter_um=71.0, measurement_noise_est=10.0)


def hold(item):
    return PIDCommand(item.current_q1, item.current_q2, 0.0, 0.0, False, False, "hold")


@pytest.mark.parametrize("change", [dict(deadline_s=float("nan")), dict(node_duration_s=30),
                                   dict(maximum_episode_s=100), dict(corner_fraction=0.5),
                                   dict(maximum_volume_ul=True)])
def test_recovery_budgets_are_finite_and_bounded(change):
    with pytest.raises(ValueError):
        RecoverySettings(**change)


def test_recovery_cannot_be_constructed_as_a_live_controller():
    prior = controller_for("parameter_adaptive_mpc", {})
    with pytest.raises(ValueError, match="offline"):
        OfflineRecoveryMPC(prior.config, prior.adapter, prior.anchor, 10.0, offline_only=False)


def test_stall_selects_a_feasible_axis_and_requires_confirmed_commit():
    model = model_at_corner()
    item = item_at()
    command = model._start_if_stalled(item, 400.0, hold(item))
    assert command.control_owner == "BOUNDED_EXPERIMENT_DESIGN"
    assert model.recovery_phase == "pending_probe" and model._node_committed_at is None
    assert model._probe_commits == 0 and model._local_line is None
    assert command.q1 == 70.0 and command.q2 == 22.0
    with pytest.raises(ValueError, match="exact verified"):
        model.commit_applied("bad", 400.0, (70.0, 22.1))
    assert model._probe_commits == 0 and len(model.history.records) == 2
    model.commit_applied("probe", 400.0, (command.q1, command.q2))
    assert model.recovery_phase == "probe" and model._node_committed_at == 400.0


@pytest.mark.parametrize("problem", ["inside", "gap", "flow", "time", "volume", "moving", "unsettled"])
def test_diagnostic_does_not_run_without_adequate_evidence_or_budget(problem):
    model = model_at_corner()
    item = item_at()
    command = hold(item)
    if problem == "inside":
        for row in model._steady_rows:
            row["mean"] = 71.0
    elif problem == "gap":
        model._steady_rows[2]["start"] += 1.0
    elif problem == "flow":
        model._steady_rows[2]["flows"] = [69.0, 20.0]
    elif problem == "time":
        model.recovery_settings = replace(model.recovery_settings, deadline_s=900.0)
    elif problem == "volume":
        model.recovery_settings = replace(model.recovery_settings, maximum_volume_ul=10.0)
    elif problem == "moving":
        command.q1 = 68.0
    else:
        model._steady_rows[2]["mean"] = 77.0
    assert model._start_if_stalled(item, 400.0, command) is None
    assert model.recovery_phase == "tracking" and not model.recovery_events


@pytest.mark.parametrize("problem", ["vision", "pump", "paused", "time"])
def test_invalid_or_paused_feedback_cannot_start_a_probe(problem):
    model = model_at_corner()
    item = item_at()
    if problem == "vision":
        item = replace(item, vision_valid=False)
    elif problem == "pump":
        item = replace(item, pump_communication_ok=False)
    elif problem == "paused":
        item = replace(item, system_running=False)
    start, end = (400.0, 390.0) if problem == "time" else (400.0, 410.0)
    candidate, command = model.propose_at(item, window_start=start, window_end=end, decision_at=410.0)
    assert command.freeze_feedback and candidate.recovery_phase == "tracking"
    assert not candidate.recovery_events and model._local_line is None


def test_reset_and_speculative_copy_do_not_retain_pending_diagnostics():
    original = model_at_corner()
    copied = deepcopy(original)
    copied._start_if_stalled(item_at(), 400.0, hold(item_at()))
    assert original.recovery_phase == "tracking" and not original.recovery_events
    copied.reset()
    assert copied.recovery_phase == "tracking" and not copied.recovery_events
    assert copied._pending_probe is None and copied._local_line is None and not copied.history.records


def test_unconfirmed_node_cannot_be_reissued_after_its_deadline():
    model = model_at_corner()
    item = item_at()
    model._start_if_stalled(item, 400.0, hold(item))
    candidate, command = model.propose_at(item, window_start=1700.0, window_end=1710.0, decision_at=1710.0)
    assert candidate.recovery_phase == "rejected" and candidate._probe_commits == 0
    assert candidate._pending_probe is None and (command.q1, command.q2) == (70.0, 20.0)


@pytest.mark.parametrize("reason", ["consistent_direction", "timeout", "target_change"])
def test_unresolved_or_expired_experiment_never_installs_a_local_model(reason):
    model = model_at_corner()
    item = item_at()
    model._start_if_stalled(item, 400.0, hold(item))
    model.commit_applied("probe", 400.0, (70.0, 22.0))
    end = 900.0 if reason == "timeout" else 600.0
    for start in np.arange(end - 70.0, end - 10.0, 10.0):
        model._steady_rows.append(dict(start=float(start), end=float(start + 10),
                                      mean=76.0, flows=[70.0, 22.0], cv=10.0))
    item = item_at((70.0, 22.0), 76.0)
    if reason == "target_change":
        item = replace(item, target_diameter_um=80.0)
    candidate, command = model.propose_at(item, window_start=end - 10, window_end=end, decision_at=end)
    assert candidate.recovery_phase == "rejected" and candidate._local_line is None
    assert command.q2 == 20.0 and candidate._probe_commits == 1
    assert not any(event["kind"] == "model_adopted" for event in candidate.recovery_events)


def test_failed_held_out_action_cannot_be_used_to_refit_and_accept_the_candidate():
    model = model_at_corner()
    model._start_if_stalled(item_at(), 400.0, hold(item_at()))
    model.commit_applied("probe", 400.0, (70.0, 22.0))
    for start in range(530, 590, 10):
        model._steady_rows.append(dict(start=float(start), end=float(start + 10),
                                      mean=74.0, flows=[70.0, 22.0], cv=10.0))
    candidate, command = model.propose_at(item_at((70.0, 22.0), 74.0),
                                         window_start=590.0, window_end=600.0, decision_at=600.0)
    assert command.q2 == 24.0 and candidate._validation_prediction == 73.0
    candidate.commit_applied("validation", 600.0, (70.0, 24.0))
    for start in range(720, 780, 10):
        candidate._steady_rows.append(dict(start=float(start), end=float(start + 10),
                                          mean=75.0, flows=[70.0, 24.0], cv=10.0))
    fresh = replace(item_at((70.0, 24.0), 75.0), frame_id=candidate._last_frame_id + 1)
    rejected, command = candidate.propose_at(fresh,
                                             window_start=780.0, window_end=790.0, decision_at=790.0)
    assert rejected.recovery_phase == "rejected" and rejected._local_line is None
    assert command.q2 == 22.0 and rejected._validation_prediction == 73.0
    assert any(event.get("reason") == "held-out action prediction failed" for event in rejected.recovery_events)


@pytest.mark.parametrize("schedule", [[], [(100.0, 71.0)], [(1800.0, -1.0)],
                                      [(1000.0, 71.0), (900.0, 78.0)]])
def test_target_challenge_schedule_must_cover_the_run_without_time_reversal(schedule):
    with pytest.raises(ValueError, match="schedule"):
        run_case(cases()[0], 641, "parameter_adaptive_mpc", 1800, PROFILE, target_schedule=schedule)


def test_reversal_recovery_validates_an_unseen_action_and_runs_only_on_its_measured_line():
    case = next(case for case in cases() if case.name == "gain_change_dropout")
    result = run_case(case, 641, "parameter_adaptive_mpc", 1800, PROFILE, target_um=71.0)
    score = score_run(result)
    recovery = result["evidence"]["diagnostic_recovery"]
    assert score["long_run_production_passed"] and not score["sustained_production_passed"]
    assert recovery["phase"] == "validated_local_mpc" and recovery["diagnostic_transactions"] == 2
    assert not recovery["independent_channel_gains_identified"]
    adoption = next(event for event in recovery["events"] if event["kind"] == "model_adopted")
    assert adoption["training_source_end_s"] < adoption["validation_source_start_s"]
    assert abs(adoption["validation_prediction_um"] - adoption["validation_mean_um"]) <= 0.5
    assert recovery["diagnostic_volume_ul"] <= RecoverySettings().maximum_volume_ul
    line = recovery["local_model"]
    for row in result["windows"]:
        if row["end_s"] > line["validated_at_s"]:
            for q in row["planned_flows"]:
                assert q[0] == pytest.approx(line["origin"][0], abs=1e-7)
                assert 20.0 - 1e-7 <= q[1] <= 24.0 + 1e-7


def test_mpc_executes_new_target_moves_after_local_model_learning():
    case = next(case for case in cases() if case.name == "gain_change_dropout")
    result = run_case(case, 641, "parameter_adaptive_mpc", 1800, PROFILE,
                      target_schedule=((1260.0, 71.0), (1800.0, 78.0)))
    after = [row for row in result["windows"] if row["start_s"] >= 1260.0]
    assert any(row["transaction_committed"] and row["status"].startswith("correlation MPC") for row in after)
    assert all(row["diagnostic_recovery"]["phase"] == "validated_local_mpc" for row in after)
    tail = after[-12:]
    assert np.mean([row["scoring_abs_error_um"] <= 78.0 * 0.05 for row in tail]) >= 0.9
    assert all(row["parameters_after_feedback"]["version"] >= 1 for row in after)
