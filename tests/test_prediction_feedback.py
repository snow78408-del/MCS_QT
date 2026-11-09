from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from backend.pid_control.prediction_feedback import (
    HistoricalPredictionFeedbackController, PredictionFeedbackSettings,
)
from tools.run_live_historical_mpc_trial import make_controller
from test_commissioning_mpc import controller, measurement


def hybrid(**settings):
    old = controller()
    return HistoricalPredictionFeedbackController(old.config, old.adapter, old.anchor, 10.,
        experiment_id='unit-test', model_source='synthetic-unit-test-only',
        experimental_authorized=True, feedback_settings=PredictionFeedbackSettings(**settings))


def test_prediction_and_feedback_are_both_present_and_speculative():
    original = hybrid()
    candidate, command = original.propose_input(measurement())
    assert not command.freeze_feedback, command.reason
    assert command.control_owner == 'PREDICTION_PI_COMMISSIONING'
    assert candidate.last_components['prediction_increment'] != [0., 0.]
    assert candidate.last_components['feedback_increment'] != [0., 0.]
    assert original.last_components == {} and original._last_frame_id is None
    assert np.max(np.abs(np.array([command.q1, command.q2])-[60.,22.])) <= 1.+1e-8
    assert command.q1 >= 2*command.q2-1e-8
    assert candidate.adapter.supports([command.q1,command.q2])
    assert not candidate.evidence['formal_mpc_qualified']


def test_feedback_changes_with_measured_error_when_prediction_is_disabled():
    larger = hybrid(prediction_fraction=0.)
    smaller = hybrid(prediction_fraction=0.)
    a = larger.update_input(measurement(target_diameter_um=78.,current_diameter_um=75.))
    b = smaller.update_input(measurement(target_diameter_um=72.,current_diameter_um=75.))
    assert not a.freeze_feedback and not b.freeze_feedback
    assert np.dot(np.array([a.q1-60,a.q2-22]), larger._gradient(np.array([60.,22.]))) > 0
    assert np.dot(np.array([b.q1-60,b.q2-22]), smaller._gradient(np.array([60.,22.]))) < 0


def test_current_model_mismatch_reduces_prediction_weight():
    c = hybrid()
    c.update_input(measurement(current_diameter_um=85.))
    assert c.prediction_weight < 1.
    assert c.last_components['model_residual_um'] == pytest.approx(10.)


def test_deadband_holds_and_does_not_accumulate_feedforward():
    c = hybrid()
    command = c.update_input(measurement(target_diameter_um=75.4))
    assert (command.q1,command.q2)==(60.,22.)
    assert not command.target_feedforward_active
    assert c._predicted_target is None


def test_absolute_prediction_is_cached_per_target_not_integrated_again(monkeypatch):
    c = hybrid()
    calls=[]
    original=c.adapter.suggest_target
    def predict(*args):
        calls.append(True)
        return original(*args)
    monkeypatch.setattr(c.adapter,'suggest_target',predict)
    c.update_input(measurement())
    target=c._predicted_target.copy()
    c.update_input(measurement(frame_id=2))
    assert calls==[True]
    assert np.array_equal(c._predicted_target,target)


def test_saturation_freezes_integrator():
    c = hybrid(feedback_kp=10.,feedback_ki=1.)
    command=c.update_input(measurement(target_diameter_um=100.))
    assert not command.freeze_feedback and command.actuator_saturated
    assert np.array_equal(c.feedback_integral,[0.,0.])


@pytest.mark.parametrize('changes',[dict(vision_valid=False),dict(pump_communication_ok=False),dict(system_running=False)])
def test_invalid_feedback_freezes_without_touching_original_state(changes):
    c=hybrid()
    _, command=c.propose_input(replace(measurement(),**changes))
    assert command.freeze_feedback and c._last_frame_id is None


def test_failed_allocator_is_not_a_flow_command(monkeypatch):
    import backend.pid_control.prediction_feedback as module
    monkeypatch.setattr(module,'minimize',lambda *a,**kw:SimpleNamespace(success=False,x=np.array([60.,22.])))
    command=hybrid().update_input(measurement())
    assert command.freeze_feedback


def test_repeated_frame_is_rejected_and_reset_clears_all_feedback_history():
    c=hybrid()
    c.update_input(measurement())
    assert c.update_input(measurement()).freeze_feedback
    c.reset()
    assert c._last_frame_id is None and c._target_revision is None
    assert np.array_equal(c.feedback_integral,[0.,0.])


def test_experimental_runner_can_select_hybrid_without_changing_mpc():
    c=controller()
    selected=make_controller('prediction-feedback',c.config,c.adapter,c.anchor,10.,
        experiment_id='test',model_source='synthetic-test',experimental_authorized=True)
    assert isinstance(selected,HistoricalPredictionFeedbackController)
    with pytest.raises(ValueError):
        make_controller('unknown')


def test_unreachable_target_does_not_drive_towards_a_remote_workpoint(monkeypatch):
    c=hybrid()
    monkeypatch.setattr(c.adapter,'suggest_target',lambda *args:dict(q1=70.,q2=22.,model_residual_um=-5.))
    command=c.update_input(measurement())
    assert not command.freeze_feedback and not command.target_feedforward_active
    assert c.last_components['prediction_increment']==[0.,0.]
    assert 'outside historical model reach' in command.target_feedforward_reason
    assert np.dot(np.array([command.q1-60.,command.q2-22.]),c._gradient(np.array([60.,22.])))>0
    assert command.kp==.1 and command.ki==.005 and command.p_term!=0.


def test_remote_workpoint_cannot_cancel_measured_error_correction(monkeypatch):
    c=hybrid()
    gradient=c._gradient(np.array([60.,22.]))
    opposing=np.array([60.,22.])-gradient/np.linalg.norm(gradient)
    monkeypatch.setattr(c.adapter,'suggest_target',lambda *args:dict(q1=opposing[0],q2=opposing[1],model_residual_um=0.))
    command=c.update_input(measurement())
    assert not command.target_feedforward_active
    assert 'opposes local feedback' in command.target_feedforward_reason


def test_constraint_projection_cannot_command_model_predicted_wrong_direction(monkeypatch):
    c=hybrid()
    monkeypatch.setattr(c.adapter,'suggest_target',lambda *args:dict(q1=70.,q2=22.,model_residual_um=9.))
    import backend.pid_control.prediction_feedback as module
    # Feasible but adverse step simulates a direction-changing allocation.
    monkeypatch.setattr(module,'minimize',lambda *a,**kw:SimpleNamespace(success=True,x=np.array([61.,22.])))
    assert c.steady_diameter(np.array([61.,22.]))<75.
    command=c.update_input(measurement())
    assert not command.freeze_feedback and (command.q1,command.q2)==(60.,22.)
    assert command.actuator_saturated and np.array_equal(c.feedback_integral,[0.,0.])
