from __future__ import annotations

import numpy as np
import pytest

from backend.pid_control.model_observer import ModelObserverSettings,OutputModelObserver
from test_predictive_feedback import predictive
from test_commissioning_mpc import measurement
from backend.pid_control.input_history import AppliedInput


def test_constant_residual_becomes_persistent_model_bias_and_forecasts_consistently():
    observer=OutputModelObserver()
    for i in range(40):observer.observe(10.*i,10.*(i+1),2.,.25)
    assert observer.bias_um==pytest.approx(2.,abs=.05)
    assert abs(observer.state[1])<.05
    assert observer.forecast_at(np.array([1000.]))[0]==pytest.approx(2.,abs=.05)
    for a,b in [(400.,410.),(450.,460.)]:
        values=observer.forecast_at(np.linspace(a,b,10001))
        assert observer.forecast_window(a,b)==pytest.approx(np.trapezoid(values,np.linspace(a,b,10001))/(b-a),abs=1e-7)
    assert np.linalg.eigvalsh(observer.covariance).min()>=-1e-10


def test_transient_model_state_decays_without_becoming_permanent_flow_gain():
    observer=OutputModelObserver();observer.updated_at=60.;observer.state[:]=[.5,2.]
    values=observer.forecast_at(np.array([60.,120.,600.]))
    np.testing.assert_allclose(values,[2.5,.5+2/np.e,.5+2*np.exp(-9)])
    assert observer.forecast_window(60.,70.)==pytest.approx(.5+12*(1-np.exp(-1/6)))
    assert observer.evidence['independent_channel_gains_identified'] is False


def test_outlier_is_logged_but_does_not_rewrite_model_as_a_large_step():
    observer=OutputModelObserver()
    observer.observe(0.,10.,40.,.25)
    assert observer.last_update['raw_residual_um']==40.
    assert observer.last_update['limited_innovation_um']==3.
    assert abs(observer.state).max()<.5


@pytest.mark.parametrize('kwargs',[{'transient_tau_s':0.},{'bias_walk_std_um_per_10s':float('nan')},
    {'correction_limit_um':21.}])
def test_invalid_model_priors_rejected(kwargs):
    with pytest.raises(ValueError):ModelObserverSettings(**kwargs)


def test_duplicate_overlapping_and_retrospective_model_updates_rejected():
    observer=OutputModelObserver();observer.observe(0.,10.,1.,.25)
    with pytest.raises(ValueError):observer.observe(5.,15.,1.,.25)
    with pytest.raises(ValueError):observer.forecast_at(np.array([9.]))
    with pytest.raises(ValueError):observer.observe(10.,20.,1.,float('nan'))


def test_feedback_updates_prediction_model_and_only_mpc_selects_flows():
    c=predictive();c.model_observer=OutputModelObserver()
    coefficients=c.adapter.coefficients.copy()
    candidate,cmd=c.propose_at(measurement(current_diameter_um=77.),
        window_start=60.,window_end=70.,decision_at=70.)
    assert not cmd.freeze_feedback,cmd.reason
    assert c.model_observer.updated_at is None
    assert candidate.model_observer.updated_at==70.
    assert candidate.predict_model_window(70.,80.)>candidate.predict_window(70.,80.)+.5
    assert candidate.predict_model_at(np.array([500.]))[0]>75.5
    np.testing.assert_array_equal(candidate.adapter.coefficients,coefficients)
    assert cmd.p_term==cmd.i_term==0.
    assert cmd.control_owner=='CORRELATION_MPC_FEEDBACK'
    assert len(c.history.records)==len(candidate.history.records)==1
    assert candidate.last_feedback['feedback_mode']=='model_observer'
    assert candidate.evidence['model_observer']['physical_parameters_identified'] is False


def test_nominal_delayed_command_is_not_learned_as_a_model_error():
    c=predictive();c.model_observer=OutputModelObserver()
    c.history.commit(AppliedInput('one',65.,62.,22.))
    actual=c.predict_window(80.,90.)
    candidate,cmd=c.propose_at(measurement(current_q1=62.,current_diameter_um=actual),
        window_start=80.,window_end=90.,decision_at=90.)
    assert not cmd.freeze_feedback
    np.testing.assert_allclose(candidate.model_observer.state,0.,atol=1e-12)


def test_restart_exclusion_preserves_observer_but_prediction_keeps_decaying():
    c=predictive();c.model_observer=OutputModelObserver()
    c.model_observer.observe(50.,60.,1.,.25)
    c.history.commit(AppliedInput('one',65.,62.,22.))
    candidate,cmd=c.propose_at(measurement(current_q1=62.,current_diameter_um=85.),
        window_start=65.,window_end=75.,decision_at=75.)
    assert not cmd.freeze_feedback
    assert candidate.model_observer.updated_at==60.
    np.testing.assert_array_equal(candidate.model_observer.state,c.model_observer.state)


def test_failed_solve_does_not_commit_observer_update(monkeypatch):
    c=predictive();c.model_observer=OutputModelObserver()
    monkeypatch.setattr(c,'_solve',lambda item,*args:(c._frozen(item,'injected solve failure'),(),()))
    cmd=c._update_at(measurement(current_diameter_um=77.),60.,70.,70.)
    assert cmd.freeze_feedback and c.model_observer.updated_at is None
    np.testing.assert_array_equal(c.model_observer.state,[0.,0.])


def test_reset_clears_model_feedback_state():
    c=predictive();c.model_observer=OutputModelObserver();c.model_observer.observe(50.,60.,1.,.25)
    c.reset()
    assert c.model_observer.updated_at is None
    np.testing.assert_array_equal(c.model_observer.state,[0.,0.])


def test_constructor_and_runner_select_model_feedback_explicitly():
    from types import SimpleNamespace
    from tools.run_live_historical_mpc_trial import make_controller,validate_model_feedback_options
    old=predictive()
    c=make_controller('predictive-feedback',old.config,old.adapter,old.anchor,10.,
        experiment_id='observer-test',model_source='synthetic',experimental_authorized=True,model_feedback=True)
    assert c.evidence['feedback_mode']=='model_observer'
    assert c.model_observer.updated_at is None
    validate_model_feedback_options(SimpleNamespace(controller='predictive-feedback',model_feedback=True,residual_model=None))
    with pytest.raises(ValueError):
        validate_model_feedback_options(SimpleNamespace(controller='mpc',model_feedback=True,residual_model=None))
    with pytest.raises(ValueError):
        validate_model_feedback_options(SimpleNamespace(controller='predictive-feedback',model_feedback=True,residual_model='weights.json'))


def test_unsettled_input_residual_updates_transient_instead_of_permanent_bias():
    settled=OutputModelObserver();pending=OutputModelObserver()
    settled.observe(60.,70.,1.5,.25)
    pending.observe(60.,70.,1.5,.25,transient_uncertainty_um=3.)
    assert abs(pending.bias_um)<.02
    assert pending.state[1]>.1
    assert pending.bias_um<settled.bias_um/10
    assert pending.forecast_at(np.array([700.]))[0]<.03
    assert pending.last_update['bias_learning_authority']<.01
    assert pending.state[1]==pytest.approx(settled.state[1])
    assert np.linalg.eigvalsh(pending.covariance).min()>=-1e-10


def test_existing_bias_is_retained_when_new_command_has_transient_error():
    observer=OutputModelObserver()
    for i in range(40):observer.observe(i*10.,(i+1)*10.,2.,.25)
    old=observer.bias_um
    observer.observe(400.,410.,4.,.25,transient_uncertainty_um=3.)
    assert observer.bias_um==pytest.approx(old,abs=.02)
    assert observer.state[1]>0.
    assert observer.forecast_at(np.array([1000.]))[0]==pytest.approx(2.,abs=.1)


def test_learning_context_uses_only_actual_history_and_decays_continuously():
    from backend.pid_control.restart_response import RestartResidualModel
    c=predictive();c.model_observer=OutputModelObserver();c.restart_model=RestartResidualModel(-1.5,60.)
    assert c._unsettled_output_scale(70.)==0.
    c.history.commit(AppliedInput('actual',65.,62.,22.))
    assert c._unsettled_output_scale(80.)>c._unsettled_output_scale(180.)>0.
    actual=c.predict_window(80.,90.)+1.
    candidate,cmd=c.propose_at(measurement(current_q1=62.,current_diameter_um=actual),
        window_start=80.,window_end=90.,decision_at=90.)
    assert not cmd.freeze_feedback,cmd.reason
    assert candidate.model_observer.last_update['transient_uncertainty_um']==pytest.approx(c._unsettled_output_scale(80.))
    assert candidate.model_observer.last_update['bias_learning_authority']<1.
    assert cmd.p_term==cmd.i_term==0.
    assert len(candidate.history.records)==2


@pytest.mark.parametrize('mode,expected',[('predictive-feedback',True),('workpoint-mpc',True),('mpc',False)])
def test_experimental_entry_defaults_to_user_selected_model_structure(mode,expected):
    from types import SimpleNamespace
    from tools.run_live_historical_mpc_trial import validate_model_feedback_options
    args=SimpleNamespace(controller=mode,residual_model=None)
    validate_model_feedback_options(args)
    assert args.model_feedback is expected
    args.model_feedback=False
    validate_model_feedback_options(args)
    assert args.model_feedback is False


@pytest.mark.parametrize('scale',[-1.,float('nan'),float('inf')])
def test_invalid_transient_context_rejected(scale):
    observer=OutputModelObserver()
    with pytest.raises(ValueError):observer.observe(0.,10.,1.,.25,transient_uncertainty_um=scale)
