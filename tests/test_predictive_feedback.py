from __future__ import annotations

import copy
from dataclasses import replace
import math
import numpy as np
import pytest

from backend.pid_control.predictive_feedback import PredictiveFeedbackController,ResidualFeedbackSettings
from backend.pid_control.config import PIDConfig
from backend.pid_control.input_history import AppliedInput
from test_commissioning_mpc import controller,measurement
from test_settled_response import window


def predictive(**settings):
    old=controller()
    adapter=copy.deepcopy(old.adapter);adapter.delay=20.;adapter.tau=30.
    c=PredictiveFeedbackController(PIDConfig(max_flow_change_per_cycle=2.),adapter,old.anchor,10.,
        experiment_id='test',model_source='synthetic-only',experimental_authorized=True,
        feedback_settings=ResidualFeedbackSettings(**settings))
    c.initialize_baseline(window((60.,22.),75.,0.,1),(60.,22.))
    return c


def test_formula_gradient_matches_finite_difference_even_outside_historical_hull():
    c=predictive()
    for q in (np.array([60.,22.]),np.array([40.,20.]),np.array([150.,10.])):
        grad=c.static_gradient(q)
        for axis in (0,1):
            delta=np.zeros(2);delta[axis]=1e-4
            finite=(c.static_diameter(q+delta)-c.static_diameter(q-delta))/(2e-4)
            assert grad[axis]==pytest.approx(finite,rel=1e-6)


def test_prediction_retains_committed_commands_before_they_have_responded():
    c=predictive()
    c.history.commit(AppliedInput('one',65.,62.,22.))
    c.history.commit(AppliedInput('two',75.,64.,22.))
    assert c.predict_at(np.array([80.]))[0]==75.
    first=c.static_diameter((62.,22.))-c.static_diameter((60.,22.))
    second=c.static_diameter((64.,22.))-c.static_diameter((62.,22.))
    assert c.predict_at(np.array([100.]))[0]==pytest.approx(75.+first*(1-math.exp(-15/30))+second*(1-math.exp(-5/30)))
    numerical=float(np.mean(c.predict_at(np.linspace(90.,100.,10001))))
    assert c.predict_window(90.,100.)==pytest.approx(numerical,abs=1e-5)


def test_expected_pump_lag_is_not_integrated_as_disturbance():
    c=predictive()
    c.history.commit(AppliedInput('one',65.,62.,22.))
    actual=c.predict_window(80.,90.)
    item=measurement(current_q1=62.,current_diameter_um=actual,target_diameter_um=80.)
    candidate,command=c.propose_at(item,window_start=80.,window_end=90.,decision_at=90.)
    assert not command.freeze_feedback,command.reason
    assert candidate.integral_bias==pytest.approx(0.,abs=1e-10)
    assert candidate.last_feedback['prediction_residual_um']==pytest.approx(0.)
    assert abs(item.target_diameter_um-actual)>1.
    assert len(c.history.records)==2 and c._last_frame_id is None


def test_feedback_estimates_constant_offset_without_integrating_it_forever():
    c=predictive()
    for i in range(80):
        start=60.+10*i;end=start+10
        item=measurement(current_diameter_um=77.,target_diameter_um=77.,frame_id=i+1)
        candidate,command=c.propose_at(item,window_start=start,window_end=end,decision_at=end)
        assert not command.freeze_feedback,command.reason
        # No physical command is applied: this isolates the observer.
        c=candidate
    assert c.integral_bias==pytest.approx(2.,abs=.04)
    assert abs(c.last_feedback['innovation_after_compensation_um'])<.04


def test_large_droplet_wave_width_does_not_disable_valid_mean_feedback():
    c=predictive()
    candidate,command=c.propose_at(measurement(current_diameter_um=77.,measurement_noise_est=12.),
        window_start=60.,window_end=70.,decision_at=70.)
    assert not command.freeze_feedback,command.reason
    assert candidate.last_feedback['feedback_eligible']
    assert candidate.last_feedback['noise_authority']>=.5
    assert candidate.integral_bias>0


def test_restart_overlap_does_not_update_feedback_but_predictions_keep_running():
    c=predictive()
    c.history.commit(AppliedInput('one',65.,62.,22.))
    candidate,command=c.propose_at(measurement(current_q1=62.,current_diameter_um=85.),
        window_start=65.,window_end=75.,decision_at=75.)
    assert not command.freeze_feedback,command.reason
    assert not candidate.last_feedback['feedback_eligible'] and candidate.integral_bias==0.
    assert len(command.mpc_prediction_um)==c.settings.horizon


def test_real_readback_enters_history_only_after_explicit_successful_commit():
    c=predictive()
    candidate,command=c.propose_at(measurement(),window_start=60.,window_end=70.,decision_at=70.)
    assert not command.freeze_feedback
    assert len(c.history.records)==len(candidate.history.records)==1
    actual=(command.q1,command.q2)
    candidate.commit_applied('txn1',75.,actual)
    assert len(candidate.history.records)==2 and len(c.history.records)==1
    assert candidate.history.records[-1].q1==actual[0]
    with pytest.raises(ValueError):candidate.commit_applied('txn1',75.,actual)
    assert not candidate.evidence['formal_mpc_qualified']


def test_actual_transaction_duration_controls_future_command_schedule():
    c=predictive()
    candidate,command=c.propose_at(measurement(),window_start=60.,window_end=70.,decision_at=70.)
    assert not command.freeze_feedback
    candidate.commit_applied('slow-transaction',95.,(command.q1,command.q2))
    assert candidate.evidence['dispatch_duration_used_s']==25.
    assert candidate.evidence['planned_command_spacing_s']==40.
    assert c.evidence['dispatch_duration_used_s']==5.
    candidate.reset()
    assert candidate.evidence['dispatch_duration_used_s']==5.


@pytest.mark.parametrize('problem',['vision','pump','time','flow','stale','overlap'])
def test_invalid_source_and_state_do_not_generate_a_pump_action(problem):
    c=predictive();item=measurement();start,end,now=60.,70.,70.
    if problem=='vision':item=replace(item,vision_valid=False)
    if problem=='pump':item=replace(item,pump_communication_ok=False)
    if problem=='time':now=69.
    if problem=='flow':item=replace(item,current_q1=61.)
    if problem=='stale':c._last_frame_id=item.frame_id
    if problem=='overlap':c.last_observation_end=65.
    _,command=c.propose_at(item,window_start=start,window_end=end,decision_at=now)
    assert command.freeze_feedback


def test_reset_clears_pending_inputs_and_feedback_history():
    c=predictive();c.integral_bias=2.
    c.reset()
    assert not c.history.records and c.baseline_output is None and c.integral_bias==0.


def test_prediction_inside_target_zone_updates_feedback_without_requesting_restart():
    c=predictive()
    candidate,command=c.propose_at(measurement(current_diameter_um=75.4,target_diameter_um=75.),
        window_start=60.,window_end=70.,decision_at=70.)
    assert not command.freeze_feedback,command.reason
    assert (command.q1,command.q2)==pytest.approx((60.,22.),abs=1e-10)
    assert candidate.integral_bias>0.
    assert candidate.last_observation_end==70.
    assert candidate.evidence['tracking_objective']=='target_zone'


def test_target_zone_still_changes_flows_for_outside_band_predictions():
    c=predictive()
    _,command=c.propose_at(measurement(current_diameter_um=75.,target_diameter_um=78.),
        window_start=60.,window_end=70.,decision_at=70.)
    assert not command.freeze_feedback,command.reason
    assert max(abs(command.q1-60.),abs(command.q2-22.))>.1
    assert abs(command.mpc_prediction_um[-1]-78.)<abs(command.mpc_prediction_um[0]-78.)


def test_target_zone_anticipates_pending_response_even_when_current_mean_is_in_band():
    c=predictive()
    c.history.commit(AppliedInput('pending-water-rise',65.,60.,25.))
    current=c.predict_window(70.,80.)
    # The delayed command has not moved the observed mean yet, but its
    # predicted future response exceeds a deliberately narrow test zone.
    c.config.diameter_deadband=.1
    candidate,command=c.propose_at(measurement(current_q2=25.,current_diameter_um=current,target_diameter_um=75.),
        window_start=70.,window_end=80.,decision_at=80.)
    assert not command.freeze_feedback,command.reason
    assert abs(current-75.)<c.config.diameter_deadband
    assert max(abs(command.q1-60.),abs(command.q2-25.))>.01
    assert candidate.integral_bias==pytest.approx(0.,abs=1e-10)


def test_long_horizon_prediction_matches_actual_future_command_times():
    c=predictive(minimum_prediction_horizon_s=240.)
    item=measurement(target_diameter_um=78.)
    command,plan,prediction=c._solve(item,np.array([60.,22.]),70.,np.zeros(c.settings.horizon))
    assert not command.freeze_feedback,command.reason
    times=np.linspace(10.,240.,c.settings.horizon)
    expected=c.predict_at(70.+times)
    before=(60.,22.);spacing=c.period+c.settings.restart_exclusion_s+c.dispatch_duration_s
    for j,after in enumerate(plan):
        expected+=(c.static_diameter(after)-c.static_diameter(before))*c._response(times-c.dispatch_duration_s-j*spacing)
        before=after
    np.testing.assert_allclose(prediction,expected,atol=1e-10)
    assert command.mpc_horizon_s==240.


def test_tuned_tracking_profile_waits_for_three_valid_in_band_observations():
    c=predictive()
    approach=c.settings
    tuned=replace(approach,proportional=.4,restart_exclusion_s=15.,minimum_prediction_horizon_s=200.)
    c.tracking_settings=tuned
    for i in range(3):
        start=60.+10*i
        c,command=c.propose_at(measurement(target_diameter_um=75.,current_diameter_um=75.1,frame_id=i+1),
            window_start=start,window_end=start+10.,decision_at=start+10.)
        assert not command.freeze_feedback,command.reason
        assert c.profile_phase==('tracking' if i==2 else 'approach')
    assert c.settings==tuned
    c,command=c.propose_at(measurement(target_diameter_um=78.,current_diameter_um=75.1,frame_id=4),
        window_start=90.,window_end=100.,decision_at=100.)
    assert not command.freeze_feedback
    assert c.profile_phase=='approach' and c.settings==approach
    c.reset()
    assert c._zone_observations==0 and c.settings==approach


def test_control_profile_is_numeric_complete_and_cannot_grant_model_qualification():
    from dataclasses import asdict
    payload=dict(schema='closed-loop-control-profile-v1',experimental_only=True,
        physical_performance_validated=False,settings=asdict(ResidualFeedbackSettings()))
    assert ResidualFeedbackSettings.from_profile(payload)==ResidualFeedbackSettings()
    bad=copy.deepcopy(payload);bad['settings']['proportional']=True
    with pytest.raises(ValueError):ResidualFeedbackSettings.from_profile(bad)
    bad=copy.deepcopy(payload);bad['settings']['custom_code']='anything'
    with pytest.raises(ValueError):ResidualFeedbackSettings.from_profile(bad)
    bad=copy.deepcopy(payload);bad['physical_performance_validated']=True
    with pytest.raises(ValueError):ResidualFeedbackSettings.from_profile(bad)


def test_global_endpoint_search_crosses_local_valley_for_a_reachable_target():
    from tools.optimize_closed_loop_control import Scenario,baseline_controller
    # Nonconvex fixture with an initial adverse response before the target
    # region: a local short-horizon minimizer remains near the initial valley.
    case=Scenario('valley',(50.,20.),-3.,30.,0.,1.,0.,20.,0.,5,0.,67.06568,
        (.117754793,-.139573186,-.141915757,.368706885,-.095646442))
    c=baseline_controller(case,ResidualFeedbackSettings(),global_workpoint_search=True)
    candidate,command=c.propose_at(measurement(current_q1=50.,current_q2=20.,
        target_diameter_um=64.,current_diameter_um=c.baseline_output),
        window_start=60.,window_end=70.,decision_at=70.)
    assert not command.freeze_feedback,command.reason
    assert candidate.last_terminal_zone_feasible
    assert candidate.last_solve_starts>1
    assert abs(candidate.static_diameter(candidate.last_plan[-1])-64.)<=1.+1e-6
    assert all(candidate.domain.contains(q) for q in candidate.last_plan)
    assert command.mpc_horizon_s>=candidate.adapter.tau*3+candidate.adapter.delay
    assert c._workpoint_grid is None and c._last_frame_id is None


def test_failed_numeric_optimization_uses_checked_hold_and_reports_failure(monkeypatch):
    import backend.pid_control.predictive_feedback as module
    c=predictive()
    def broken(*args,**kwargs):raise ValueError('explicit solver failure')
    monkeypatch.setattr(module,'minimize',broken)
    candidate,command=c.propose_at(measurement(),window_start=60.,window_end=70.,decision_at=70.)
    assert not command.freeze_feedback
    assert (command.q1,command.q2)==(60.,22.)
    assert candidate.evidence['feasible_incumbent_used']
    assert candidate.evidence['solver_errors']==['explicit solver failure']
    assert candidate.last_observation_end==70.


def test_malformed_actuation_profile_cannot_fall_back_to_unencoded_hardware_request():
    c=predictive();c.actuation_profiles=[]
    candidate,command=c.propose_at(measurement(),window_start=60.,window_end=70.,decision_at=70.)
    assert command.freeze_feedback
    assert candidate._proposal is None and c._last_frame_id is None


def test_opposite_short_term_response_does_not_latch_global_guidance(monkeypatch):
    c=predictive();c.global_workpoint_search=True
    c.history.commit(AppliedInput('verified-step',65.,62.,22.))
    monkeypatch.setattr(c,'predict_window',lambda start,end:75.2)
    for i,value in enumerate([73.5,73.,72.5]):
        c,command=c.propose_at(measurement(current_q1=62.,current_diameter_um=value,
            target_diameter_um=71.,frame_id=i+1),window_start=70.+10*i,
            window_end=80.+10*i,decision_at=80.+10*i)
        assert not command.freeze_feedback,command.reason
        assert not c.evidence['response_guard']['active']
        assert not c.evidence['response_guard']['requires_new_baseline']
        assert c.evidence['response_guard']['diagnostic_only']
    assert c.last_feedback['residual_smoothing_periods']==3
    assert c.last_feedback['control_residual_um']==pytest.approx(-2.2)


def test_nonmonotone_feedback_median_retains_raw_outlier(monkeypatch):
    c=predictive();c.global_workpoint_search=True
    monkeypatch.setattr(c,'predict_window',lambda start,end:75.)
    for i,value in enumerate([75.,78.,75.1]):
        c,command=c.propose_at(measurement(current_diameter_um=value,target_diameter_um=77.,frame_id=i+1),
            window_start=60.+10*i,window_end=70.+10*i,decision_at=70.+10*i)
        assert not command.freeze_feedback
    assert c.last_feedback['control_residual_um']==pytest.approx(.1)
    assert [row[1] for row in c.residual_history.rows][-3:]==pytest.approx([0.,3.,.1])
