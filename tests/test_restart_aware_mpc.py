from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest

from backend.pid_control.restart_response import RestartResidualModel
from test_predictive_feedback import predictive
from test_commissioning_mpc import measurement


def test_smooth_restart_activity_has_correct_derivative_and_zero_noop():
    m=RestartResidualModel(-1.5,60.)
    moves=np.array([[0.,0.],[.1,-.2],[2.,1.]])
    activity,gradient=m.activity(moves)
    assert activity[0]==0. and not gradient[0].any()
    for row in range(len(moves)):
        for axis in range(2):
            h=np.zeros_like(moves);h[row,axis]=1e-6
            finite=(m.activity(moves+h)[0][row]-m.activity(moves-h)[0][row])/2e-6
            assert gradient[row,axis]==pytest.approx(finite,rel=1e-5,abs=1e-7)
    np.testing.assert_allclose(m.kernel(np.array([-1.,0.,60.])),[0.,-1.5,-1.5/np.e])


@pytest.mark.parametrize('amplitude,tau',[(float('nan'),30.),(-6.,30.),(-1.,0.)])
def test_invalid_restart_model_cannot_enter_controller(amplitude,tau):
    with pytest.raises(ValueError):RestartResidualModel(amplitude,tau)


def test_restart_forecast_includes_decay_after_last_plan_even_without_global_search():
    c=predictive()
    c.restart_model=RestartResidualModel(-1.5,60.)
    spacing=c.period+c.settings.restart_exclusion_s+c.dispatch_duration_s
    last_dispatch=c.dispatch_duration_s+(c.settings.horizon-1)*spacing
    assert not c.global_workpoint_search
    assert c.forecast_times()[-1]>=last_dispatch+c.adapter.delay+180.


@pytest.mark.parametrize('global_search',[False,True])
def test_restart_aware_solver_jacobian_matches_finite_difference(monkeypatch,global_search):
    import backend.pid_control.predictive_feedback as module
    c=predictive(minimum_prediction_horizon_s=180.)
    c.global_workpoint_search=global_search
    c.restart_model=RestartResidualModel(-1.5,60.)
    original=module.minimize;checked=[]
    def check(fun,seed,**kwargs):
        point=np.asarray(seed)+np.tile([.13,-.07],c.settings.horizon)
        analytic=kwargs['jac'](point);finite=[]
        for i in range(len(point)):
            h=np.zeros_like(point);h[i]=1e-5
            finite.append((fun(point+h)-fun(point-h))/2e-5)
        np.testing.assert_allclose(analytic,finite,rtol=2e-4,atol=2e-4)
        checked.append(True)
        return original(fun,seed,**kwargs)
    monkeypatch.setattr(module,'minimize',check)
    _,command=c.propose_at(measurement(target_diameter_um=78.),window_start=60.,window_end=70.,decision_at=70.)
    assert checked and not command.freeze_feedback,command.reason


def test_predicted_gap_decides_hold_or_move_without_fixed_step_or_direction_veto():
    c=predictive(minimum_prediction_horizon_s=180.)
    c.config.max_flow_change_per_cycle=6.
    c.domain=replace(c.domain,max_step=6.)
    c.restart_model=RestartResidualModel(-1.5,60.)
    held,small=c.propose_at(measurement(target_diameter_um=75.2),window_start=60.,window_end=70.,decision_at=70.)
    moved,large=c.propose_at(measurement(target_diameter_um=80.),window_start=60.,window_end=70.,decision_at=70.)
    assert not small.freeze_feedback and not large.freeze_feedback
    assert (small.q1,small.q2)==(60.,22.)
    assert max(abs(large.q1-60.),abs(large.q2-22.))>.1
    assert moved.evidence['planned_restart_evaluation']['prospective_restarts_in_prediction']
    assert len(c.history.records)==len(moved.history.records)==1


def test_reported_plan_counts_committed_and_future_restart_pulses_once():
    from backend.pid_control.input_history import AppliedInput
    c=predictive(minimum_prediction_horizon_s=180.)
    c.restart_model=RestartResidualModel(-1.5,60.)
    c.history.commit(AppliedInput('actual',65.,62.,22.))
    current=c.predict_window(70.,80.)
    candidate,cmd=c.propose_at(measurement(current_q1=62.,current_diameter_um=current,target_diameter_um=80.),
        window_start=70.,window_end=80.,decision_at=80.)
    assert not cmd.freeze_feedback,cmd.reason
    times=candidate.forecast_times();plan=np.asarray(candidate.last_plan);flow=np.array([62.,22.])
    spacing=candidate.period+candidate.settings.restart_exclusion_s+candidate.dispatch_duration_s
    changes=np.diff(np.vstack((flow,plan)),axis=0);activity,_=candidate.restart_model.activity(changes)
    activity[0]=float(np.max(abs(changes[0]))>1e-8)
    commits=candidate.dispatch_duration_s+np.arange(len(plan))*spacing
    def curve(relative):
        value=candidate.predict_at(80.+relative)-candidate._committed_restart_residual(80.+relative)
        before=flow
        for at,after in zip(commits,plan):
            value+=(candidate.static_diameter(after)-candidate.static_diameter(before))*candidate._response(relative-at)
            before=after
        kernel=candidate.restart_model.kernel(relative[:,None]-commits)
        return value+np.clip(candidate._committed_restart_residual(80.+relative,bounded=False)+kernel@activity,-5.,5.)
    expected=[]
    for end in times:
        start=end-candidate.period
        edges=np.r_[start,commits[(commits>start)&(commits<end)],end]
        integral=0.
        for a,b in zip(edges,edges[1:]):
            sample=np.linspace(a+1e-8,b-1e-8,10001)
            integral+=np.trapezoid(curve(sample),sample)
        expected.append(integral/candidate.period+cmd.mpc_offset_um)
    np.testing.assert_allclose(cmd.mpc_prediction_um,expected,atol=3e-4)
    assert candidate.evidence['forecast_statistic']=='period_mean'


def test_nonmonotone_global_curve_still_allows_adverse_initial_path():
    from tools.optimize_closed_loop_control import Scenario,baseline_controller
    from backend.pid_control.predictive_feedback import ResidualFeedbackSettings
    s=Scenario('nonmonotone',(50.,20.),-3.,30.,0.,1.,.5,20.,0.,5,0.,67.06568,
        (.117754793,-.139573186,-.141915757,.368706885,-.095646442))
    c=baseline_controller(s,ResidualFeedbackSettings(minimum_prediction_horizon_s=360.),global_workpoint_search=True)
    c.restart_model=RestartResidualModel(.5,20.)
    candidate,cmd=c.propose_at(measurement(current_q1=50.,current_q2=20.,current_diameter_um=c.baseline_output,
        target_diameter_um=64.),window_start=60.,window_end=70.,decision_at=70.)
    assert not cmd.freeze_feedback,cmd.reason
    assert candidate.last_solve_starts>1
    assert max(abs(cmd.q1-50.),abs(cmd.q2-20.))>.01
    assert all(candidate.domain.contains(q) for q in candidate.last_plan)


def test_restart_disturbance_cannot_substitute_for_unresponsive_static_curve():
    c=predictive(minimum_prediction_horizon_s=180.)
    c.adapter.coefficients[:]=0.
    c.restart_model=RestartResidualModel(-1.5,60.)
    c.last_plan=tuple((61.,22.) for _ in range(c.settings.horizon))
    candidate,command=c.propose_at(measurement(target_diameter_um=73.5),
        window_start=60.,window_end=70.,decision_at=70.)
    assert not command.freeze_feedback
    assert (command.q1,command.q2)==(60.,22.)
    assert candidate.evidence['planned_restart_evaluation']['selected']=='hold'


def test_per_solve_cache_does_not_reuse_curve_after_model_change():
    c=predictive();c.restart_model=RestartResidualModel(-1.5,60.)
    first,cmd=c.propose_at(measurement(target_diameter_um=78.),
        window_start=60.,window_end=70.,decision_at=70.)
    assert not cmd.freeze_feedback
    assert max(abs(cmd.q1-60.),abs(cmd.q2-22.))>.1
    first.adapter.coefficients[:]=0.
    # The next solve has a different model. Its old moving trajectory must
    # not retain any cached curve values from the previous observation.
    second,flat=first.propose_at(measurement(target_diameter_um=78.,frame_id=2),
        window_start=70.,window_end=80.,decision_at=80.)
    assert not flat.freeze_feedback
    assert (flat.q1,flat.q2)==(60.,22.)
    np.testing.assert_allclose(flat.mpc_prediction_um,75.,atol=1e-9)
