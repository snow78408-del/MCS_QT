from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest

from backend.pid_control.action_gears import first_action_vertices,select_action_gear
from backend.pid_control.model_observer import OutputModelObserver
from backend.pid_control.restart_response import RestartResidualModel
from backend.pid_control.response_path import ObservedResponsePath
from test_predictive_feedback import predictive
from test_commissioning_mpc import measurement


@pytest.mark.parametrize('gap,name,minimum,maximum',[
    (.5,'fine',0.,1.),(1.,'fine',0.,1.),(1.01,'medium',1.,6.),
    (3.,'medium',1.,6.),(3.01,'coarse',3.,6.),(-7.,'coarse',3.,6.)])
def test_error_bands_select_action_range(gap,name,minimum,maximum):
    gear=select_action_gear(gap,gap,6.,1.,False)
    assert (gear.name,gear.minimum_step,gear.maximum_step)==(name,minimum,maximum)


def test_pending_command_can_finish_response_without_measured_error_forcing_another_step():
    gear=select_action_gear(6.,.5,6.,1.,True)
    assert gear.name=='await_response' and gear.minimum_step==0.
    assert select_action_gear(6.,.5,6.,1.,False).name=='coarse'
    assert select_action_gear(6.,4.,6.,1.,True).name=='coarse'


def geared():
    c=predictive(minimum_prediction_horizon_s=360.)
    c.error_gears=True;c.model_observer=OutputModelObserver()
    c.domain=replace(c.domain,max_step=6.)
    c.restart_model=RestartResidualModel(-1.5,60.)
    return c


def test_large_gap_selects_real_coarse_first_action_and_mpc_owns_the_result():
    c=geared()
    candidate,cmd=c.propose_at(measurement(target_diameter_um=82.),
        window_start=60.,window_end=70.,decision_at=70.)
    assert not cmd.freeze_feedback,cmd.reason
    evidence=candidate.evidence['planned_restart_evaluation']
    assert evidence['gear']['name']=='coarse'
    assert 3.-1e-7<=max(abs(cmd.q1-60.),abs(cmd.q2-22.))<=6.+1e-7
    assert evidence['move_cost']<evidence['hold_cost']
    assert not evidence['future_only_improvement_credited']
    assert cmd.p_term==cmd.i_term==0.
    assert len(c.history.records)==len(candidate.history.records)==1


def test_flat_curve_never_moves_just_to_satisfy_the_coarse_gear():
    c=geared();c.adapter.coefficients[:]=0.
    c.last_plan=tuple((63.,22.) for _ in range(c.settings.horizon))
    candidate,cmd=c.propose_at(measurement(target_diameter_um=82.),
        window_start=60.,window_end=70.,decision_at=70.)
    assert not cmd.freeze_feedback
    assert (cmd.q1,cmd.q2)==(60.,22.)
    e=candidate.evidence['planned_restart_evaluation']
    assert e['decision_reason']=='no_improving_immediate_action_in_declared_model_domain'
    np.testing.assert_allclose(candidate.last_plan,np.tile([60.,22.],(c.settings.horizon,1)))


def test_fine_gear_retains_small_corrections():
    c=geared()
    candidate,cmd=c.propose_at(measurement(target_diameter_um=75.8),
        window_start=60.,window_end=70.,decision_at=70.)
    assert not cmd.freeze_feedback
    assert candidate.evidence['planned_restart_evaluation']['gear']['name']=='fine'
    assert max(abs(cmd.q1-60.),abs(cmd.q2-22.))<=1.+1e-7


def test_step_polygon_respects_local_path_and_original_domain():
    c=geared();flow=np.array([60.,22.])
    path=ObservedResponsePath(origin=tuple(flow),offset=(6.,2.),diameter_change_um=1.,
        coordinate_bounds=(-.2,1.),tube_ul_min=.1,source='synthetic')
    vertices=first_action_vertices(flow,c.domain,path,6.)
    assert len(vertices)>=3
    for q in vertices:
        assert c.domain.contains(q) and path.contains(q)
        assert np.max(abs(q-flow))<=6.+1e-7


def test_coarse_gear_can_use_short_remaining_headroom_without_leaving_path():
    c=geared();flow=np.array([60.,22.])
    c.response_path=ObservedResponsePath(origin=tuple(flow),offset=(1.,.5),diameter_change_um=1.,
        coordinate_bounds=(0.,1.),tube_ul_min=.1,source='synthetic')
    c.path_correction=8.
    candidate,cmd=c.propose_at(measurement(target_diameter_um=82.),
        window_start=60.,window_end=70.,decision_at=70.)
    assert not cmd.freeze_feedback,cmd.reason
    for q in candidate.last_plan:assert c.response_path.contains(q)
    e=candidate.evidence['planned_restart_evaluation']
    assert e['selected']=='move'
    assert e['boundary_limited']
    assert e['actual_first_step_ul_min']<e['gear']['minimum_step']


def test_deferred_first_hold_cannot_borrow_future_movement_benefit(monkeypatch):
    import backend.pid_control.predictive_feedback as module
    from scipy.optimize import OptimizeResult
    c=geared();flow=np.array([60.,22.]);n=c.settings.horizon
    future=flow.copy()
    future[1]=min(c.domain.upper[1],flow[1]+6) if c.static_gradient(flow)[1]>0 else max(c.domain.lower[1],flow[1]-6)
    plan=np.vstack((flow,np.tile(future,(n-1,1))))
    moves=np.diff(np.vstack((flow,plan)),axis=0).ravel()
    monkeypatch.setattr(module,'minimize',lambda *a,**k:OptimizeResult(success=True,x=moves.copy(),nit=1))
    candidate,cmd=c.propose_at(measurement(target_diameter_um=82.),
        window_start=60.,window_end=70.,decision_at=70.)
    assert not cmd.freeze_feedback
    e=candidate.evidence['planned_restart_evaluation']
    assert e['deferred_plans_excluded']>0
    assert not e['future_only_improvement_credited']
    if e['selected']=='hold':
        np.testing.assert_allclose(candidate.last_plan,np.tile(flow,(n,1)))
    else:
        assert np.max(abs(np.asarray(candidate.last_plan)[0]-flow))>=3.-1e-7


def test_encoded_step_is_admitted_after_rounding_and_proposal_does_not_write(monkeypatch):
    from backend.pump_hardware.service import PumpHardwareService
    from backend.pid_control.actuation import preview_encoded
    c=geared();encoder=object.__new__(PumpHardwareService)
    c.actuation_profiles=[encoder._default_channel_params_for_q(i+1,q) for i,q in enumerate((60.,22.))]
    monkeypatch.setattr(PumpHardwareService,'__init__',lambda *a,**k:pytest.fail('hardware construction'))
    candidate,cmd=c.propose_at(measurement(target_diameter_um=82.),
        window_start=60.,window_end=70.,decision_at=70.)
    assert not cmd.freeze_feedback
    np.testing.assert_allclose([cmd.q1,cmd.q2],preview_encoded((cmd.q1,cmd.q2),c.actuation_profiles))
    assert c.domain.contains((cmd.q1,cmd.q2))
    assert 3.-1e-7<=max(abs(cmd.q1-60.),abs(cmd.q2-22.))<=6.+1e-7
    assert candidate.last_plan[0]==pytest.approx((cmd.q1,cmd.q2))
    assert len(candidate.history.records)==1


def test_model_feedback_defaults_to_gears_and_old_numeric_profile_is_compatible():
    from dataclasses import asdict
    from backend.pid_control.predictive_feedback import PredictiveFeedbackController,ResidualFeedbackSettings
    c=predictive()
    kwargs=dict(experiment_id='test',model_source='synthetic',experimental_authorized=True)
    enabled=PredictiveFeedbackController(c.config,c.adapter,c.anchor,c.period,model_feedback=True,**kwargs)
    old=PredictiveFeedbackController(c.config,c.adapter,c.anchor,c.period,**kwargs)
    assert enabled.error_gears and not old.error_gears
    payload=dict(schema='closed-loop-control-profile-v1',experimental_only=True,
        physical_performance_validated=False,settings=asdict(ResidualFeedbackSettings()))
    assert ResidualFeedbackSettings.from_profile(payload)==ResidualFeedbackSettings()


def test_large_flow_in_a_weak_channel_cannot_fake_a_meaningful_coarse_response(monkeypatch):
    import backend.pid_control.predictive_feedback as module
    from scipy.optimize import OptimizeResult
    c=geared();flow=np.array([60.,22.]);n=c.settings.horizon
    c.static_diameter=lambda q:75.+q[1]-22.
    c.static_gradient=lambda q:np.array([0.,1.])
    plan=np.vstack(([63.,22.],np.tile([63.,25.],(n-1,1))))
    moves=np.diff(np.vstack((flow,plan)),axis=0).ravel()
    monkeypatch.setattr(module,'minimize',lambda *a,**k:OptimizeResult(success=True,x=moves.copy(),nit=1))
    candidate,cmd=c.propose_at(measurement(target_diameter_um=82.),
        window_start=60.,window_end=70.,decision_at=70.)
    assert not cmd.freeze_feedback
    e=candidate.evidence['planned_restart_evaluation']
    assert e['small_actions_excluded']>0
    assert e['selected']=='move'
    assert abs(e['actual_first_response_um'])>=.98*e['minimum_first_response_um']-1e-7
    assert cmd.q2!=22.


def test_gears_preserve_nonmonotone_global_route_with_adverse_initial_response():
    from tools.optimize_closed_loop_control import Scenario,baseline_controller
    from backend.pid_control.predictive_feedback import ResidualFeedbackSettings
    scenario=Scenario('nonmonotone',(50.,20.),-3.,30.,0.,1.,.5,20.,0.,5,0.,67.06568,
        (.117754793,-.139573186,-.141915757,.368706885,-.095646442))
    c=baseline_controller(scenario,ResidualFeedbackSettings(minimum_prediction_horizon_s=360.),
        global_workpoint_search=True)
    c.error_gears=True;c.model_observer=OutputModelObserver();c.restart_model=RestartResidualModel(.5,20.)
    candidate,cmd=c.propose_at(measurement(current_q1=50.,current_q2=20.,current_diameter_um=c.baseline_output,
        target_diameter_um=64.),window_start=60.,window_end=70.,decision_at=70.)
    assert not cmd.freeze_feedback,cmd.reason
    assert max(abs(cmd.q1-50.),abs(cmd.q2-20.))>.1
    assert all(candidate.domain.contains(q) for q in candidate.last_plan)
    assert cmd.p_term==cmd.i_term==0.
def test_action_vertices_preserve_strict_gap_below_two_to_one():
    from backend.optimization.wide_range import FlowDomain

    domain = FlowDomain(20.,40.,18.,22.,60.,2.)
    vertices = first_action_vertices(np.array([22.,21.]),domain,None,2.)
    assert vertices
    assert all(domain.contains(flow) for flow in vertices)
    assert min(a/b for a,b in vertices) < 1.02
