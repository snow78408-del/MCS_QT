from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest

from backend.optimization.wide_range import FlowDomain,SearchWindow,WideRangeTargetPlanner
from backend.pid_control.config import PIDConfig
from backend.pid_control.wide_range import WideRangeController
from test_commissioning_mpc import controller,measurement
from test_settled_response import window


def domain(step=10.):return FlowDomain(20.,200.,5.,25.,225.,step)


def sample(q,d,source='s0',cv=1.,invalid=0.):
    return SearchWindow(tuple(q),d,.1,cv,invalid,source)


def wide(step=1.,initial=(60.,22.)):
    old=controller()
    anchor=replace(old.anchor,q1=initial[0],q2=initial[1])
    return WideRangeController(PIDConfig(max_flow_change_per_cycle=step),old.adapter,anchor,10.,
        experiment_id='test-wide',model_source='synthetic-only',experimental_authorized=True)


def test_experiment_domain_is_independent_of_historical_support_and_includes40_20():
    c=wide()
    assert not c.adapter.supports((40.,20.))
    assert c.domain.contains((40.,20.))
    assert c.domain.contains((200.,25.)) and c.domain.contains((20.,5.))
    assert c.domain.contains((30.,20.)) and not c.domain.contains((201.,25.))
    pool=c.planner.candidate_pool()
    assert any(np.allclose(q,[20.2,20.]) for q in pool)
    assert all(c.domain.contains(q) for q in pool)


def test_fixed_q2_is_a_finite_scalar_domain_without_manufactured_excitation():
    d = FlowDomain(90., 110., 20., 20., 130., 2.)
    assert d.contains((100., 20.)) and not d.contains((100., 20.01))
    assert np.allclose(d.normalize([[90., 20.], [110., 20.]]), [[0., 0.], [1., 0.]])
    pool = WideRangeTargetPlanner(d).candidate_pool()
    assert np.isfinite(pool).all() and np.all(pool[:, 1] == 20.)
    assert np.array_equal(d.next_step((100., 20.), (110., 20.)), [102., 20.])
    with pytest.raises(ValueError): FlowDomain(100., 100., 20., 20., 130.)


@pytest.mark.parametrize('values',[(20.,19.,5.,25.,225.),(20.,200.,25.,5.,225.),
    (20.,20.1,20.,25.,225.),(20.,200.,5.,25.,10.),(20.,float('nan'),5.,25.,225.)])
def test_invalid_domains_fail_before_any_hardware(values):
    with pytest.raises(ValueError):FlowDomain(*values)


def test_full_domain_transport_is_convex_bounded_and_not_clipped_to_old_hull():
    d=domain(10.)
    assert np.array_equal(d.next_step((50.,20.),(40.,20.)),[40.,20.])
    q=np.array([50.,20.]);goal=np.array([200.,25.])
    for _ in range(15):
        new=d.next_step(q,goal)
        assert d.contains(new) and np.max(abs(new-q))<=10.+1e-8
        q=new
    assert np.allclose(q,goal)
    with pytest.raises(ValueError):d.next_step((50.,20.),(20.,25.))


def test_diameter_model_retargets_without_retraining_or_duplicate_evidence():
    p=WideRangeTargetPlanner(domain())
    for i,(q,d) in enumerate([((40.,20.),72.5),((100.,20.),60.),((150.,20.),55.),((60.,15.),68.)]):
        p.observe(sample(q,d,str(i)))
    count=len(p.windows)
    pool=np.array([[40.1,20.],[100.1,20.],[150.1,20.]])
    a=p.propose(72.5,(50.,20.),candidates=pool)
    b=p.propose(60.,(50.,20.),candidates=pool)
    assert a['goal_flows_ul_min'][0]<60.
    assert b['goal_flows_ul_min'][0]>90.
    assert len(p.windows)==count
    with pytest.raises(ValueError):p.observe(sample((40.,20.),72.5,'0'))


def test_quality_bad_points_are_retained_without_becoming_good_target_points():
    p=WideRangeTargetPlanner(domain())
    p.observe(sample((40.,20.),72.5,'bad',cv=20.,invalid=.5))
    p.observe(sample((100.,20.),60.,'good'))
    proposal=p.propose(72.5,(50.,20.),candidates=np.array([[40.1,20.],[100.1,20.]]))
    assert len(p.windows)==2 and proposal['goal_flows_ul_min'][0]>90.
    assert not proposal['quality_probability_calibrated']


def test_trust_region_has_global_rounds_and_bounded_restarts():
    p=WideRangeTargetPlanner(domain())
    p.observe(sample((50.,20.),65.))
    p.propose(72.5,(50.,20.))
    for i in range(13):p.observe(sample((50.+i,20.),65.,str(i+1)))
    assert p.restarts>=1 and p.trust_length>0
    while len(p.windows)%4:p.observe(sample((80.,20.),65.,str(len(p.windows))))
    assert p.propose(72.5,(50.,20.))['selection']=='global_exploration'


def test_no_baseline_no_command_and_invalid_queries_do_not_become_targets():
    p=WideRangeTargetPlanner(domain())
    with pytest.raises(ValueError):p.propose(72.5,(50.,20.))
    with pytest.raises(ValueError):p.observe(sample((40.,20.),float('nan')))
    p.observe(sample((50.,20.),65.))
    with pytest.raises(ValueError):p.propose(float('nan'),(50.,20.))
    with pytest.raises(ValueError):p.propose(72.5,(50.,20.),candidates=[[20.,25.]])


def test_controller_requires_source_windows_and_preserves_speculative_commit():
    c=wide()
    assert c.update_input(measurement()).freeze_feedback
    c.observe_control_window(window((60.,22.),75.,0.,1),(60.,22.))
    c.observe_control_window(window((60.,22.),75.,0.,1),(60.,22.))
    assert len(c.planner.windows)==1
    candidate,cmd=c.propose_input(measurement())
    assert not cmd.freeze_feedback and cmd.control_owner=='WIDE_RANGE_EXPERIMENT'
    assert c._last_frame_id is None and c.planner.last_proposal=={}
    assert candidate._last_frame_id==1
    assert c.domain.contains((cmd.q1,cmd.q2))
    assert max(abs(cmd.q1-60.),abs(cmd.q2-22.))<=1.+1e-8
    assert not candidate.evidence['historical_hull_limits_exploration']


def test_new_settled_response_outside_historical_hull_updates_global_model():
    c=wide(10.,(50.,20.))
    before=window((50.,20.),67.,0.,1);after=window((40.,20.),72.,155.,2)
    c.observe_control_window(before,(50.,20.))
    result=c.observe_settled_response(before,after,(50.,20.),(40.,20.),
        transaction_started=61.,transaction_completed=65.,not_before=155.)
    assert result['global_model_updated'] and not result['historical_model_supported']
    assert c.anchor.q1==40. and len(c.planner.windows)==2
    assert not c.evidence['formal_mpc_qualified']
    with pytest.raises(ValueError):
        c.observe_settled_response(before,after,(50.,20.),(40.,20.),
            transaction_started=61.,transaction_completed=65.,not_before=155.)


def test_deadband_and_invalid_feedback_are_holds_not_global_exploration():
    c=wide();c.observe_control_window(window((60.,22.),75.,0.,1),(60.,22.))
    cmd=c.update_input(measurement(target_diameter_um=75.))
    assert (cmd.q1,cmd.q2)==(60.,22.) and cmd.control_mode=='WIDE_HOLD'
    assert c.update_input(measurement()).freeze_feedback
    for change in [dict(vision_valid=False),dict(pump_communication_ok=False),dict(system_running=False),
                   dict(measurement_noise_est=10.),dict(current_q1=70.)]:
        assert c.update_input(replace(measurement(),frame_id=2,**change)).freeze_feedback


def test_old_overlapping_or_different_workpoint_windows_are_not_new_model_data():
    c=wide();c.observe_control_window(window((60.,22.),75.,0.,1),(60.,22.))
    with pytest.raises(ValueError):c.observe_control_window(window((60.,22.),75.,10.,1),(60.,22.))
    with pytest.raises(ValueError):c.observe_control_window(window((61.,22.),75.,100.,2),(61.,22.))
    assert len(c.planner.windows)==1
    c.reset()
    assert len(c.planner.windows)==0 and c._last_frame_id is None


def test_low_ratio_domain_retains_encoded_flow_gap():
    d = FlowDomain(30., 39., 20., 20., 60., 1.)
    assert d.contains((30., 20.))
    assert d.contains(d.next_step((30., 20.), (39., 20.)))
    edge = FlowDomain(20., 40., 20., 20., 60.)
    assert edge.contains((20.2, 20.))
    assert not edge.contains((20., 20.))
    assert not edge.contains((20.1, 20.))
