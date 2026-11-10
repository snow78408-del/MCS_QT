from __future__ import annotations

import copy
import numpy as np
import pytest

from backend.pid_control.response_path import ObservedResponsePath
from backend.pid_control.predictive_feedback import PredictiveFeedbackController
from backend.pid_control.config import PIDConfig
from backend.pid_control.input_history import AppliedInput
from test_commissioning_mpc import controller,measurement
from test_settled_response import window


def record():
    return dict(schema='observed-response-path-v1',experimental_only=True,
        independent_channel_gains_identified=False,source='synthetic scalar joint path',
        before_flows=[60.,22.],after_flows=[54.,18.],
        before_window=window((60.,22.),75.,0.,1),
        after_window=window((54.,18.),73.5,155.,2),
        first_transaction_started_s=61.,last_transaction_completed_s=65.,
        restart_exclusion_s=5.,coordinate_bounds=[-1.2,1.],tube_ul_min=.25)


def path_controller():
    old=controller()
    c=PredictiveFeedbackController(PIDConfig(max_flow_change_per_cycle=6.),
        copy.deepcopy(old.adapter),old.anchor,10.,experiment_id='path-test',
        model_source='synthetic-only',experimental_authorized=True,
        global_workpoint_search=True,response_path=ObservedResponsePath.from_record(record()))
    c.initialize_baseline(window((60.,22.),75.,0.,1),(60.,22.))
    return c


def test_path_uses_one_joint_steady_delta_without_independent_gains():
    c=path_controller()
    assert c.static_diameter((54.,18.))-c.static_diameter((60.,22.))==pytest.approx(-1.5)
    assert c.evidence['observed_response_path']['source']=='synthetic scalar joint path'
    for q in [(60.,22.),(63.,24.)]:
        analytic=c.static_gradient(q)
        for i in range(2):
            h=np.zeros(2);h[i]=1e-4
            numerical=(c.static_diameter(np.asarray(q)+h)-c.static_diameter(np.asarray(q)-h))/(2e-4)
            assert analytic[i]==pytest.approx(numerical,rel=1e-5,abs=1e-5)


@pytest.mark.parametrize('problem',['transient','overlap','invalid','cv','drift','qualification'])
def test_path_rejects_invalid_or_noncausal_evidence(problem):
    r=record()
    if problem=='transient':r['last_transaction_completed_s']=160.
    if problem=='overlap':r['first_transaction_started_s']=30.
    if problem=='invalid':r['after_window']['periods'][1]['invalid_fraction']=.2
    if problem=='cv':
        for p in r['after_window']['periods']:p['cv_percent']=11.
    if problem=='drift':
        for i,p in enumerate(r['after_window']['periods']):p['mean_um']=70.+2*i
    if problem=='qualification':r['independent_channel_gains_identified']=True
    with pytest.raises(ValueError):ObservedResponsePath.from_record(r)


def test_mpc_selects_larger_move_for_larger_predicted_gap_and_holds_inside_zone():
    c=path_controller()
    near,small=c.propose_at(measurement(target_diameter_um=75.2),
        window_start=60.,window_end=70.,decision_at=70.)
    far,large=c.propose_at(measurement(target_diameter_um=76.5),
        window_start=60.,window_end=70.,decision_at=70.)
    assert not small.freeze_feedback and not large.freeze_feedback
    assert np.max(abs(np.array([small.q1,small.q2])-[60.,22.]))<1e-5
    assert np.max(abs(np.array([large.q1,large.q2])-[60.,22.]))>1.
    assert all(far.response_path.contains(q) and far.domain.contains(q) for q in far.last_plan)
    assert np.max(abs(np.diff(np.vstack(([60.,22.],far.last_plan)),axis=0)))<=6.+1e-6
    assert len(c.history.records)==1


def test_path_commit_requires_verified_point_inside_scalar_path():
    c=path_controller()
    candidate,cmd=c.propose_at(measurement(target_diameter_um=76.5),window_start=60.,window_end=70.,decision_at=70.)
    assert not cmd.freeze_feedback
    with pytest.raises(ValueError):candidate.commit_applied('off-path',75.,(cmd.q1,cmd.q2+.5))
    assert len(candidate.history.records)==1
    candidate.commit_applied('verified',75.,(cmd.q1,cmd.q2))
    assert len(candidate.history.records)==2


def test_pending_path_response_changes_prediction_and_next_request():
    c=path_controller()
    c.history.commit(AppliedInput('pending',65.,63.,24.))
    current=c.predict_window(70.,80.)
    candidate,cmd=c.propose_at(measurement(current_q1=63.,current_q2=24.,
        current_diameter_um=current,target_diameter_um=75.),
        window_start=70.,window_end=80.,decision_at=80.)
    assert not cmd.freeze_feedback
    assert len(cmd.mpc_prediction_um)==candidate.settings.horizon
    assert candidate.last_feedback['prediction_residual_um']==pytest.approx(0.)


def test_committed_restart_residual_is_causal_bounded_and_window_aligned():
    from dataclasses import replace
    c=path_controller()
    from backend.pid_control.restart_response import RestartResidualModel
    c.restart_model=RestartResidualModel(-1.5,60.)
    old=c.predict_at(np.array([64.]))[0]
    c.history.commit(AppliedInput('restart',65.,63.,24.))
    assert c.predict_at(np.array([64.]))[0]==old
    base=path_controller();base.history.commit(AppliedInput('restart',65.,63.,24.))
    expected=base.predict_at(np.array([70.]))[0]-1.5*np.exp(-5/60)
    assert c.predict_at(np.array([70.]))[0]==pytest.approx(expected)
    for start,end in [(60.,70.),(70.,80.),(120.,130.)]:
        # Integrate each continuous section independently at the actual commit.
        cuts=[start]+([65.] if start<65.<end else [])+[end]
        integral=0.
        for a,b in zip(cuts,cuts[1:]):
            t=np.linspace(a+1e-7,b-1e-7,10001)
            integral+=np.trapezoid(c.predict_at(t),t)
        assert c.predict_window(start,end)==pytest.approx(integral/(end-start),abs=5e-6)
    assert np.max(abs(c._committed_restart_residual(np.array([70.,100.]))))<=5.


def test_mean_baseline_is_explicit_and_does_not_relax_target_qualification():
    from backend.pid_control.settled_response import _window
    from tools.run_live_historical_mpc_trial import feedback_baseline,qualify
    w=window((60.,22.),75.,0.,1)
    for p in w['periods']:p['cv_percent']=11.
    ready=feedback_baseline(w['periods'])
    assert ready['baseline_feedback_only'] and not ready['steady_cv_requirement_met']
    assert qualify(w['periods']) is None
    with pytest.raises(ValueError):_window(ready,(60.,22.))
    old=controller()
    c=PredictiveFeedbackController(PIDConfig(),copy.deepcopy(old.adapter),old.anchor,10.,
        experiment_id='mean-ready',model_source='synthetic',experimental_authorized=True,use_mean_baseline=True)
    c.initialize_baseline(ready,(60.,22.))
    assert c.baseline_output==75. and not c.evidence['formal_mpc_qualified']
    assert c.evidence['baseline_policy']=='valid_period_means'


@pytest.mark.parametrize('problem',['gap','invalid','drift','nan'])
def test_mean_baseline_still_requires_complete_valid_stable_centres(problem):
    from tools.run_live_historical_mpc_trial import feedback_baseline
    w=window((60.,22.),75.,0.,1)
    if problem=='gap':w['periods'][2]['complete']=False
    if problem=='invalid':w['periods'][2]['invalid_fraction']=.2
    if problem=='drift':
        for i,p in enumerate(w['periods']):p['mean_um']=65.+i*2
    if problem=='nan':w['periods'][2]['cv_percent']=float('nan')
    assert feedback_baseline(w['periods']) is None
