from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from backend.optimization.wide_range import FlowDomain
from backend.pid_control.predictive_feedback import PredictiveFeedbackController
from backend.pid_control.workpoint import assess_static_authority
from test_commissioning_mpc import controller
from test_online_historical_trial import transaction_session
from test_settled_response import window


def test_static_authority_distinguishes_model_range_and_command_budget():
    class Plant:
        domain=FlowDomain(20.,200.,5.,25.,225.,1.)
        def static_diameter(self,q):return 50.+.2*q[0]+.1*q[1]
    full=assess_static_authority(Plant(),75.,(50.,20.))
    short=assess_static_authority(Plant(),75.,(50.,20.),maximum_moves=2)
    assert full['target_in_numerical_range']
    assert not short['target_in_numerical_range']
    assert short['predicted_max_um']==pytest.approx(62.6)
    assert full['predicted_max_um']==pytest.approx(92.5)
    assert not full['physical_reachability_established']
    with pytest.raises(ValueError):assess_static_authority(Plant(),75.,(50.,20.),maximum_moves=-1)


@pytest.mark.parametrize('already_at_target',[False,True])
def test_online_search_hands_current_measured_workpoint_to_mpc_without_resetting_pump(
        transaction_session,already_at_target):
    worker,clock=transaction_session
    worker.args=SimpleNamespace(max_block_seconds=720.,width_um=50.,depth_um=50.,
        controller='workpoint-mpc',target_um=72.5,experimental_authorized=True,
        single_response=False,max_search_moves=2)
    domain=FlowDomain(20.,200.,5.,25.,225.,1.)
    worker.plan['flow_plan'].update(experimental_domain=asdict(domain),historical_hull_limits_exploration=False,
        q1_allowed_range_ul_min=[20.,200.],q2_allowed_range_ul_min=[5.,25.],
        max_step_ul_min=1.,total_flow_max_ul_min=225.)
    worker.adapter=controller().adapter;worker.source_model='synthetic-only'
    worker._wait_live=lambda duration:clock.__setitem__(0,clock[0]+duration)
    worker._verify_running=lambda:None
    origins=[];saved={}
    worker._write_json=lambda name,value:saved.update({name:value})
    writes=[]
    original_update=worker.pump.update_flow_while_running
    def update(*q):
        writes.append(q)
        return original_update(*q)
    worker.pump.update_flow_while_running=update
    def current_periods():
        if not origins:return []
        q1,q2,start=origins[-1];count=int((clock[0]-start)//10)
        if count<=0:return []
        mean=72.5 if already_at_target or len(origins)>1 else 67.
        return [dict(window((q1,q2),mean,start+10*i,len(origins))['periods'][0],index=i)
                for i in range(max(0,count-12),count)]
    worker.sink=SimpleNamespace(observer=SimpleNamespace(scale=1.5,
        set_workpoint=lambda *args:origins.append(args),periods=current_periods,
        snapshot=lambda:dict(valid=True,processed_frame_id=int(clock[0]*100))))
    worker._run_segments()
    handoff=saved['workpoint_handoff.json']
    assert handoff['handoff_completed']
    assert isinstance(worker.controller,PredictiveFeedbackController)
    assert handoff['search_transactions']==(0 if already_at_target else 1)
    assert handoff['pump_write_during_handoff'] is False
    flows=handoff['workpoint_flows_ul_min']
    assert worker.controller.history.records[0].q1==flows[0]
    assert worker.controller.history.records[0].q2==flows[1]
    assert worker.controller.anchor.q1==flows[0]
    assert worker.controller.anchor.q2==flows[1]
    handoff_epoch=2 if already_at_target else 3
    assert tuple(origins[handoff_epoch-1][:2])==tuple(flows)
    assert saved['trial_result.json']['final_steady_qualified']
    if not already_at_target:
        assert tuple(flows)!= (50.,20.)
        assert len(saved['workpoint_search_solves.json']['solves'])==1
        assert writes[0]==tuple(flows)


def test_handoff_does_not_accept_target_label_in_place_of_source_measurements(transaction_session):
    from backend.pid_control.wide_range import WideRangeController
    worker,clock=transaction_session
    old=controller()
    worker.controller=WideRangeController(old.config,old.adapter,old.anchor,10.,
        experiment_id='test',model_source='synthetic',experimental_authorized=True)
    worker.args=SimpleNamespace(target_um=72.5)
    source=window((60.,22.),67.,0.,1)
    source['metrics']['mean_um']=72.5
    clock[0]=70.
    with pytest.raises(ValueError,match='mismatch'):
        worker._handoff_workpoint(source,(60.,22.),420.,[])


def test_handoff_rejects_stop_before_controller_replacement(transaction_session):
    from backend.pid_control.wide_range import WideRangeController
    from tools.plant_flow_transient_capture import CaptureLifecycleError
    worker,_=transaction_session
    old=controller()
    worker.controller=WideRangeController(old.config,old.adapter,old.anchor,10.,
        experiment_id='test',model_source='synthetic',experimental_authorized=True)
    worker.args=SimpleNamespace(target_um=72.5)
    (worker.output_dir/'STOP').write_text('stop')
    with pytest.raises(CaptureLifecycleError,match='superseded'):
        worker._handoff_workpoint(window((60.,22.),72.5,0.,1),(60.,22.),420.,[])
    assert isinstance(worker.controller,WideRangeController)
