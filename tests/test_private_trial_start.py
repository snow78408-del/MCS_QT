from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.optimization.wide_range import FlowDomain
from backend.orchestrator.private_chip import PrivateChipWorkflow, load_live_preparation, validated_start_flows
from backend.pid_control.model_library.models import digest
from tools.run_live_historical_mpc_trial import (
    build_plan, experimental_domain, load_private_trial_adapter, trial_delivery_reserve,
    trial_start_flows, usable_volume_limits,
)
from test_model_library import CONTEXT, seeded_library
import test_online_historical_trial as historical_tests
import test_private_chip_workflow as workflow_tests


@pytest.fixture
def transaction_session(tmp_path):
    return historical_tests.transaction_session.__wrapped__(tmp_path)


@pytest.fixture
def prepared_workflow(tmp_path):
    return workflow_tests.prepared_workflow.__wrapped__(tmp_path)


def test_existing_private_reference_can_export_without_observing_50_20(tmp_path):
    library,key=seeded_library(tmp_path)
    # This fixture predates source-byte verification and uses explicit synthetic origins.
    # Materialize those fixture sources before exercising the actual preparation entry.
    for scope in (None,key):
        records=library.experiments(scope)
        for record in records:
            source=tmp_path/f'{record.record_id}.json'
            source.write_text(json.dumps(dict(synthetic_test_only=True,id=record.record_id)),encoding='utf-8')
    # Use a fresh library so immutable source records retain their original contract.
    from dataclasses import replace
    from backend.pid_control.model_library import ModelLibrary
    from backend.vision.review_dataset import sha256
    other=ModelLibrary(tmp_path/'sourced.sqlite3')
    for scope in (None,key):
        if scope:
            other.create_private(CONTEXT)
        records=[replace(r,source=str(tmp_path/f'{r.record_id}.json'),
                         source_sha256=sha256(tmp_path/f'{r.record_id}.json')) for r in library.experiments(scope)]
        other.add_experiments(records,context_key=scope)
        if scope is None:
            for model in library.models():
                other.add_model(model)
    workflow=PrivateChipWorkflow(other.path)
    workflow.select(key)
    output=tmp_path/'prep.json'
    workflow.export_preparation(output)
    payload=load_live_preparation(output)
    assert payload['schema']=='private-chip-live-preparation-v2'
    assert payload['experiment_start_flows']==[60.,22.]
    args=SimpleNamespace(controller='predictive-feedback',model_feedback=True,residual_model=None,
        response_path=None,private_context=key,model_library=other.path,width_um=50.,depth_um=50.,
        private_preparation_payload=payload)
    adapter=load_private_trial_adapter(args,1.5)
    assert trial_start_flows(args)==(60.,22.) and adapter.supports((60.,22.))


def test_explicit_supported_start_is_frozen_in_preparation(prepared_workflow,tmp_path):
    workflow,_,_=prepared_workflow
    output=tmp_path/'custom.json'
    workflow.export_preparation(output,(55.,21.))
    payload=load_live_preparation(output)
    assert payload['experiment_start_flows']==[55.,21.]
    assert workflow.snapshot()['experiment_start_flows']==[55.,21.]
    with pytest.raises(ValueError,match='共同支持域'):
        workflow.export_preparation(tmp_path/'outside.json',(80.,20.))
    assert not (tmp_path/'outside.json').exists()


def test_old_preparation_format_still_loads_at_50_20(prepared_workflow,tmp_path):
    workflow,_,_=prepared_workflow
    target=tmp_path/'prep.json'
    workflow.export_preparation(target)
    payload=json.loads(target.read_text(encoding='utf-8'))
    payload.pop('preparation_id')
    payload['schema']='private-chip-live-preparation-v1'
    payload['preparation_id']=digest(payload)
    target.write_text(json.dumps(payload),encoding='utf-8')
    assert load_live_preparation(target)['experiment_start_flows']==[50.,20.]


@pytest.mark.parametrize('start',[(20.,20.),(float('nan'),20.),(60.,True),(60.,),[6000.,20.],['60',20.]])
def test_invalid_start_rejected(start):
    with pytest.raises(ValueError,match='起点'):
        validated_start_flows(start)


def test_cli_cannot_override_the_frozen_preparation_start():
    args=SimpleNamespace(start_flows=[50.,20.],private_preparation_payload=dict(experiment_start_flows=[60.,22.]))
    with pytest.raises(ValueError,match='不一致'):
        trial_start_flows(args)


def test_custom_start_enters_domain_and_delivery_reserve():
    domain=FlowDomain(20.,200.,5.,25.,225.,1.)
    default=trial_delivery_reserve(200.,2,domain)
    custom=trial_delivery_reserve(200.,2,domain,(60.,22.))
    assert custom[0]>default[0] and custom[1]>default[1]
    assert trial_delivery_reserve(200.,None,domain,(60.,22.))[0]>trial_delivery_reserve(200.,None,domain)[0]
    available=tuple((a+b)/2 for a,b in zip(default,custom))
    usable_volume_limits((0.,0.),available,200.,2,domain)
    with pytest.raises(ValueError,match='remaining volume'):
        usable_volume_limits((0.,0.),available,200.,2,domain,(60.,22.))
    args=SimpleNamespace(controller='predictive-feedback',start_flows=(60.,22.),q1_min=55.,q1_max=70.,
                         q2_min=20.,q2_max=24.,total_flow_max=94.,max_flow_step=1.)
    assert experimental_domain(args).contains((60.,22.))


def test_custom_start_reaches_baseline_anchor_and_tracking(transaction_session):
    from test_settled_response import window
    from test_commissioning_mpc import controller
    worker,clock=transaction_session
    initial=(60.,22.)
    worker.args=SimpleNamespace(start_flows=initial,max_block_seconds=200.,width_um=50.,depth_um=50.,
        controller='predictive-feedback',target_um=77.,experimental_authorized=True,single_response=False)
    domain=FlowDomain(55.,70.,20.,24.,94.,1.)
    worker.plan['flow_plan'].update(baseline_q1_ul_min=60.,baseline_q2_ul_min=22.,experimental_domain=asdict(domain),
        q1_allowed_range_ul_min=[55.,70.],q2_allowed_range_ul_min=[20.,24.],total_flow_max_ul_min=94.,
        max_step_ul_min=1.,historical_hull_limits_exploration=False)
    worker.adapter=controller().adapter
    worker.source_model='synthetic-only'
    worker._wait_live=lambda duration:clock.__setitem__(0,clock[0]+duration)
    worker._verify_running=lambda:None
    origins=[]
    saved={}
    tracking=[]
    worker._write_json=lambda name,value:saved.update({name:value})
    def periods():
        if not origins or clock[0]<origins[-1][2]+60.:
            return []
        return window(initial,75.,origins[-1][2],1)['periods']
    worker.sink=SimpleNamespace(observer=SimpleNamespace(scale=1.5,set_workpoint=lambda *args:origins.append(args),periods=periods))
    worker._run_predictive_tracking=lambda deadline,current:tracking.append(current)
    worker._run_segments()
    assert worker.controller.anchor.q1==60. and worker.controller.anchor.q2==22.
    assert worker.controller.history.records[0].q1==60.
    assert origins[0][:2]==initial and tracking==[initial]
    assert worker.segment_records[0]['q1_ul_min']==60.


def test_execution_plan_conflict_is_rejected_before_baseline(transaction_session):
    from tools.plant_flow_transient_capture import CaptureLifecycleError
    worker,_=transaction_session
    worker.args=SimpleNamespace(max_block_seconds=200.,start_flows=(60.,22.))
    with pytest.raises(CaptureLifecycleError,match='baseline differs'):
        worker._run_segments()


def test_custom_start_is_archived_with_current_chip_identity(tmp_path,monkeypatch):
    base=dict(apparatus=dict(chip_id='stale-template-chip'),flow_plan={},capture_plan={},termination={},stability_criteria={})
    template=Path('E:/MCS_QT_Data/experiments/live_validation_20261109_round1/baseline_50_20_run01/session_plan.json')
    original=Path.read_text
    def read(path,*args,**kwargs):
        return json.dumps(base) if path==template else original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',read)
    walls=tmp_path/'walls.json'
    walls.write_text(json.dumps(dict(source_image='raw.png')),encoding='utf-8')
    profile=tmp_path/'profile.json'
    profile.write_text('{}',encoding='utf-8')
    args=SimpleNamespace(start_flows=(60.,22.),walls=walls,output=tmp_path/'session',target_um=75.,
        used_oil=0.,used_water=0.,controller='predictive-feedback',q1_min=55.,q1_max=70.,q2_min=20.,q2_max=24.,
        total_flow_max=94.,max_flow_step=1.,max_block_seconds=200.,private_context='example',
        private_model_lineage=dict(chip_id='current-chip'),profile=profile,width_um=50.,depth_um=50.,single_response=False)
    plan=build_plan(args,{},dict(wall_lines=[]),1.5,'TEST')
    assert plan['flow_plan']['baseline_q1_ul_min']==60.
    assert plan['flow_plan']['baseline_q2_ul_min']==22.
    assert plan['apparatus']['chip_id']=='current-chip'
