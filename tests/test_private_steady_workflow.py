import hashlib
import math
import json
from dataclasses import asdict

import pytest

from backend.orchestrator.private_chip import PrivateChipWorkflow
from backend.pid_control.model_library.models import ChipContext
from backend.pid_control.model_library.steady_specialization import SteadyNode, train_framework


def test_private_steady_model_uses_public_workflow_and_rechecks_originals(tmp_path):
    files, nodes = {}, []
    for q in (40.,60.,90.):
        path = tmp_path/f'{q}.png'
        path.write_bytes(f'original{q}'.encode())
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        files[sha] = str(path)
        nodes.append(SteadyNode('chip','L/W',(q,20.),math.exp(.8+.003*q),.01,
                               (sha,),'reviewed_optical_candidate'))
    framework = train_framework([nodes])
    workflow = PrivateChipWorkflow(tmp_path/'library.sqlite')
    workflow.create(ChipContext('chip','L/W',{'source':'offline'}))
    result = workflow.specialize_steady(framework,nodes,files)
    controller = workflow.offline_steady_controller(result['archive_id'])
    plan = controller.plan(2.7,2.8,70.)
    assert plan['response_delay_assumptions_s'] == [0.,10.,20.]
    assert plan['execute'] is False
    assert workflow.snapshot()['stage'] == 'steady_model_ready_for_offline_control'
    assert not workflow.snapshot()['hardware_started']
    delayed = workflow.offline_steady_controller(result['archive_id'],response_delays_s=(0.,10.,20.))
    delayed_plan = delayed.plan_for_flow(2.7,2.8,[70.,20.])
    assert delayed_plan['response_delay_assumptions_s'] == [0.,10.,20.]
    assert delayed_plan['measurement_review']['enabled']
    assert not delayed_plan['execute']
    legacy = workflow.offline_steady_controller(result['archive_id'],response_delays_s=(0.,))
    assert legacy.response_delays_s == (0.,)
    nonadaptive = workflow.offline_steady_controller(result['archive_id'],adaptive=False)
    assert nonadaptive.online is None
    assert nonadaptive.response_delays_s == (0.,)
    aligned = workflow.offline_steady_controller(result['archive_id'],step_s=7.)
    assert aligned.response_delays_s == (0.,14.,21.)
    campaign = tmp_path/'campaign.json'
    campaign.write_text(json.dumps(dict(schema='private-chip-steady-campaign-v1',shared=framework,
        nodes=[asdict(n) for n in nodes],source_files=files)),encoding='utf-8')
    assessment = workflow.import_dynamic_campaign(campaign)
    assert assessment['report']['offline_control_ready']
    assert assessment['report']['status'] == 'steady_differentiated'
    assert not assessment['report']['live_control_ready']
    path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='来源图像'):
        workflow.offline_steady_controller(result['archive_id'])
    workflow.create(ChipContext('other','L/W',{'source':'offline'}))
    assert workflow.snapshot()['steady_model_archive'] is None
    with pytest.raises(ValueError,match='找不到'):
        workflow.offline_steady_controller(result['archive_id'])


def test_next_chip_uses_and_evolves_archived_framework_without_manual_matching(tmp_path):
    workflow=PrivateChipWorkflow(tmp_path/'library.sqlite')
    nodes=[]
    files={}
    for chip in ('a','b'):
        current=[]
        for q in (40.,60.,90.):
            path=tmp_path/f'{chip}_{q}.png'
            path.write_bytes(f'original-{chip}-{q}'.encode())
            fingerprint=hashlib.sha256(path.read_bytes()).hexdigest()
            files[fingerprint]=str(path)
            current.append(SteadyNode(chip,'L/W',(q,20.),2.+q/100.,.01,
                                     (fingerprint,),'reviewed_optical_candidate'))
        nodes.append(current)
    framework=train_framework([nodes[0]])
    for index,chip in enumerate(('a','b')):
        workflow.create(ChipContext(chip,'L/W',{'source':'offline'}))
        payload=dict(schema='private-chip-steady-campaign-v1',nodes=[asdict(n) for n in nodes[index]],source_files=files)
        if index==0:
            payload['shared']=framework
        campaign=tmp_path/f'{chip}.json'
        campaign.write_text(json.dumps(payload),encoding='utf-8')
        result=workflow.import_dynamic_campaign(campaign)
        assert result['report']['offline_control_ready']
    assert result['framework_feedback']['changed']
    assert result['framework_feedback']['reason']=='private_data_absorbed_without_quality_promotion'


def test_crossing_sweep_feedback_reuses_existing_node_in_new_task(tmp_path):
    workflow=PrivateChipWorkflow(tmp_path/'library.sqlite')
    workflow.create(ChipContext('cross','L/W',{'source':'offline'}))
    nodes=[]
    files={}
    for q1,q2 in ((50.,20.),(70.,20.),(90.,20.),(70.,25.)):
        path=tmp_path/f'{q1}_{q2}.png'
        path.write_bytes(f'{q1}-{q2}'.encode())
        fingerprint=hashlib.sha256(path.read_bytes()).hexdigest()
        files[fingerprint]=str(path)
        nodes.append(SteadyNode('cross','L/W',(q1,q2),2.+q1/100.,.01,
            (fingerprint,),'reviewed_optical_candidate'))
    framework=train_framework([nodes[:3]])
    first=workflow.specialize_steady(framework,nodes[:3],files)
    water=workflow.specialize_steady(framework,[nodes[1],nodes[3]],files)
    assert water['framework_feedback']['changed']
    assert water['framework_feedback']['generation']!=first['framework_feedback']['generation']
    assert workflow.offline_steady_controller(water['archive_id']).model['control_axis']==1
