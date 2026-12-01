from __future__ import annotations

from dataclasses import asdict, replace
from copy import deepcopy
import hashlib
import json
import math
from types import SimpleNamespace

import pytest

from backend.orchestrator.private_chip import PrivateChipWorkflow, load_live_preparation, latest_dynamic_archive
from backend.pid_control.config import PIDConfig
from backend.pid_control.historical_adapter import MeasurementAnchor
from backend.pid_control.model_library import ChipContext, ModelLibrary
from backend.pid_control.model_library import differentiated_dynamics as dd
from backend.pid_control.model_library.differentiated_bridge import DifferentiatedResponseAdapter
from backend.pid_control.models import PIDInput
from test_differentiated_dynamics import record
from test_settled_response import window
from tools.run_live_historical_mpc_trial import load_private_trial_adapter, make_controller, period_measurement_noise


@pytest.fixture
def campaign(tmp_path):
    source = tmp_path/'synthetic-protocol.json'
    source.write_text('synthetic unit-test source, not physical data')
    sources = {str(source): hashlib.sha256(source.read_bytes()).hexdigest()}
    training = [replace(record(f'old{i}',f'old{i}-{j}',before=(55.,20.),after=(q,20.),gain=.1+.1*i),source_sha256=sources)
                for i in range(3) for j,q in enumerate([50.,60.])]
    shared = dd.train_framework(training)
    calibration = [replace(record('new',f'a{i}',after=((90. if i%2==0 else 110.),20.)),source_sha256=sources) for i in range(6)]
    validation = [replace(record('new','validation',after=(105.,20.)),source_sha256=sources)]
    workflow = PrivateChipWorkflow(tmp_path/'library.sqlite3')
    context = ChipContext('new',calibration[0].measurement_domain,dict(fluid='synthetic-test'),(1.5,50.,50.))
    workflow.create(context)
    payload = dict(schema='private-chip-differentiation-campaign-v1',shared=shared,
                   calibration=list(map(asdict,calibration)),validation=list(map(asdict,validation)))
    path = tmp_path/'campaign.json';path.write_text(json.dumps(payload))
    return workflow, context, path, source


def controller(campaign, *, priority_control=None):
    workflow, context, path, _ = campaign
    report = workflow.import_dynamic_campaign(path)
    assert report['status']['stage']=='model_ready_for_experimental_preflight'
    library = ModelLibrary(workflow.database)
    adapter = DifferentiatedResponseAdapter(latest_dynamic_archive(library, context.key),context)
    anchor = MeasurementAnchor(100.,20.,50.,1.5,50.,50.,context.measurement_domain,'synthetic test baseline')
    cfg = PIDConfig(q1_min=90.,q1_max=110.,q2_min=20.,q2_max=20.,total_flow_max=130.,max_flow_change_per_cycle=5.)
    result = make_controller('predictive-feedback',cfg,adapter,anchor,10.,experiment_id='control',
                            model_source='synthetic frozen model',experimental_authorized=True,
                            **({'priority_control':priority_control} if priority_control is not None else {}))
    result.initialize_baseline(window((100.,20.),anchor.diameter(50.),0.,1),(100.,20.))
    return result


def item(c,frame=1):
    return PIDInput(c.anchor.diameter(48.5),c.baseline_output,100.,20.,10.,frame,True,True,droplet_count=100)


def test_differentiation_exports_and_loads_without_any_legacy_shared_model(campaign,tmp_path):
    workflow,context,path,_=campaign
    workflow.import_dynamic_campaign(path)
    assert ModelLibrary(workflow.database).models()==[]
    output=tmp_path/'preparation.json'
    payload=workflow.export_preparation(output,[100.,20.])['preparation']
    assert load_live_preparation(output)==payload
    args=SimpleNamespace(controller='predictive-feedback',model_feedback=True,residual_model=None,response_path=None,
        private_context=context.key,model_library=workflow.database,width_um=50.,depth_um=50.,
        private_preparation_payload=payload)
    adapter=load_private_trial_adapter(args, 1.5, require_private_parameters=True)
    assert isinstance(adapter,DifferentiatedResponseAdapter) and adapter.supports([100.,20.])
    assert args.private_model_lineage['private_version']==payload['selected_version']


@pytest.mark.parametrize('use_historical_parameters', [False, True])
def test_automatic_shared_archive_is_used_and_rechecked_at_live_preflight(campaign, tmp_path,
                                                                        use_historical_parameters):
    from backend.pid_control.model_library.trajectory_learning import RecordedSequence

    workflow, context, path, _ = campaign
    payload = json.loads(path.read_text())
    history_file = tmp_path / 'distinct-historical-source.json'
    history_file.write_text('historical training evidence for this test')
    training = [replace(RecordedSequence(**s),
                        source_sha256={str(history_file): hashlib.sha256(history_file.read_bytes()).hexdigest()})
                for s in payload.pop('shared')['training_sequences']]
    library = ModelLibrary(workflow.database)
    archive_id = library.archive(dict(kind='shared_dynamic_framework_generation',
                                      framework=dd.train_framework(training)))
    if use_historical_parameters:
        payload['use_historical_parameters'] = True
    path.write_text(json.dumps(payload))
    report = workflow.import_dynamic_campaign(path)['report']
    assert report['dynamic_structure']['source_archive_id'] == archive_id
    expected = dd.SHARED_ADAPTED_PARAMETER_SOURCE if use_historical_parameters else dd.PRIVATE_PARAMETER_SOURCE
    assert report['dynamic_structure']['parameter_source'] == expected
    archived = latest_dynamic_archive(library, context.key)
    assert bool(archived['historical_captures']) is use_historical_parameters
    assert report['validation']['passed']
    exported = workflow.export_preparation(tmp_path / 'prior-preparation.json')['preparation']
    args = SimpleNamespace(controller='predictive-feedback', model_feedback=True, residual_model=None,
        response_path=None, private_context=context.key, model_library=library.path,
        width_um=50., depth_um=50., private_preparation_payload=exported)
    assert load_private_trial_adapter(args, 1.5, require_private_parameters=True).supports((100., 20.))
    if use_historical_parameters:
        history_file.write_text('modified historical data')
        with pytest.raises(ValueError, match='recorded source changed'):
            load_private_trial_adapter(args, 1.5, require_private_parameters=True)


def test_runtime_moves_and_only_verified_readback_becomes_committed_history(campaign):
    c=controller(campaign)
    candidate,command=c.propose_at(item(c),window_start=70.,window_end=80.,decision_at=82.)
    assert not command.freeze_feedback and command.q1>100 and command.q2==20
    assert len(c.history.records)==len(candidate.history.records)==1
    with pytest.raises(ValueError,match='readback'):
        candidate.commit_applied('bad',81.,[command.q1,command.q2])
    assert len(candidate.history.records)==1
    candidate.commit_applied('ok',85.,[command.q1,command.q2])
    assert candidate.history.records[-1].committed_at_s==85 and len(c.history.records)==1
    assert candidate._sequence().inputs[-1]['at_s']==25.
    assert command.mpc_prediction_um and candidate.evidence['applied_commands']==1


def test_short_acquisition_window_reaches_private_mpc_with_its_real_duration(campaign, monkeypatch):
    c = controller(campaign)
    original = dd.predict
    durations = []

    def predict(*args, **kwargs):
        durations.append(kwargs.get('window_s', 10.))
        return original(*args, **kwargs)

    monkeypatch.setattr(dd, 'predict', predict)
    candidate, command = c.propose_at(item(c), window_start=70., window_end=71.5, decision_at=73.)
    assert not command.freeze_feedback and command.q1 > 100.
    assert durations[:2] == [1.5, 1.5]
    assert candidate.last_observation_end == 71.5
    assert candidate.last_proposal['measurement_window_s'] == 1.5
    assert candidate.last_proposal['first_prediction_end_s'] == 21.5


@pytest.mark.parametrize('case',['vision','communication','stale','unverified','restart'])
def test_runtime_holds_on_bad_source_or_lifecycle_evidence(campaign,case):
    c=controller(campaign);i=item(c);start,end,now=70.,80.,81.
    if case=='vision':i.vision_valid=False
    if case=='communication':i.pump_communication_ok=False
    if case=='stale':start,end,now=50.,60.,61.
    if case=='unverified':i.current_q1=101.
    if case=='restart':start,end,now=60.,70.,71.
    candidate,cmd=c.propose_at(i,window_start=start,window_end=end,decision_at=now)
    assert cmd.freeze_feedback and len(candidate.history.records)==1


def test_source_tampering_and_private_geometry_mismatch_rejected_before_devices(campaign,tmp_path):
    workflow,context,path,source=campaign
    workflow.import_dynamic_campaign(path)
    archive=latest_dynamic_archive(ModelLibrary(workflow.database),context.key)
    with pytest.raises(ValueError,match='geometry'):
        DifferentiatedResponseAdapter(archive,replace(context,geometry=None))
    source.write_text('changed')
    with pytest.raises(ValueError,match='source'):
        workflow.export_preparation(tmp_path/'bad.json',[100.,20.])


def test_unreviewed_frozen_models_keep_the_existing_offline_policy(campaign, monkeypatch):
    from backend.pid_control.model_library.models import digest
    from backend.pid_control.model_library.trajectory_learning import RecordedSequence
    c = controller(campaign)
    workflow,context,_,_ = campaign
    archive = deepcopy(latest_dynamic_archive(ModelLibrary(workflow.database),context.key))
    for key in ('private_dynamic_refinement', 'private_dynamic_review', 'parameter_source'):
        archive['model'].pop(key,None)
    archive['model'].pop('version')
    archive['model']['version'] = digest(archive['model'])
    # Reproduce independent validation for this immutable legacy-version fixture.
    assert dd.validate(archive['model'],[RecordedSequence(**s) for s in archive['validation_captures']])['passed']
    adapter = DifferentiatedResponseAdapter(archive,context)
    legacy = make_controller('predictive-feedback',c.config,adapter,c.anchor,10.,experiment_id='legacy-control',
        model_source='source-bound legacy fixture',experimental_authorized=True)
    assert legacy.priority_control is False
    assert legacy.evidence['priority_control']['activation']=='legacy_frozen_model_without_dynamic_review'
    monkeypatch.setattr('backend.orchestrator.private_chip.latest_dynamic_archive', lambda *_: archive)
    args = SimpleNamespace(controller='predictive-feedback', model_feedback=True, private_context=context.key,
                           model_library=workflow.database)
    with pytest.raises(ValueError, match='历史先验'):
        load_private_trial_adapter(args, 1.5, require_private_parameters=True)


def test_validated_private_fit_enables_priorities_without_optional_refinement(campaign):
    from backend.pid_control.model_library.models import digest

    c = controller(campaign)
    workflow, context, _, _ = campaign
    archive = deepcopy(latest_dynamic_archive(ModelLibrary(workflow.database), context.key))
    for key in ('private_dynamic_refinement', 'private_dynamic_review', 'version'):
        archive['model'].pop(key, None)
    archive['model']['version'] = digest(archive['model'])
    adapter = DifferentiatedResponseAdapter(archive, context)
    result = make_controller('predictive-feedback', c.config, adapter, c.anchor, 10.,
                             experiment_id='new-control', model_source='private-only fixture',
                             experimental_authorized=True)
    assert result.priority_control
    assert result.evidence['priority_control']['activation'] == 'independently_validated_private_calibration'


def test_reset_discards_pending_proposal_and_requires_fresh_baseline(campaign):
    c=controller(campaign)
    candidate,cmd=c.propose_at(item(c),window_start=70.,window_end=80.,decision_at=81.)
    assert candidate._proposal is not None
    candidate.reset()
    _,cmd=candidate.propose_at(item(c),window_start=90.,window_end=100.,decision_at=101.)
    assert cmd.freeze_feedback and not candidate.history.records


@pytest.mark.parametrize('improving', [True,False])
def test_priority_feedback_waits_for_persistent_out_of_band_stagnation(campaign, improving):
    c = controller(campaign,priority_control=True)
    c.config.diameter_deadband = .05
    target = c.anchor.diameter(49.)
    first = PIDInput(target,c.baseline_output,100.,20.,10.,1,True,True,droplet_count=100)
    c,command = c.propose_at(first,window_start=70.,window_end=80.,decision_at=82.)
    assert not command.freeze_feedback
    c.commit_applied('nominal',85.,[command.q1,command.q2])
    # Isolate residual acceptance at an acknowledged held input. The supplied
    # sequence is an improving transient or a persistent off-target plateau.
    current = [command.q1,command.q2]
    c._nominal_goal['goal'] = current
    selected = c.adapter.model['candidates'][c.adapter.model['selected_index']]
    response_s = selected['spec']['delay_s']+max(selected.get('basis_taus') or [selected['spec']['tau_s']])
    first_start = 100.+response_s
    for index,error in enumerate(([.5,.4,.3] if improving else [.3,.3,.3])):
        period = dict(mean_um=target+error, cv_percent=.05, optical_error_allowance_um=4.63)
        item = PIDInput(target,period['mean_um'],*current,10.,index+2,True,True,droplet_count=100,
                        measurement_mean_noise_um=period_measurement_noise([period]))
        start = first_start+index*10.
        candidate,command = c.propose_at(item,window_start=start,window_end=start+10.,decision_at=start+12.)
        assert not command.freeze_feedback
        if index<2:
            assert candidate.feedback_goal_corrections == 0
            c = candidate
    assert candidate.feedback_goal_corrections == (0 if improving else 1)
    assert c.feedback_goal_corrections == 0  # Speculative updates are isolated.


def test_new_target_plan_carries_consistent_settled_bias(campaign):
    c = controller(campaign,priority_control=True)
    c.config.diameter_deadband = .15
    c._priority_target = c.baseline_output
    c._goal_residuals.extend([.01,.01])
    target = c.anchor.diameter(49.)
    observed = c.anchor.diameter(c._baseline_px*math.exp(.01))
    selected = c.adapter.model['candidates'][c.adapter.model['selected_index']]
    response_s = selected['spec']['delay_s']+max(selected.get('basis_taus') or [selected['spec']['tau_s']])
    start = 100.+response_s
    item = PIDInput(target,observed,100.,20.,10.,1,True,True,droplet_count=100)
    candidate,command = c.propose_at(item,window_start=start,window_end=start+10.,decision_at=start+12.)
    assert not command.freeze_feedback
    assert candidate.last_proposal['carried_settled_offset_on_target_change']
    assert candidate._goal_offset == pytest.approx(.01)
    assert candidate.nominal_target_plans==1 and candidate.feedback_goal_corrections==0


def test_successful_private_campaign_automatically_updates_shared_generator_and_keeps_validation_out(campaign):
    workflow,context,path,_=campaign
    result=workflow.import_dynamic_campaign(path)
    feedback=result['framework_feedback']
    assert feedback['changed'] and not feedback['direct_control_supported']
    library=ModelLibrary(workflow.database)
    generation=next(a for a in library.archives() if a['archive_id']==feedback['archive_id'])['framework']
    private=latest_dynamic_archive(library,context.key)['model']
    assert 'validation' not in generation['training_sessions']
    assert set(private['adaptation_sessions']).issubset(generation['training_sessions'])
    assert private['parent_version']!=generation['version'] and not generation['direct_mpc_supported']


def test_cross_domain_feedback_accumulates_three_chip_tasks_then_supplies_next_chip_framework(campaign,tmp_path):
    workflow,_,path,_=campaign
    payload=json.loads(path.read_text())
    for i in range(4):
        chip=f'target-{i}'
        context=ChipContext(chip,'target-optical-domain',dict(fluid='synthetic-test'),(1.5,50.,50.))
        workflow.create(context)
        inputs=dict(payload)
        if i==3:inputs.pop('shared')
        for group in ['calibration','validation']:
            inputs[group]=[dict(s,chip_group=chip,measurement_domain='target-optical-domain',
                sequence_id=f'{chip}-{s["sequence_id"]}',source_session=f'{chip}-{s["source_session"]}') for s in payload[group]]
        source=tmp_path/f'campaign{i}.json';source.write_text(json.dumps(inputs))
        result=workflow.import_dynamic_campaign(source)
        assert result['status']['stage']=='model_ready_for_experimental_preflight'
        if i<2:assert result['framework_feedback']['private_chips']==i+1
        else:assert result['framework_feedback']['changed']
    frameworks=workflow.catalog()['dynamic_frameworks']
    assert len(frameworks)>=2 and all(not f['direct_control_supported'] for f in frameworks)
