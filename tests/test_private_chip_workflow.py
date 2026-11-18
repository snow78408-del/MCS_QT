from __future__ import annotations

from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import pytest

from backend.orchestrator.private_chip import PrivateChipWorkflow, load_live_preparation
from backend.orchestrator.service import OrchestratorService
from backend.orchestrator.state import SystemState
from backend.pid_control.model_library import ModelLibrary
from backend.vision.review_dataset import sha256
from tools.run_live_historical_mpc_trial import load_private_trial_adapter
from test_model_library import CONTEXT, expert, experiment


def sourced(record, root):
    path=root/f'{record.record_id}.json'
    path.write_text(json.dumps(dict(synthetic_test_only=True,record=record.record_id)),encoding='utf-8')
    return replace(record,source=str(path),source_sha256=sha256(path))


@pytest.fixture
def prepared_workflow(tmp_path):
    library=ModelLibrary(tmp_path/'library.sqlite3')
    shared=[experiment('shared-a',(70.,20.),before=(50.,20.),session='shared-session-a',chip='old-test-chip'),
            experiment('shared-b',(70.,25.),before=(50.,25.),session='shared-session-b',chip='old-test-chip'),
            experiment('shared-c',(70.,25.),before=(70.,20.),session='shared-session-c',chip='old-test-chip')]
    library.add_experiments([sourced(r,tmp_path) for r in shared])
    library.add_model(expert())
    library.add_model(expert((.4,.2),family='opposite-q1'))
    workflow=PrivateChipWorkflow(library.path)
    workflow.create(CONTEXT)
    records=[experiment('private-a',(60.,20.),before=(50.,20.)),
             experiment('private-b',(50.,24.),before=(50.,20.)),
             experiment('private-v',(55.,21.),before=(50.,20.),role='validation')]
    records=[sourced(r,tmp_path) for r in records]
    path=tmp_path/'records.json'
    path.write_text(json.dumps([asdict(r) for r in records]),encoding='utf-8')
    workflow.import_records(path)
    return workflow,library,records


def test_construct_and_snapshot_do_not_open_database(tmp_path):
    path=tmp_path/'not-created.sqlite3'
    workflow=PrivateChipWorkflow(path)
    assert not path.exists() and workflow.snapshot()['stage']=='no_private_chip'
    assert not path.exists()


def test_status_polling_does_not_wait_on_slow_work_lock(tmp_path):
    import threading
    workflow=PrivateChipWorkflow(tmp_path/'library.sqlite3')
    done=threading.Event()
    with workflow._lock:
        thread=threading.Thread(target=lambda:(workflow.snapshot(),done.set()),daemon=True)
        thread.start()
        assert done.wait(.5)
    thread.join(timeout=1.)


def test_full_prepare_path_freezes_sources_and_model_but_not_device_authority(prepared_workflow,tmp_path):
    workflow,library,_=prepared_workflow
    assessment=workflow.assess()
    assert assessment['report']['status']=='matched'
    assert assessment['report']['validation']['passed']
    assert workflow.snapshot()['match']['candidate_count']==2
    target=tmp_path/'preparation.json'
    exported=workflow.export_preparation(target)
    payload=load_live_preparation(target)
    assert payload==exported['preparation']
    assert not payload['control_authorized'] and payload['requires_fresh_measurement_baseline']
    assert payload['experiment_start_flows']==[50.,20.]
    assert library.archives(CONTEXT.key)[-1]['kind']=='private_chip_live_preparation'
    assert not workflow.snapshot()['hardware_started']


def test_preparation_loads_actual_private_trial_adapter_before_devices(prepared_workflow,tmp_path):
    workflow,library,_=prepared_workflow
    workflow.export_preparation(tmp_path/'prep.json')
    payload=load_live_preparation(tmp_path/'prep.json')
    args=SimpleNamespace(controller='predictive-feedback',model_feedback=True,residual_model=None,
        response_path=None,private_context=CONTEXT.key,model_library=library.path,width_um=50.,depth_um=50.,
        private_preparation_payload=payload)
    adapter=load_private_trial_adapter(args,1.5)
    assert adapter.supports((50.,20.))
    assert args.private_model_lineage['shared_version']==payload['selected_version']


def test_changed_preparation_cannot_grant_control_or_redirect_model(prepared_workflow,tmp_path):
    workflow,_,_=prepared_workflow
    output=tmp_path/'prep.json'
    workflow.export_preparation(output)
    payload=json.loads(output.read_text(encoding='utf-8'))
    payload['control_authorized']=True
    output.write_text(json.dumps(payload),encoding='utf-8')
    with pytest.raises(ValueError,match='准备包'):
        load_live_preparation(output)


def test_changed_source_blocks_assessment_and_export(prepared_workflow,tmp_path):
    workflow,_,records=prepared_workflow
    from pathlib import Path
    Path(records[0].source).write_text('changed',encoding='utf-8')
    with pytest.raises(ValueError,match='来源'):
        workflow.assess()
    with pytest.raises(ValueError,match='来源'):
        workflow.export_preparation(tmp_path/'unsafe.json')
    assert not (tmp_path/'unsafe.json').exists()


def test_library_change_invalidates_an_exported_match_snapshot(prepared_workflow,tmp_path):
    workflow,library,_=prepared_workflow
    workflow.export_preparation(tmp_path/'prep.json')
    payload=load_live_preparation(tmp_path/'prep.json')
    new=sourced(experiment('later-adaptation',(58.,20.),before=(50.,20.)),tmp_path)
    library.add_experiments([new],context_key=CONTEXT.key)
    args=SimpleNamespace(controller='predictive-feedback',model_feedback=True,residual_model=None,
        response_path=None,private_context=CONTEXT.key,model_library=library.path,width_um=50.,depth_um=50.,
        private_preparation_payload=payload)
    with pytest.raises(ValueError,match='版本已变化'):
        load_private_trial_adapter(args,1.5)


def test_preparation_never_overwrites_existing_package(prepared_workflow,tmp_path):
    workflow,_,_=prepared_workflow
    target=tmp_path/'prep.json'
    target.write_text('keep',encoding='utf-8')
    with pytest.raises(ValueError,match='已存在'):
        workflow.export_preparation(target)
    assert target.read_text()=='keep'


def test_missing_independent_validation_cannot_export(prepared_workflow,tmp_path):
    _,library,_=prepared_workflow
    other=replace(CONTEXT,chip_id='unvalidated')
    workflow=PrivateChipWorkflow(library.path)
    workflow.create(other)
    records=[replace(experiment('new-a',(60.,20.),before=(50.,20.)),chip_id=other.chip_id),
             replace(experiment('new-b',(50.,24.),before=(50.,20.)),chip_id=other.chip_id)]
    library.add_experiments([sourced(r,tmp_path) for r in records],context_key=other.key)
    with pytest.raises(ValueError,match='not ready'):
        workflow.export_preparation(tmp_path/'unsafe.json')
    assert not (tmp_path/'unsafe.json').exists()


def test_calibration_archive_does_not_turn_multiaction_capture_into_training_rows(prepared_workflow,tmp_path):
    workflow,library,_=prepared_workflow
    source=tmp_path/'calibration.json'
    source.write_text('{"synthetic_test_only":true}',encoding='utf-8')
    before=len(library.experiments(CONTEXT.key))
    result=SimpleNamespace(record=SimpleNamespace(chip_id=CONTEXT.chip_id,authorized_for_mpc=False),session_id='capture-1')
    archived=workflow.archive_calibration(result,dict(path=str(source)))
    assert archived['eligible_response_rows_created']==0
    assert len(library.experiments(CONTEXT.key))==before
    other=SimpleNamespace(record=SimpleNamespace(chip_id='different-chip'),session_id='capture-2')
    with pytest.raises(ValueError,match='芯片身份'):
        workflow.archive_calibration(other,dict(path=str(source)))


def test_main_orchestrator_public_api_rejects_context_switch_during_control(tmp_path):
    database=tmp_path/'library.sqlite3'
    service=OrchestratorService(vision_service=SimpleNamespace(),pump_service=SimpleNamespace(),model_library_path=database)
    assert not database.exists()
    service._state=SystemState.RUNNING
    with pytest.raises(RuntimeError,match='停止控制'):
        service.create_private_chip(asdict(CONTEXT))
    assert not database.exists()
    service._state=SystemState.IDLE
    result=service.create_private_chip(asdict(CONTEXT))
    assert result['context_key']==CONTEXT.key
    assert service.get_private_chip_catalog()['status']['chip_id']==CONTEXT.chip_id


def test_source_changes_after_export_are_rechecked_before_trial(prepared_workflow,tmp_path):
    from pathlib import Path
    workflow,library,records=prepared_workflow
    workflow.export_preparation(tmp_path/'prep.json')
    payload=load_live_preparation(tmp_path/'prep.json')
    Path(records[0].source).write_text('changed-after-export',encoding='utf-8')
    args=SimpleNamespace(controller='predictive-feedback',model_feedback=True,residual_model=None,
        response_path=None,private_context=CONTEXT.key,model_library=library.path,width_um=50.,depth_um=50.,
        private_preparation_payload=payload)
    with pytest.raises(ValueError,match='来源'):
        load_private_trial_adapter(args,1.5)


def test_new_context_does_not_inherit_previous_chip_status(prepared_workflow):
    workflow,_,_=prepared_workflow
    workflow.assess()
    assert workflow.snapshot()['adaptation_records']==2
    workflow.create(replace(CONTEXT,chip_id='next-chip'))
    status=workflow.snapshot()
    assert status['adaptation_records']==0 and status['validation_records']==0
    assert status['last_calibration_archive'] is None and status['match'] is None


def test_lifecycle_change_cancels_active_context_publication(tmp_path):
    service=OrchestratorService(vision_service=SimpleNamespace(),pump_service=SimpleNamespace(),
                                model_library_path=tmp_path/'library.sqlite3')
    workflow=service._private_chip_workflow
    original=workflow.create
    def cancelled(context):
        result=original(context)
        service._lifecycle_generation+=1
        service._state=SystemState.STOPPED
        return result
    workflow.create=cancelled
    with pytest.raises(RuntimeError,match='设备流程已变化'):
        service.create_private_chip(asdict(CONTEXT))
    assert workflow.snapshot()['context_key'] is None
    assert not service._start_in_progress


def test_private_worker_prevents_competing_hardware_start_without_holding_service_lock(tmp_path):
    import threading
    service=OrchestratorService(vision_service=SimpleNamespace(),pump_service=SimpleNamespace(),
                                model_library_path=tmp_path/'library.sqlite3')
    entered=threading.Event()
    release=threading.Event()
    errors=[]
    def slow_catalog():
        entered.set()
        assert release.wait(2.)
        return {}
    service._private_chip_workflow.catalog=slow_catalog
    def work():
        try:
            service.get_private_chip_catalog()
        except Exception as exc:
            errors.append(exc)
    thread=threading.Thread(target=work,daemon=True)
    thread.start()
    assert entered.wait(1.)
    try:
        with pytest.raises(RuntimeError,match='in progress'):
            service.start()
        with pytest.raises(RuntimeError,match='in progress'):
            service.initialize_system()
        assert service._private_chip_workflow.snapshot()['hardware_started'] is False
    finally:
        release.set()
        thread.join(timeout=2.)
    assert not errors and not service._start_in_progress
