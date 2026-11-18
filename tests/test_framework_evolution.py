from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest

from backend.pid_control.model_library.chip_specialization import (
    predict_chip, propose_mpc, specialize_chip, train_shared_framework,
)
from backend.pid_control.model_library.controlled_dynamics import DynamicsSpec
from backend.pid_control.model_library.framework_evolution import evolve_framework
from test_chip_specialization import capture


def source_records():
    return [capture(f'old{i}',f'old{i}-{j}',gain=.1+.1*i,after=(q,20.))
            for i in range(3) for j,q in enumerate([40.,80.])]


def test_shared_generator_cannot_predict_or_control_without_private_differentiation():
    framework=train_shared_framework(source_records(),[DynamicsSpec()])
    assert framework['artifact_role']=='model_generator' and framework['requires_private_data']
    assert framework['direct_mpc_supported'] is False
    with pytest.raises(ValueError,match='unique'):
        specialize_chip(framework,[])
    with pytest.raises(ValueError,match='schema/version'):
        predict_chip(framework,capture('new','q'),30,known_through_s=0)
    with pytest.raises(ValueError,match='schema/version'):
        propose_mpc(framework,dict(model_version=framework['version'],passed=True),capture('new','q'),
                    now_s=30,measured_length_px=50,target_length_px=51,candidates=[[60,20]])


def test_private_data_retrains_new_generation_without_mutating_current_models():
    records=source_records();parent=train_shared_framework(records,[DynamicsSpec()])
    private=[capture('new','new-a',gain=-.4,after=(40.,20.)),capture('new','new-b',gain=-.4,after=(80.,20.))]
    model=specialize_chip(parent,private)
    before=deepcopy((parent,model))
    result=evolve_framework(parent,records,private)
    child=result['framework']
    assert child['parent_version']==parent['version'] and child['generation']==1
    assert 'new' in child['training_chips'] and child['version']!=parent['version']
    assert child['models'][0]['mean']!=parent['models'][0]['mean']
    assert child['artifact_role']=='model_generator' and child['direct_mpc_supported'] is False
    assert (parent,model)==before
    assert not result['feedback']['existing_chip_models_modified']
    # Replaying identical feedback is idempotent, not extra training weight.
    again=evolve_framework(child,records+private,private)
    assert not again['changed'] and again['framework']==child


def test_active_independent_validation_is_not_absorbed_into_shared_training():
    records=source_records();parent=train_shared_framework(records,[DynamicsSpec()])
    private=[capture('new','new-a'),capture('new','reserved')]
    result=evolve_framework(parent,records,private,reserved_validation_sessions=('reserved',))
    assert 'reserved' not in result['framework']['training_sessions']
    assert result['feedback']['deferred']==[dict(sequence_id='reserved',reason='reserved_independent_validation')]
    with pytest.raises(ValueError,match='already used'):
        evolve_framework(parent,records,private,reserved_validation_sessions=(records[0].source_session,))


def test_incomplete_parent_changed_identity_and_duplicate_capture_are_rejected():
    records=source_records();parent=train_shared_framework(records,[DynamicsSpec()]);new=capture('new','new-a')
    with pytest.raises(ValueError,match='complete unchanged'):
        evolve_framework(parent,records[:-1],[new])
    with pytest.raises(ValueError,match='identity changed'):
        evolve_framework(parent,records,[replace(records[0],baseline_px=55.)])
    with pytest.raises(ValueError,match='another view'):
        evolve_framework(parent,records,[replace(records[0],sequence_id='renamed')])


def test_different_measurement_domains_are_deferred_with_original_identity():
    records=source_records();parent=train_shared_framework(records,[DynamicsSpec()])
    new=replace(capture('new','new-a'),measurement_domain='other-imaging-domain')
    result=evolve_framework(parent,records,[new])
    assert result['framework']==parent and not result['changed']
    assert result['feedback']['deferred'][0]['sequence_id']=='new-a'


def test_workflow_feedback_preserves_validation_and_active_private_version(tmp_path):
    import hashlib
    from backend.orchestrator.private_chip import PrivateChipWorkflow
    from backend.pid_control.model_library.models import ChipContext
    source=tmp_path/'evidence.txt';source.write_text('unit-test evidence')
    hashes={str(source):hashlib.sha256(source.read_bytes()).hexdigest()}
    records=[replace(s,source_sha256=hashes) for s in source_records()]
    parent=train_shared_framework(records,[DynamicsSpec()])
    private=[replace(capture('new',uid,after=(q,20.)),source_sha256=hashes)
             for uid,q in [('a',40.),('b',80.),('validation',60.)]]
    workflow=PrivateChipWorkflow(tmp_path/'library.sqlite3')
    workflow.create(ChipContext('new',private[0].measurement_domain,{'fluid':'unit-test'}))
    differentiated=workflow.specialize_dynamics(parent,private[:2],private[2:])
    assert differentiated['feedback_archive_id']
    result=workflow.evolve_shared_framework(parent,records,private)
    assert 'validation' not in result['framework']['training_sessions']
    assert result['framework']['private_feedback_ids']==['a','b']
    assert workflow.snapshot()['dynamic_model_version']==differentiated['model']['version']
