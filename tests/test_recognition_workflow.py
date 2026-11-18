from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.vision.recognition_observation import observation_summary
from backend.vision.recognition_research import (
    ReleasePolicy, assess, checked_plan, digest, make_plan, read, replay, write,
)


def dataset(tmp_path, *, per_group=1):
    rows = []
    for group in ['a', 'b', 'c', 'training_only']:
        for index in range(per_group):
            source = tmp_path / f'{group}_{index}.npy'
            image = np.zeros((20, 100), np.uint8)
            image[0, 0] = len(rows) + 1
            np.save(source, image)
            rows.append(dict(source=str(source), source_sha256=digest(source), chip_group=group,
                references=[[10., 30.], [50., 70.]], pump_status='verified_post_replacement',
                reference_kind='reviewed_exact_endpoints', annotation_exhaustive=True))
    manifest = tmp_path / 'manifest.json'
    write(manifest, rows)
    plan = tmp_path / 'plan.json'
    make_plan(manifest, plan)
    return manifest, plan


def bundle(tmp_path, *, trained=('training_only', 'training_extra'), completed=False):
    components = {}
    for name in ['yolo_model', 'cnn_model', 'dino_head', 'dino_backbone']:
        path = tmp_path / name
        if name == 'dino_backbone':
            path.mkdir(exist_ok=True)
            source = path / 'model.safetensors'
        else:
            source = path
        source.write_bytes(name.encode())
        components[name] = dict(path=str(path), sha256=digest(source))
    path = tmp_path / 'bundle.json'
    write(path, dict(schema='reviewed-yolo-bundle-v1', scope='shared_optical_detector', control_authorized=False,
        flow_direction='right_to_left', inference_device='cpu',
        components=components, training=dict(group_ids=list(trained),selection_group_ids=[]), validation=dict(completed=completed)))
    return path


def loader(path):
    return SimpleNamespace(predict=lambda gray, **kw: dict(intervals=[[10., 30.], [50., 70.]],
        physical_measurement_accepted=True, control_authorized=True)), {str(path): digest(path)}


def evidence(tmp_path, plan, candidate, groups=('a', 'b', 'c')):
    paths = []
    for group in groups:
        output = tmp_path / ('replay_' + group)
        replay(plan, candidate, output, test_group=group, loader=loader)
        paths.append(output / 'replay.json')
    return paths


def test_observation_never_confuses_detection_with_size_or_feedback():
    raw = dict(intervals=[[10., 30.]], physical_measurement_accepted=True, control_authorized=True,
        excluded=[dict(interval=[50., 70.], reason='ignored_or_uncertain_region')], model_calls=dict(dino_candidates=3))
    before = copy.deepcopy(raw)
    result = observation_summary(raw)
    assert raw == before
    assert result['objects'][0]['extent_status'] == 'complete_candidate'
    assert result['objects'][1]['extent_status'] == 'unresolved'
    assert not result['physical_size_accepted'] and not result['feedback_eligible']
    assert result['model_calls'] == dict(dino_candidates=3)
    assert not any(x['feedback_eligible'] for x in result['objects'])
    assert observation_summary(dict(intervals=[]))['frame_status'] == 'unresolved'


def test_observation_retains_explicit_filament_and_roi_partial_without_inventing_occlusion():
    output = observation_summary(dict(intervals=[], excluded=[
        dict(interval=[1., 30.], reason='boundary_truncated'),
        dict(interval=[50., 70.], reason='mask_intersection'),
        dict(interval=[70., 90.], reason='reviewed_connected', extent_status='unbroken_filament')]))
    assert [r['extent_status'] for r in output['objects']] == [
        'partial_in_measurement_view', 'unresolved', 'unbroken_filament']


def test_plan_keeps_whole_groups_out_and_freezes_original_annotations(tmp_path):
    _, plan = dataset(tmp_path, per_group=2)
    value = checked_plan(plan)
    for fold in value['folds']:
        train = {r['research_group'] for r in value['rows'] if r['research_id'] in fold['train_ids']}
        assert train.isdisjoint([fold['test_group'], fold['validation_group']])
    value['rows'][0]['references'] = [[10., 35.]]
    write(plan, value)
    with pytest.raises(ValueError, match='annotations or source groups changed'):
        checked_plan(plan)


def test_same_image_cannot_count_as_two_chip_groups(tmp_path):
    manifest, _ = dataset(tmp_path)
    rows = read(manifest)
    rows.append(dict(rows[0], chip_group='another_chip'))
    write(manifest, rows)
    with pytest.raises(ValueError, match='multiple research rows'):
        make_plan(manifest, tmp_path / 'new.json')


def test_replay_uses_actual_predictor_and_retains_unresolved_and_control_boundary(tmp_path):
    _, plan = dataset(tmp_path)
    candidate = bundle(tmp_path)
    calls = []
    def factory(path):
        model = SimpleNamespace(predict=lambda gray, **kw: calls.append(kw) or dict(intervals=[]))
        return model, {str(path): digest(path)}
    result = replay(plan, candidate, tmp_path / 'result', test_group='a', loader=factory)
    assert len(calls) == 1 and result['summary']['missed'] == 2
    assert result['records'][0]['observation']['frame_status'] == 'unresolved'
    assert result['lineage_excludes_test_group']
    assert not result['control_authorized']


def test_assess_rejects_weak_or_underpowered_evidence_without_installing(tmp_path, monkeypatch):
    monkeypatch.setenv('MCS_DATA_DIR', str(tmp_path / 'state'))
    manifest, plan = dataset(tmp_path)
    candidate = bundle(tmp_path)
    paths = evidence(tmp_path, plan, candidate)
    result = assess(candidate, paths, tmp_path / 'assessment.json')
    assert not result['accepted']
    assert any('insufficient frames' in reason for reason in result['failures'])
    assert not (tmp_path / 'state/recognition/default.json').exists()


def test_wrong_bundle_and_repeated_chip_evidence_are_rejected(tmp_path):
    _, plan = dataset(tmp_path)
    candidate = bundle(tmp_path)
    paths = evidence(tmp_path, plan, candidate)
    with pytest.raises(ValueError, match='counted twice'):
        assess(candidate, [paths[0], paths[0]], tmp_path / 'assessment.json')
    value = read(candidate)
    value['training']['group_ids'].append('a')
    write(candidate, value)
    with pytest.raises(ValueError, match='exact candidate bundle'):
        assess(candidate, paths, tmp_path / 'assessment.json')


def test_exact_bundle_can_publish_and_rollback_without_touching_research_weights(tmp_path, monkeypatch):
    from backend.vision.default_recognition import register_default_bundle
    from backend.vision.recognition_release import publish, rollback
    monkeypatch.setenv('MCS_DATA_DIR', str(tmp_path / 'state'))
    _, plan = dataset(tmp_path, per_group=10)
    candidate = bundle(tmp_path)
    old = tmp_path / 'old.json'
    write(old, dict(read(candidate), validation=dict(completed=True)))
    registry = register_default_bundle(old)
    old_registry = registry.read_bytes()
    original_candidate = candidate.read_bytes()
    paths = evidence(tmp_path, plan, candidate)
    assessment = tmp_path / 'assessment.json'
    report = assess(candidate, paths, assessment)
    assert report['accepted']
    publish(candidate, assessment)
    assert registry.read_bytes() != old_registry
    assert candidate.read_bytes() == original_candidate
    release = read(read(registry)['bundle'])
    assert release['validation']['sha256'] == digest(assessment)
    assert not report['control_authorized']
    rollback()
    assert registry.read_bytes() == old_registry


def test_publication_recomputes_statistics_instead_of_trusting_accepted_flag(tmp_path, monkeypatch):
    from backend.vision.recognition_release import publish
    monkeypatch.setenv('MCS_DATA_DIR', str(tmp_path / 'state'))
    _, plan = dataset(tmp_path)
    candidate = bundle(tmp_path)
    paths = evidence(tmp_path, plan, candidate)
    assessment = tmp_path / 'assessment.json'
    report = assess(candidate, paths, assessment)
    report['accepted'] = True
    write(assessment, report)
    with pytest.raises(ValueError, match='reassessment failed'):
        publish(candidate, assessment)
    assert not (tmp_path / 'state/recognition/default.json').exists()


def test_publication_cannot_lower_evidence_requirements(tmp_path, monkeypatch):
    from backend.vision.recognition_release import publish
    monkeypatch.setenv('MCS_DATA_DIR', str(tmp_path / 'state'))
    _, plan = dataset(tmp_path)
    candidate = bundle(tmp_path)
    paths = evidence(tmp_path, plan, candidate)
    assessment = tmp_path / 'assessment.json'
    report = assess(candidate, paths, assessment, policy=ReleasePolicy(minimum_frames_per_group=1, minimum_objects_per_group=2))
    assert report['accepted']
    with pytest.raises(ValueError, match='weaken'):
        publish(candidate, assessment)


def test_changed_model_or_raw_source_blocks_assessment(tmp_path):
    manifest, plan = dataset(tmp_path)
    candidate = bundle(tmp_path)
    paths = evidence(tmp_path, plan, candidate)
    source = Path(read(manifest)[0]['source'])
    np.save(source, np.ones((20, 100), np.uint8))
    with pytest.raises(ValueError, match='original changed'):
        assess(candidate, paths, tmp_path / 'assessment.json')


def test_training_checks_group_isolation_and_annotation_scope_before_importing_sdk(tmp_path):
    from backend.vision.recognition_training import train
    manifest, plan = dataset(tmp_path)
    rows = read(manifest)
    rows[1]['annotation_exhaustive'] = False
    write(manifest, rows)
    make_plan(manifest, plan)
    with pytest.raises(ValueError, match='exhaustive'):
        train(plan, tmp_path / 'training', test_group='c', initialization=tmp_path / 'missing.json')
    assert not (tmp_path / 'training').exists()


def test_cli_plan_and_status_do_not_load_models(tmp_path, monkeypatch, capsys):
    from tools.recognition_workflow import main
    monkeypatch.setenv('MCS_DATA_DIR', str(tmp_path / 'state'))
    manifest, _ = dataset(tmp_path)
    main(['plan', '--manifest', str(manifest), '--output', str(tmp_path / 'cli_plan.json')])
    main(['status'])
    assert read(tmp_path / 'cli_plan.json')['schema'] == 'recognition-research-plan-v1'
    assert '"installed": false' in capsys.readouterr().out


def test_assessment_blocks_changed_recognition_implementation(tmp_path, monkeypatch):
    from backend.vision import recognition_research
    _, plan = dataset(tmp_path)
    candidate = bundle(tmp_path)
    paths = evidence(tmp_path, plan, candidate)
    monkeypatch.setattr(recognition_research, 'implementation_sources', lambda: {'changed.py': 'different'})
    with pytest.raises(ValueError, match='implementation changed'):
        assess(candidate, paths, tmp_path / 'assessment.json')


def test_backbone_preprocessing_is_bound_to_the_released_bundle(tmp_path):
    from backend.vision.default_recognition import bundle_sources
    path = bundle(tmp_path)
    metadata = read(path)
    backbone = Path(metadata['components']['dino_backbone']['path'])
    config = backbone / 'preprocessor_config.json'
    config.write_text('{"size": 112}', encoding='utf-8')
    metadata['components']['dino_backbone']['auxiliary_sha256'] = {'preprocessor_config.json': digest(config)}
    write(path, metadata)
    _, sources = bundle_sources(path)
    assert sources[str(config)] == digest(config)
    config.write_text('{"size": 224}', encoding='utf-8')
    with pytest.raises(ValueError, match='auxiliary source changed'):
        bundle_sources(path)


def test_corrupted_rollback_target_leaves_active_default_untouched(tmp_path, monkeypatch):
    from backend.vision.default_recognition import register_default_bundle
    from backend.vision.recognition_release import rollback
    monkeypatch.setenv('MCS_DATA_DIR', str(tmp_path / 'state'))
    path = bundle(tmp_path, completed=True)
    registry = register_default_bundle(path)
    previous = registry.parent / 'default.previous.json'
    write(previous, dict(schema='default-reviewed-recognition-v1', bundle=str(path), sha256='broken'))
    before = registry.read_bytes()
    with pytest.raises(ValueError, match='Previous default'):
        rollback()
    assert registry.read_bytes() == before


def test_published_assessment_is_compatible_with_production_bundle_loader(tmp_path, monkeypatch):
    import sys
    from backend.vision import model_bundle, model_review
    from backend.vision.default_recognition import load_yolo_bundle
    from backend.vision.recognition_release import publish
    monkeypatch.setenv('MCS_DATA_DIR', str(tmp_path / 'state'))
    _, plan = dataset(tmp_path, per_group=10)
    candidate = bundle(tmp_path)
    metadata = read(candidate)
    metadata['parameters'] = dict(profile='soft_fusion', variant='raw', confidence=.75)
    head = tmp_path / 'actual_head.npz'
    np.savez(head, coef=np.zeros((2,4)), intercept=np.zeros(2), classes=[0,1], metadata=json.dumps(dict(encoder_image_size=112)))
    metadata['components']['dino_head'] = dict(path=str(head),sha256=digest(head))
    write(candidate, metadata)
    paths = evidence(tmp_path, plan, candidate)
    assessment = tmp_path / 'assessment.json'
    assert assess(candidate, paths, assessment)['accepted']
    registry = publish(candidate, assessment)
    preprocessing = dict(channel_span_px=31,row_center=True)
    monkeypatch.setattr(model_bundle, 'DinoEncoder', lambda *a,**kw: SimpleNamespace(image_size=kw['image_size']))
    monkeypatch.setattr(model_review, 'CurrentChipCnn', lambda *a,**kw: SimpleNamespace(input_preprocessing=preprocessing))
    monkeypatch.setattr(model_review, 'DinoCandidateClassifier', lambda *a,**kw: SimpleNamespace(metadata={'input_preprocessing':preprocessing}))
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=lambda path: object(), settings={}))
    model, _ = load_yolo_bundle(Path(read(registry)['bundle']))
    assert model.metadata['optical_error_model']['statistic'] == 'cross_chip_optical_p95_absolute_relative_length_error'


def test_group_used_to_select_checkpoint_cannot_be_independent_release_evidence(tmp_path):
    _, plan = dataset(tmp_path, per_group=10)
    candidate = bundle(tmp_path)
    data = read(candidate)
    data['training']['selection_group_ids'] = ['a']
    write(candidate, data)
    paths = evidence(tmp_path, plan, candidate)
    assert read(paths[0])['lineage_excludes_test_group'] is False
    result = assess(candidate, paths, tmp_path / 'assessment.json')
    assert not result['accepted']
    assert any('checkpoint/threshold selection' in x for x in result['failures'])
