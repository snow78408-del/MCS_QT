from __future__ import annotations

import hashlib
import json

import pytest

from tools.benchmark_recognition_efficiency import run


def inputs(tmp_path, *, leaked: bool):
    source = tmp_path / 'raw.png'
    source.write_bytes(b'original bytes')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    validation = tmp_path / 'validation.json'
    validation.write_text(json.dumps(dict(validation_ids=['v1'])), encoding='utf-8')
    bundle = tmp_path / 'bundle.json'
    bundle.write_text(json.dumps(dict(validation=dict(path=str(validation)),
        training=dict(train_source_sha256=[digest] if leaked else []))), encoding='utf-8')
    dataset = tmp_path / 'rows.json'
    dataset.write_text(json.dumps([dict(study_id='v1', source=str(source), source_sha256=digest)]), encoding='utf-8')
    baseline = tmp_path / 'baseline'
    baseline.mkdir()
    for name in ('yolo_recognition.py', 'model_review.py'):
        (baseline / name).write_text('# frozen source', encoding='utf-8')
    return dataset, bundle, baseline, source


def test_original_hash_is_checked_before_loading_any_model(tmp_path):
    dataset, bundle, baseline, source = inputs(tmp_path, leaked=False)
    source.write_bytes(b'changed bytes')
    with pytest.raises(ValueError, match='Original image changed'):
        run(dataset, bundle, baseline, tmp_path / 'results')
    assert not (tmp_path / 'results/completion.json').exists()


def test_validation_cannot_overlap_training_even_with_different_study_ids(tmp_path):
    dataset, bundle, baseline, _ = inputs(tmp_path, leaked=True)
    with pytest.raises(ValueError, match='overlap training'):
        run(dataset, bundle, baseline, tmp_path / 'results')
    assert not (tmp_path / 'results').exists()
