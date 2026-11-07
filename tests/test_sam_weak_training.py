from __future__ import annotations

import numpy as np
import pytest

from tools.train_sam_weak_phase import check_split, evaluate, weak_core, weak_label_coverage


def test_coverage_separates_redundant_novel_and_conflicting_labels():
    assert weak_label_coverage(np.ones(3),np.array([1,0,0]),np.array([1,0,1])) == dict(
        core_columns=3,already_positive=1,unknown=1,conflicting_negative=1)
    with pytest.raises(ValueError):weak_label_coverage(np.ones(3),np.ones(2),np.ones(3))


def test_weak_core_ignores_unknown_background_and_ambiguous_edges():
    mask = np.zeros((24,720),np.uint8)
    mask[:,100:180] = 255
    core = weak_core(mask)
    assert core[103:177].all()
    assert not core[:103].any() and not core[177:].any()
    with pytest.raises(ValueError,match='channel-spanning'):
        weak_core(np.full_like(mask,255))
    with pytest.raises(ValueError):
        weak_core(np.zeros_like(mask))


def test_weak_training_split_blocks_image_and_group_leakage():
    records=[dict(split='train',uid='a',image_sha256='x'),dict(split='test',uid='b',image_sha256='y')]
    check_split(records)
    records[1]['uid']='a'
    with pytest.raises(ValueError,match='uid'):check_split(records)
    records[1].update(uid='b',image_sha256='x')
    with pytest.raises(ValueError,match='image_sha256'):check_split(records)


def test_evaluation_keeps_missing_objects_in_denominator():
    record=dict(paired=True,endpoints=[100,200],intervals=[[100,200]],nx=720)
    result=evaluate(np.zeros((1,720)),[record],.55)
    assert result['fn']==1 and result['f1']==0 and result['endpoint_mae_px'] is None
