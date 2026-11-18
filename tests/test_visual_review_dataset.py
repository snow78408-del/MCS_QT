from __future__ import annotations

from copy import deepcopy
import json

import numpy as np
import pytest

from backend.vision.review_dataset import (
    farthest_indices,frame_identity,review_pool,select_review_items,sha256,split_for_campaign,validate_annotations,
)
from tools.review_visual_annotations import main


def package_fixture(tmp_path):
    source=tmp_path/'raw.png'
    source.write_bytes(b'explicit synthetic image-byte fixture')
    item=dict(source=str(source),image_sha256=sha256(source),width=100,height=80,
              split='development',source_excluded=False)
    item['frame_id']=frame_identity(item)
    pack=dict(items=[item])
    annotation=dict(schema='visible-interface-review-v1',reviewer='unit-test reviewer',
        frames=[dict(frame_id=item['frame_id'],image_sha256=item['image_sha256'],status='reviewed',
            objects=[dict(polygon=[[10.,10.],[40.,10.],[40.,30.],[10.,30.]],visibility='connected_visible')])])
    return pack,annotation


def test_cross_day_splits_use_confirmed_distinct_chip_campaigns():
    assert split_for_campaign('flow_scan_20261102_preparation')=='development'
    assert split_for_campaign('flow_scan_20261105_preparation')=='development'
    assert split_for_campaign('live_validation_20261109_round1')=='validation'
    assert split_for_campaign('live_validation_20261110_round1')=='test'
    assert split_for_campaign('unknown')=='unassigned'


def test_visual_diversity_is_deterministic_and_never_duplicates_an_index():
    x=np.array([[1.,0.],[.99,.01],[0.,1.],[-1.,0.]])
    assert farthest_indices(x,3)==farthest_indices(x,3)
    assert len(set(farthest_indices(x,4)))==4
    with pytest.raises(ValueError):
        farthest_indices(np.zeros((2,4)),1)


def test_cross_stratum_temporal_neighbours_are_not_independent_review_items():
    pool=[dict(campaign='one',stratum=str(i%2),session='same',capture_monotonic=i*.2) for i in range(8)]
    chosen=select_review_items(pool,np.eye(8),per_campaign=4)
    assert len(chosen)==1


def test_review_requires_named_person_and_explicit_polygon_status(tmp_path):
    pack,labels=package_fixture(tmp_path)
    reviewed=validate_annotations(pack,labels)
    assert reviewed[0]['candidate_annotation_eligible']
    assert not reviewed[0]['physical_disconnection_certified'] and not reviewed[0]['control_authorized']
    with pytest.raises(ValueError):
        validate_annotations(pack,dict(labels,reviewer=''))
    labels['frames'][0]['status']='pending'
    with pytest.raises(ValueError,match='status'):
        validate_annotations(pack,labels)
    labels['reviewer']='   '
    with pytest.raises(ValueError):
        validate_annotations(pack,labels)


@pytest.mark.parametrize('change',['bounds','crossing','degenerate','nan'])
def test_invalid_source_pixel_polygons_are_rejected(tmp_path,change):
    pack,labels=package_fixture(tmp_path)
    bad={'bounds':[[0.,0.],[200.,0.],[20.,20.]],'crossing':[[10.,10.],[40.,40.],[10.,40.],[40.,10.]],
         'degenerate':[[10.,10.],[20.,20.],[30.,30.]],'nan':[[0.,0.],[20.,float('nan')],[30.,30.]]}
    labels['frames'][0]['objects'][0]['polygon']=bad[change]
    with pytest.raises(ValueError):
        validate_annotations(pack,labels)
    if change=='crossing':
        labels['frames'][0]['objects'][0]['polygon']=[[0,0],[40,0],[40,40],[20,40],[20,0],[30,0],[30,20],[10,20]]
        with pytest.raises(ValueError):
            validate_annotations(pack,labels)


def test_test_split_and_operator_exclusions_never_become_training_annotations(tmp_path):
    pack,labels=package_fixture(tmp_path)
    pack['items'][0]['split']='test'
    assert not validate_annotations(pack,labels)[0]['candidate_annotation_eligible']
    pack['items'][0].update(split='development',source_excluded=True)
    assert not validate_annotations(pack,labels)[0]['candidate_annotation_eligible']


def test_changed_images_unknown_or_duplicate_labels_fail(tmp_path):
    pack,labels=package_fixture(tmp_path)
    duplicate=deepcopy(labels)
    duplicate['frames']*=2
    with pytest.raises(ValueError,match='duplicate'):
        validate_annotations(pack,duplicate)
    labels['frames'][0]['frame_id']='unknown'
    with pytest.raises(ValueError,match='unknown'):
        validate_annotations(pack,labels)
    pack,labels=package_fixture(tmp_path)
    (tmp_path/'raw.png').write_bytes(b'changed')
    with pytest.raises(ValueError,match='raw image changed'):
        validate_annotations(pack,labels)


def test_annotation_import_preserves_sources_and_rejects_package_mismatch(tmp_path):
    pack,labels=package_fixture(tmp_path)
    package=tmp_path/'package.json'
    package.write_text(json.dumps(pack),encoding='utf-8')
    labels['package_sha256']=sha256(package)
    path=tmp_path/'labels.json'
    path.write_text(json.dumps(labels),encoding='utf-8')
    output=tmp_path/'accepted.json'
    assert main(['--package',str(package),'--annotations',str(path),'--output',str(output)])==0
    result=json.loads(output.read_text(encoding='utf-8'))
    assert not result['original_capture_acceptance_changed'] and not result['physical_size_validated']
    labels['package_sha256']='a'*64
    path.write_text(json.dumps(labels),encoding='utf-8')
    with pytest.raises(ValueError,match='another review package'):
        main(['--package',str(package),'--annotations',str(path),'--output',str(tmp_path/'bad.json')])


def test_curation_requires_completed_source_review(tmp_path):
    with pytest.raises(ValueError,match='completed immutable'):
        review_pool(tmp_path)
