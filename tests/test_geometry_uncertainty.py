from __future__ import annotations

from copy import deepcopy
import pytest

from backend.vision.geometry_uncertainty import GEOMETRY_VARIANTS, assess_geometry_variants


def variants(intervals):
    return {name:deepcopy(intervals) for name in GEOMETRY_VARIANTS}


def test_consistency_preserves_measurement_and_never_grants_control():
    v=variants([[10,30],[50,80]]);before=deepcopy(v)
    r=assess_geometry_variants(v)
    assert v==before and r['counts']['consistent']==2
    assert r['candidates'][0]['original_length']==20
    assert not r['accepted_for_control'] and not r['measurement_accepted']


def test_total_spread_includes_opposite_perturbations():
    v=variants([[10,30]]);v['width_-1']=[[8,30]];v['width_+1']=[[12,30]]
    c=assess_geometry_variants(v)['candidates'][0]
    assert c['status']=='sensitive' and c['endpoint_spread_px']==4
    assert c['length_range_px']==[18,22] and c['original_length']==20


def test_missing_variant_match_keeps_candidate_with_incomplete_range():
    v=variants([[10,30]]);v['tilt_+1']=[]
    c=assess_geometry_variants(v)['candidates'][0]
    assert c['status']=='unresolved' and c['range_incomplete']
    assert c['issues']['tilt_+1']=='missing' and c['matched_variants']==6


def test_split_merge_not_falsely_matched():
    for main,changed in [([[10,30]],[[10,18],[20,30]]),([[10,18],[20,30]],[[10,30]])]:
        v=variants(main);v['translation_-1']=changed
        r=assess_geometry_variants(v)
        assert r['counts']['unresolved']==len(main)
        assert len(r['unmatched_variant_indices']['translation_-1'])==len(changed)


def test_new_candidate_never_invented_in_main_output():
    v=variants([[10,30]]);v['tilt_-1'].append([50,70])
    r=assess_geometry_variants(v)
    assert len(r['candidates'])==1
    assert r['state']=='geometry_review_needed'
    assert r['unmatched_variant_indices']['tilt_-1']==[1]


def test_empty_is_not_evidence_of_valid_absence():
    r=assess_geometry_variants(variants([]))
    assert r['state']=='no_main_candidate' and r['physical_state']=='unreviewed'


@pytest.mark.parametrize('bad',[[[10,10]],[[20,10]],[[float('nan'),30]],[[10,30],[10,30]]])
def test_invalid_intervals_rejected(bad):
    with pytest.raises(ValueError): assess_geometry_variants(variants(bad))


def test_missing_geometry_experiment_cannot_look_consistent():
    with pytest.raises(ValueError,match='seven'):
        assess_geometry_variants({'main':[[10,30]]})
