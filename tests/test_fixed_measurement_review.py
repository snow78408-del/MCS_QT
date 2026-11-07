from __future__ import annotations

import numpy as np
import pytest
import json

from tools.fixed_measurement_review import compare, endpoint_changes, evaluate_case, geometry_variants, load_case, replay_history, sha256


def test_split_and_merge_are_never_reported_as_endpoint_accuracy():
    for a,b in [([(10,40)],[(10,20),(25,40)]), ([(10,20),(25,40)],[(10,40)])]:
        result=endpoint_changes(a,b)
        assert not result['matched']
        assert len(result['unmatched_reference'])==len(a)
        assert len(result['unmatched_candidate'])==len(b)


def test_endpoint_shift_is_signed_and_missing_candidates_retained():
    r=endpoint_changes([(10,20),(30,40)],[(12,21)])
    assert r['matched'][0]['left_shift']==2
    assert r['matched'][0]['length_shift']==-1
    assert r['unmatched_reference']==[1]


def test_missing_wall_is_not_processed(monkeypatch):
    def fail(*args,**kwargs): raise AssertionError('Must not measure invalid geometry')
    monkeypatch.setattr('tools.fixed_measurement_review.rectify_channel_frame',fail)
    r=evaluate_case(dict(id='missing',geometry_usable=False),np.zeros((50,100),np.uint8))
    assert r['status']=='geometry_unconfirmed' and r['intervals']==[]


def test_raw_tampering_stops_replay(tmp_path):
    path=tmp_path/'image.png';path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash mismatch'):
        load_case(dict(id='x',image=str(path),image_sha256='wrong'))


def test_comparison_refuses_different_or_incomplete_suite():
    run=dict(suite_sha256='a',cases=[dict(id='one',intervals=[],status='geometry_unconfirmed')])
    with pytest.raises(ValueError,match='different'):
        compare(run,dict(run,suite_sha256='b'))
    with pytest.raises(ValueError,match='Missing'):
        compare(run,dict(run,cases=[]))
    assert compare(run,run)['changed_cases']==0


def test_perturbations_do_not_mutate_registered_geometry():
    walls=[dict(x1=.1,y1=.3,x2=.9,y2=.3),dict(x1=.1,y1=.4,x2=.9,y2=.4)]
    v=geometry_variants(walls,100)
    assert len(v)==7 and walls[0]['y1']==.3
    assert v['width_+1'][0]['y1']==pytest.approx(.29)
    assert v['width_+1'][1]['y1']==pytest.approx(.41)
    assert v['tilt_+1'][0]['y2']==pytest.approx(.31)


def test_history_replay_resets_at_stage_not_at_selected_frames(tmp_path,monkeypatch):
    replay=tmp_path/'replay_5hz.ndjson'
    rows=[dict(block='A',stage=stage,slot=slot,host_monotonic_s=stage*1000+slot/5,
               source_image='unused',image_sha256='unused',candidate_lengths_strip_px=[float(slot+1)])
          for stage in (1,2) for slot in range(1500)]
    replay.write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
    suite=tmp_path/'suite.json'
    suite.write_text(json.dumps(dict(reuse_source_sha256=sha256(replay),cases=[
        dict(id=f'A_{stage}',domain='today',block='A',stage=stage,time_s=200.,walls=[])
        for stage in (1,2)])),encoding='utf-8')
    pipelines=[]
    def make(**kwargs):
        p={'calls':0,'last':0};pipelines.append(p);return p
    def measure(p,image,walls,stamp):
        assert stamp>p['last'];p['last']=stamp;p['calls']+=1;return [float(p['calls'])]
    monkeypatch.setattr('tools.fixed_measurement_review.make_pipeline',make)
    monkeypatch.setattr('tools.fixed_measurement_review.measure_image',measure)
    monkeypatch.setattr('tools.fixed_measurement_review.load_case',lambda _:np.zeros((1,1),np.uint8))
    output=tmp_path/'out'
    replay_history(tmp_path,suite,output)
    result=json.loads((output/'results.json').read_text(encoding='utf-8'))
    assert [p['calls'] for p in pipelines]==[1500,1500]
    assert result['rows']==3000 and result['mismatches']==[]
    assert [r['lengths'] for r in result['selected_cases']]==[[1001.],[1001.]]
