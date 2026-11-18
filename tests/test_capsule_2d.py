from __future__ import annotations

import cv2
import numpy as np
import pytest

from backend.vision.capsule_2d import OpticalMotionEvidence, capsule_hypotheses, extended_channel_view


def scene(bodies=((60, 145), (220, 305)), shift=0):
    image = np.full((56, 520), 70, np.uint8)
    for a, b in bodies:
        cv2.line(image, (a+14+shift, 28), (b-14+shift, 28), 30, 28, cv2.LINE_AA)
        cv2.line(image, (a+14+shift, 28), (b-14+shift, 28), 70, 22, cv2.LINE_AA)
    return image


def test_end_arcs_choose_bodies_rather_than_the_gap():
    result = capsule_hypotheses(scene(), 33.)
    pairs = [r['interval'] for r in result['candidates']]
    assert len(pairs) == 2
    assert any(a < 100 < b for a,b in pairs)
    assert any(a < 260 < b for a,b in pairs)
    assert all(not a < 180 < b for a,b in pairs)
    assert not result['control_qualified']


def test_long_closed_shape_has_no_five_width_ceiling():
    result = capsule_hypotheses(scene(((65, 450),)), 33.)
    assert len(result['candidates']) == 1
    assert result['candidates'][0]['interval'][1]-result['candidates'][0]['interval'][0] > 10*33


def test_blank_unbroken_line_and_truncated_shape_are_not_complete_capsules():
    assert not capsule_hypotheses(np.full((56,520),70,np.uint8),33.)['candidates']
    line = np.full((56,520),70,np.uint8)
    line[15:18] = 30
    line[39:42] = 30
    assert not capsule_hypotheses(line,33.)['candidates']
    assert not capsule_hypotheses(scene(((-45,120),)),33.)['candidates']


def test_dim_signal_is_normalized_without_mutating_pixels():
    image = scene()
    dim = (image.astype(np.float32)-30)*.2+5
    copy = dim.copy()
    assert len(capsule_hypotheses(dim,33.)['candidates']) == 2
    np.testing.assert_array_equal(dim,copy)


def test_motion_history_distinguishes_static_appearance_without_certifying_identity():
    observer = OpticalMotionEvidence()
    for i in range(3):
        view = scene()
        candidates = capsule_hypotheses(view,33.)['candidates']
        rows = observer.observe(view,33.,i*.05,candidates)
    assert rows and all(r['status']=='stationary_or_alias' for r in rows)
    assert all(not r['identity_qualified'] and not r['control_qualified'] for r in rows)


def test_causal_motion_has_consistent_translation_for_a_shifted_shape():
    observer = OpticalMotionEvidence()
    for i in range(3):
        view = scene(shift=i*3)
        candidates = capsule_hypotheses(view,33.)['candidates']
        rows = observer.observe(view,33.,i*.05,candidates)
    assert rows and all(r['status']=='consistent_apparent_translation' for r in rows)
    assert all(all(e['elapsed_s']>0 for e in r['comparisons']) for r in rows)


def test_gap_resets_history_and_geometry_changes_are_rejected():
    observer = OpticalMotionEvidence()
    view = scene()
    candidates = capsule_hypotheses(view,33.)['candidates']
    for i in range(3):
        observer.observe(view,33.,i*.05,candidates)
    assert all(r['status']=='history_warmup' for r in observer.observe(view,33.,1.,candidates))
    with pytest.raises(ValueError,match='geometry changed'):
        observer.observe(view[:,1:],33.,1.1,[])


@pytest.mark.parametrize('stamp',[0.,float('nan'),float('inf')])
def test_capture_time_must_increase(stamp):
    observer = OpticalMotionEvidence()
    observer.observe(scene(),33.,.1,[])
    with pytest.raises(ValueError,match='capture time'):
        observer.observe(scene(),33.,stamp,[])


def test_padding_and_transform_are_explicit_and_never_fill_sensor_edges():
    raw = np.full((100,600),70,np.uint8)
    walls = [dict(x1=.1,x2=.9,y1=y,y2=y) for y in (.3,.63)]
    view,channel,transform = extended_channel_view(raw,walls)
    assert view.shape[0] > channel and transform.shape==(3,3)
    walls[0]['y1']=walls[0]['y2']=0.
    with pytest.raises(ValueError,match='leaves original sensor'):
        extended_channel_view(raw,walls)


def test_bad_numeric_input_is_rejected():
    with pytest.raises(ValueError,match='finite'):
        capsule_hypotheses(np.full((56,520),np.nan),33.)
    observer=OpticalMotionEvidence()
    with pytest.raises(ValueError,match='interval'):
        observer.observe(scene(),33.,1.,[dict(interval=[-1,10])])
    assert observer.observe(scene(),33.,1.,[]) == []


def test_future_observations_do_not_mutate_past_results():
    from copy import deepcopy
    observer=OpticalMotionEvidence()
    previous=[]
    for i in range(3):
        view=scene(shift=i*3)
        previous=observer.observe(view,33.,i*.05,capsule_hypotheses(view,33.)['candidates'])
    frozen=deepcopy(previous)
    observer.observe(scene(shift=30),33.,.2,[])
    assert previous==frozen


def test_replay_never_opens_a_future_source_frame(tmp_path):
    from backend.vision.review_dataset import sha256
    from tools.evaluate_capsule_2d import replay
    facts=[]
    for i in range(3):
        path=tmp_path/f'frame{i}.png'
        raw=np.full((100,600),70,np.uint8)
        raw[18:74,40:560]=scene(shift=i*2)
        cv2.imwrite(str(path),raw)
        facts.append(dict(image=path.name,phase='sample',host_monotonic_s=i*.05,hardware_frame_id=i))
    facts.append(dict(image='missing-future.png',phase='sample',host_monotonic_s=.15,hardware_frame_id=3))
    job=dict(id='synthetic',session=str(tmp_path),split='test',source_excluded=True,
             capture_monotonic=.1,phase='sample',image='frame2.png',image_sha256=sha256(tmp_path/'frame2.png'))
    hashes={}
    walls=[dict(x1=.1,x2=.9,y1=y,y2=y) for y in (.3,.63)]
    result,frames,*_=replay(job,facts,walls,hashes,'archived')
    assert len(frames)==3 and result['past_only'] and len(hashes)==3
    assert result['split']=='test' and result['source_excluded']
    assert not result['control_authorized']


def test_optical_experts_never_merge_or_choose_by_centre_labels():
    from tools.evaluate_capsule_2d import expert_ledger
    shape=dict(candidates=[dict(interval=[60,140])])
    legacy=dict(capsule=[[160,240]])
    result=expert_ledger(shape,legacy)
    assert result['dark_rim_capsule_2d']==shape['candidates']
    assert result['frozen_legacy_candidates']==legacy
    assert result['merged_measurements']==[] and not result['control_authorized']


def test_cap_orientation_conflict_remains_a_barrier_to_pairing():
    from backend.vision.capsule_2d import _events
    events=_events([dict(x=60,kind='left',score=10.),dict(x=62,kind='right',score=10.5)],33.)
    assert len(events)==1 and events[0]['kind']=='ambiguous'
