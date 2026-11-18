from __future__ import annotations

import numpy as np
import pytest

from backend.vision.capsule_outline import CapsuleOutlineObserver, capsule_outline_intervals
from tools.validate_capsule_outline import check_replay_sources, score


def image(shift: int = 0, *, stationary_mark: bool = False) -> np.ndarray:
    raw = np.full((32,480),70.,dtype=float)
    raw[:8] = 55.
    for a in (40+shift,170+shift,300+shift):
        raw[24:30,a:a+60] = 45.
    if stationary_mark:
        raw[24:30,400:435] = 40.
    return raw.astype(np.uint8)


def test_outline_candidates_follow_body_not_intervening_carrier():
    pairs = capsule_outline_intervals(image(),31.)
    assert len(pairs) == 3
    for (a,b),centre in zip(pairs,(70,200,330)):
        assert a < centre < b
        assert 55 <= b-a <= 70


def test_blank_noise_and_unbroken_body_are_unresolved():
    assert capsule_outline_intervals(np.full((32,480),70,np.uint8),31.) == []
    rng=np.random.default_rng(4)
    assert capsule_outline_intervals(rng.integers(68,73,(32,480),dtype=np.uint8),31.) == []
    thread=image();thread[24:30,:]=45
    assert capsule_outline_intervals(thread,31.) == []


def test_edge_truncation_is_not_a_complete_body():
    raw=np.full((32,480),70,np.uint8);raw[:8]=55
    raw[24:30,:60]=45;raw[24:30,420:]=45
    assert capsule_outline_intervals(raw,31.) == []


def test_stationary_structure_cannot_survive_temporal_background():
    observer=CapsuleOutlineObserver()
    fixed=image(stationary_mark=True)
    for i in range(30):pairs,info=observer.observe(fixed,31.,i*.05)
    assert pairs == []
    assert info['control_qualified'] is False


def test_moving_bodies_resolve_after_causal_warmup_and_keep_fixed_mark_out():
    observer=CapsuleOutlineObserver()
    pairs=[]
    for i in range(70):
        frame=image((i*9)%100,stationary_mark=True)
        pairs,info=observer.observe(frame,31.,i*.05)
    assert pairs
    assert all(not (a<=415<=b and b-a<45) for a,b in pairs)


def test_source_gap_restarts_warmup_and_shape_change_requires_reset():
    observer=CapsuleOutlineObserver()
    for i in range(30):observer.observe(image(i%10),31.,i*.05)
    pairs,info=observer.observe(image(),31.,10.)
    assert pairs==[] and info['status']=='background_warmup'
    with pytest.raises(ValueError,match='geometry changed'):
        observer.observe(np.ones((32,500),np.uint8),31.,10.1)
    observer.reset()
    assert observer.observe(np.ones((32,500),np.uint8),31.,10.1)[0]==[]


@pytest.mark.parametrize('stamp',[0.,float('nan'),float('inf')])
def test_bad_or_regressed_capture_time_is_rejected(stamp):
    observer=CapsuleOutlineObserver();observer.observe(image(),31.,1.)
    with pytest.raises(ValueError,match='capture time'):
        observer.observe(image(),31.,stamp)


def test_background_shape_mismatch_is_rejected():
    with pytest.raises(ValueError,match='background'):
        capsule_outline_intervals(image(),31.,background=np.zeros(20))


def test_centre_check_does_not_match_one_candidate_to_two_bodies():
    result=score([(10,100)],dict(centres_px=[30,70]))
    assert result==dict(matched=1,missed=1,extra=0)


def test_replay_from_another_session_is_rejected(tmp_path):
    import json
    source=tmp_path/'source';source.mkdir()
    replay=tmp_path/'replay';replay.mkdir()
    (source/'facts.json').write_text('changed source',encoding='utf-8')
    (replay/'summary.json').write_text(json.dumps(dict(source_hashes={'facts.json':'wrong hash'})),encoding='utf-8')
    with pytest.raises(ValueError,match='does not match'):
        check_replay_sources(source,replay)
