from __future__ import annotations

from types import SimpleNamespace
import pytest

from tools.run_single_flow_scan import SingleScanSession, SingleRecorder, validate
from tools.plant_flow_transient_capture import CaptureLifecycleError


def session(tmp_path, q1):
    now = [0.]
    s = SingleScanSession(plan=dict(flow_plan=dict(steps=[], campaign_profile=f'flow_scan_single_{q1}_20_300s_20261105',
        baseline_q1_ul_min=q1, baseline_q2_ul_min=20., max_cumulative_delivery_each_ul=900.)),
        pump=object(), camera=object(), locks=[],
        sink=SimpleNamespace(summary=lambda: {}, set_phase=lambda *a: None),
        output_dir=tmp_path, log=lambda _: None, clock=lambda: now[0])
    s._geometry_registered = True
    s._delivery_last = 0.
    s._check_geometry = lambda: None
    def wait(seconds):
        now[0] += seconds
        s._update_delivery()
    s._wait_segment = wait
    return s


@pytest.mark.parametrize('q1', [80, 90, 100])
def test_single_scan_keeps_startup_separate_and_stops_after_one_stage(tmp_path, q1):
    s = session(tmp_path, q1)
    s._run_segments()
    assert s.run_finished and s._clock() == 330
    assert len(s.segment_records) == 1
    row = s.segment_records[0]
    assert (row['q1_ul_min'], row['q2_ul_min']) == (q1, 20)
    assert row['observation_started_monotonic'] == 30
    assert row['observation_finished_monotonic'] == 330
    assert s._delivery_ul == pytest.approx([(q1+.5)*5.5, 20.5*5.5])


def test_single_scan_refuses_missing_geometry_or_insufficient_reserve(tmp_path):
    s = session(tmp_path, 80)
    s._geometry_registered = False
    with pytest.raises(CaptureLifecycleError, match='geometry'):
        s._run_segments()
    s._geometry_registered = True
    s._delivery_ul = [400., 0.]
    with pytest.raises(CaptureLifecycleError, match='reserve'):
        s._run_segments()
    assert s._clock() == 0 and not s.segment_records


def test_validation_rejects_two_stages_longer_duration_and_raised_cap(tmp_path, monkeypatch):
    monkeypatch.setattr('tools.run_single_flow_scan.live.validate_session_plan', lambda _: [])
    reference = tmp_path/'reference.png'
    reference.write_bytes(b'existence only')
    row = dict(label='S80', q1_ul_min=80., q2_ul_min=20., duration_s=300.)
    p = dict(flow_plan=dict(campaign_profile='flow_scan_single_80_20_300s_20261105',
        baseline_q1_ul_min=80., baseline_q2_ul_min=20., steps=[], q1_allowed_range_ul_min=[79.5,80.5],
        q2_allowed_range_ul_min=[19.5,20.5],max_cumulative_delivery_each_ul=900.,
        usable_confirmed_ul=dict(oil=1000.,water=1000.)), identification_stages=[row],
        reference_walls=[{},{}], geometry_reference_image=str(reference))
    assert not validate(p)
    row['duration_s'] = 301.
    assert validate(p)
    row['duration_s'] = 300.
    p['identification_stages'].append(dict(row))
    assert validate(p)
    p['identification_stages'] = [row]
    p['flow_plan']['max_cumulative_delivery_each_ul'] = 1001.
    assert validate(p)


def test_single_scan_preserves_burst_windows():
    r = object.__new__(SingleRecorder)
    assert r.full_rate('S80', 29.9) and r.full_rate('S90', 180)
    assert not r.full_rate('S80', 30) and not r.full_rate('S90', 210)
    assert r.full_rate('S80', 299.9)
    assert r.full_rate('S100', 180) and not r.full_rate('S100', 210)


def test_unknown_flow_profile_is_not_a_custom_flow_entry():
    assert validate(dict(flow_plan=dict(campaign_profile='flow_scan_single_101_20_300s_20261105')))
