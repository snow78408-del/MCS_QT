from copy import deepcopy

import pytest

from test_q2_capture_gates import gated_session
from tools.plant_flow_transient_capture import CaptureLifecycleError
from tools.q2_capture_gates import validate_gates
from tools.run_q2_lab_capture import BLOCKS, Q1_DESIGN_PROFILES, validate


def fixed_session(tmp_path):
    session, calls, _ = gated_session(tmp_path)
    session.plan['stage_gates']['readiness'].update(
        mode='fixed_startup_30s', remind_after_s=30., maximum_wait_s=45.)
    session._verified_start_monotonic = 0.
    return session, calls


@pytest.mark.parametrize('profile', sorted(Q1_DESIGN_PROFILES))
def test_design_preserves_startup_full_stages_transaction_and_delivery(tmp_path, profile):
    s, calls = fixed_session(tmp_path)
    s.plan['flow_plan']['campaign_profile'] = profile
    before, after = [tuple(row[key] for key in ('q1_ul_min', 'q2_ul_min'))
                     for row in BLOCKS[profile]]
    s._upper_rates = tuple(q + .5 for q in before)
    s.pump.get_current_q_state = lambda: after
    s._run_segments()
    assert calls == [after]
    assert s.segment_records[0]['observation_started_monotonic'] == 30.
    assert [row['observation_finished_monotonic'] - row['observation_started_monotonic']
            for row in s.segment_records] == [300., 300.]
    for axis in range(2):
        assert s._delivery_ul[axis] == pytest.approx(
            (before[axis] + .5) * 5.5 + (max(before[axis], after[axis]) + .5) / 15
            + (after[axis] + .5) * 5)
    assert not (tmp_path / 'readiness_confirmation.json').exists()


@pytest.mark.parametrize('fault', ['missing_anchor', 'late', 'reserve', 'stop', 'pause'])
def test_startup_fault_does_not_begin_formal_observation(tmp_path, fault):
    s, calls = fixed_session(tmp_path)
    if fault == 'missing_anchor':
        del s._verified_start_monotonic
    if fault == 'late':
        s._verified_start_monotonic = -46.
    if fault == 'reserve':
        s._delivery_ul[0] = 300.
    if fault == 'stop':
        s._wait_segment = lambda _: (_ for _ in ()).throw(CaptureLifecycleError('STOP'))
    if fault == 'pause':
        (tmp_path / 'PAUSE').touch()
    with pytest.raises(CaptureLifecycleError):
        s._run_segments()
    assert not calls and not s.segment_records


def test_startup_configuration_cannot_silently_change_duration(tmp_path):
    s, _ = fixed_session(tmp_path)
    assert validate_gates(s.plan) == []
    s.plan['stage_gates']['readiness']['maximum_wait_s'] = 90.
    assert validate_gates(s.plan)


def test_formal_design_cannot_use_raw_only_or_old_timing(tmp_path, monkeypatch):
    monkeypatch.setattr('tools.run_q2_lab_capture.live.validate_session_plan', lambda _: [])
    s, _ = fixed_session(tmp_path)
    plan = s.plan
    profile = 'q1_design_C0_20261030'
    plan['flow_plan'].update(campaign_profile=profile, baseline_q1_ul_min=67.5,
        baseline_q2_ul_min=22.5, q1_allowed_range_ul_min=[67., 68.],
        q2_allowed_range_ul_min=[22., 23.], usable_confirmed_ul={'oil':1000., 'water':1000.})
    plan['stage_gates']['role'] = 'sham'
    plan['identification_stages'] = deepcopy(BLOCKS[profile])
    assert validate(plan) == []
    for mutate in (
        lambda p: p['capture_plan'].update(raw_only=True, detector_executed=False),
        lambda p: p['stage_gates']['readiness'].update(mode='operator'),
        lambda p: p['flow_plan']['usable_confirmed_ul'].update(oil=999.),
        lambda p: p['flow_plan'].update(campaign_profile='q1_design_V_up_20261030'),
    ):
        invalid = deepcopy(plan)
        mutate(invalid)
        assert validate(invalid)
