from __future__ import annotations

import json
from pathlib import Path

from backend.pid_control.predictive_feedback import ResidualFeedbackSettings
from backend.pump_hardware.service import PumpHardwareService
from tools.extract_control_transactions import extract
from tools.optimize_closed_loop_control import scenarios,trial


def test_performance_trial_uses_pure_encoder_without_constructing_device_service(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('offline benchmark must not construct a device')
    monkeypatch.setattr(PumpHardwareService,'__init__',forbidden)
    result=trial(scenarios(False)[0],ResidualFeedbackSettings(),duration_s=140)
    assert result['ended_at_s']==140 and result['failed_proposals']==0
    assert result['delivery_ul'][0]>0 and result['maximum_transactions'] is None
    assert all(r['time_s']>=70 for r in result['trajectory'])


def test_transaction_replay_counts_duplicate_frames_once_and_keeps_sign(tmp_path: Path):
    (tmp_path/'online').mkdir()
    source=dict(source_window=dict(periods=[dict(mean_um=70.) for _ in range(6)]),
        transaction_committed=True,transaction_started_monotonic=56.,transaction_completed_monotonic=60.,
        verified_flows_ul_min=[51.,20.])
    (tmp_path/'mpc_solves.json').write_text(json.dumps(dict(solves=[source])),encoding='utf-8')
    row=dict(hardware_frame_id=1,capture_monotonic=61.,valid=True,geometry_valid=True,
        conditional_diameters_um=[68.,69.])
    (tmp_path/'online/online_measurements.ndjson').write_text(json.dumps(row)+'\n'+json.dumps(row),encoding='utf-8')
    result=extract(tmp_path)
    bin0=next(b for b in result['events'][0]['curve'] if b['start_s']==0)
    assert bin0['valid_frames']==1 and bin0['frames']==1
    assert bin0['frame_equal_mean_um']==68.5
    assert result['physical_restart_model_identified'] is False
