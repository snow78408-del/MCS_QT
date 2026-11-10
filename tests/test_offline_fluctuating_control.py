from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from backend.pump_hardware.service import PumpHardwareService
from tools.offline_fluctuating_control import Case,load_wave,simulate
from backend.pid_control.predictive_feedback import PredictiveFeedbackController


def episode(directory: Path, *, count: int=7) -> list[dict]:
    values=[70.,70.8,69.9,70.6,70.1,70.7,90.]
    periods=[dict(epoch=1,complete=True,invalid_fraction=0.,mean_um=values[i],
        cv_percent=11.,q1=50.,q2=20.,window_start=10.*i,window_end=10.*(i+1))
        for i in range(count)]
    (directory/'analysis_summary.json').write_text(json.dumps(dict(
        stop=dict(verified=True),error=None,periods=periods)),encoding='utf-8')
    (directory/'mpc_solves.json').write_text(json.dumps(dict(solves=[dict(
        transaction_committed=True,transaction_started_monotonic=60.)])),encoding='utf-8')
    return periods


def test_source_fluctuations_and_cv_retained_without_post_action_contamination(tmp_path):
    periods=episode(tmp_path)
    wave=load_wave(tmp_path)
    assert wave['values_um']==[p['mean_um'] for p in periods[:6]]
    assert wave['direction_changes']==4
    assert wave['mean_cv_percent']==11.  # Noise source, not a target acceptance.
    assert np.ptp(wave['detrended_wave_um'])>.5
    assert len(wave['source_sha256'])==64


@pytest.mark.parametrize('flag',[
    'exclude_entire_block_from_control_validation','exclude_from_model_training'])
def test_operator_invalidated_episode_never_used_for_optimization(tmp_path,flag):
    episode(tmp_path)
    (tmp_path/'operator_annotation.json').write_text(json.dumps({flag:True}),encoding='utf-8')
    with pytest.raises(ValueError,match='operator-invalidated'):load_wave(tmp_path)


def test_insufficient_source_periods_do_not_create_pseudoreplicates(tmp_path):
    episode(tmp_path,count=5)
    with pytest.raises(ValueError,match='six valid'):load_wave(tmp_path)


def test_missing_period_is_not_compressed_into_fluctuation_waveform(tmp_path):
    periods=episode(tmp_path)
    periods[1]['invalid_fraction']=.2
    (tmp_path/'mpc_solves.json').write_text('{"solves":[]}',encoding='utf-8')
    (tmp_path/'analysis_summary.json').write_text(json.dumps(dict(
        stop=dict(verified=True),error=None,periods=periods)),encoding='utf-8')
    with pytest.raises(ValueError,match='contiguous epoch'):load_wave(tmp_path)


def test_paired_simulation_cannot_construct_hardware(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('offline tool accessed hardware')
    monkeypatch.setattr(PumpHardwareService,'__init__',forbidden)
    case=Case('no-hardware',0.,30.,10.,1.,-1.5,60.,0.)
    wave=dict(source='synthetic-test',detrended_wave_um=[-.1,.1,-.2,.2,-.1,.1],mean_cv_percent=8.)
    result=simulate(PredictiveFeedbackController,case,wave,[.1,-.1,-.1,.3,-.1],duration=80)
    assert result['failed_proposals']==0 and result['ended_at_s']==80
    assert result['transactions']==0 and result['late_mae_um']<1.
