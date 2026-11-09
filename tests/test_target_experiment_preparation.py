from __future__ import annotations

import pytest

from tools.prepare_target_experiment import inspect_settings
from tools.prepare_target_trials import simulate, target_support


def test_old_scalar_scale_and_empty_model_do_not_authorize_experiment():
    result=inspect_settings(dict(target_diameter=72.5,initial_q1=50.,initial_q2=20.,pixel_to_micron=1.725))
    assert {b['code'] for b in result['blockers']}=={'scale_evidence_missing','mpc_model_missing_or_inapplicable'}
    assert not result['offline_settings_passed'] and not result['live_start_authorized']


def test_scale_mismatch_remains_invalid_and_bad_ratio_blocks():
    calibration=dict(schema_version=1,calibration_id='test',created_at='2026-11-08T00:00:00+00:00',
        magnification='test',view_id='test',pixel_to_micron=1.,uncertainty_um_per_px=.01,calibration_image_sha256='a'*64)
    report=inspect_settings(dict(target_diameter=72.5,initial_q1=30.,initial_q2=20.,pixel_to_micron=2.,calibration=calibration))
    assert not report['scale_record_valid']
    assert {'flow_ratio','scale_evidence_missing'} <= {b['code'] for b in report['blockers']}


def test_target_support_does_not_count_same_drop_in_three_separate_frames():
    frame=dict(id='one',q1=50,time_s=1.,image_sha256='a'*64,conditional_diameters_um=[72.5])
    assert target_support([frame,frame,frame],72.5)==[]
    assert len(target_support([dict(frame,conditional_diameters_um=[71.5,72.5,73.5])],72.5))==1
    with pytest.raises(ValueError): target_support([],float('nan'))


@pytest.mark.parametrize('target',[72.5,75.5,77.5])
def test_new_targets_pass_actual_algorithms_on_declared_synthetic_plant(target):
    result=simulate(target,11)
    assert result['bo_confirmed'] and result['mpc_passed']
    assert len(result['trace'])==40
