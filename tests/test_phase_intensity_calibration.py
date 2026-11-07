from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from backend.vision.capsule_profile import calibrated_phase_intervals
from backend.vision.config import DebugConfig, DetectorConfig
from backend.vision.detector import DropletDetector
from tools.q2_prediction_gate import measurement_scale


def dim_train(*, jet: bool = False) -> np.ndarray:
    signal = np.full(560, -6.0)
    for a, b in [(50, 120), (220, 290), (390, 460)]:
        signal[a:b] = 6.0
    if jet:
        signal[:] = 6.0
    frame = np.full((32, 560), 50.0)
    frame[2:8] -= signal / 2
    frame[24:30] += signal / 2
    return frame.astype(np.uint8)


def test_explicit_scale_recovers_dim_carrier_separated_bodies() -> None:
    image = dim_train()
    assert calibrated_phase_intervals(image, 31) == []
    scaled = calibrated_phase_intervals(image, 31, intensity_scale=2)
    reference = calibrated_phase_intervals(image.astype(float)*2, 31)
    assert scaled == reference
    assert len(scaled) == 3
    for (a, b), (left, right) in zip(scaled, [(50,120),(220,290),(390,460)]):
        assert abs(a-left) <= 5 and abs(b-right) <= 5


def test_noise_and_continuous_phase_remain_unresolved() -> None:
    rng = np.random.default_rng(35)
    for image in [dim_train(jet=True), np.full((32,560),50,np.uint8),
                  rng.integers(43,57,(32,560),dtype=np.uint8)]:
        assert calibrated_phase_intervals(image,31,intensity_scale=2) == []
    filament = dim_train()
    filament[11:21] += 20
    assert calibrated_phase_intervals(filament,31,intensity_scale=2) == []


def test_scaling_does_not_rescue_edge_truncated_bodies() -> None:
    image = np.roll(dim_train(),-80,axis=1)
    intervals = calibrated_phase_intervals(image,31,intensity_scale=2)
    assert len(intervals) == 2
    assert all(a > 30 and b < 530 for a,b in intervals)


def test_scale_does_not_move_relative_endpoints_under_brightness_offset() -> None:
    image = dim_train()
    expected = calibrated_phase_intervals(image,31,intensity_scale=2)
    assert calibrated_phase_intervals(image+20,31,intensity_scale=2) == expected
    assert calibrated_phase_intervals(image,31,intensity_scale=1) == calibrated_phase_intervals(image,31)


@pytest.mark.parametrize('value',[0,.5,4.1,True,float('nan'),float('inf')])
def test_invalid_calibration_is_rejected(value: float) -> None:
    with pytest.raises(ValueError):
        calibrated_phase_intervals(dim_train(),31,intensity_scale=value)
    with pytest.raises(ValueError):
        DropletDetector(DetectorConfig(generation_phase_intensity_scale=value),DebugConfig())
    with pytest.raises(ValueError):
        measurement_scale({'phase_intensity_scale':value})


def test_pipeline_profile_is_explicit_and_noise_guard_is_reported() -> None:
    detector = DropletDetector(DetectorConfig(measurement_mode='generation_plug',
        generation_phase_mode='transverse_bounded',generation_phase_intensity_scale=2),DebugConfig())
    detector.declare_pixel_cross_section(31,reason='test')
    trace = {}
    result = detector.detect(dim_train(),channel_width_px=31,flow_axis='x',trace=trace)
    assert len(result.plug_lengths_px) == 3
    assert trace['phase_diagnostics']['raw_contrast_snr'] >= 12
    assert trace['phase_diagnostics']['intensity_scale'] == 2


def test_rejection_diagnostics_explain_filaments_without_changing_results() -> None:
    image = dim_train()
    image[11:21] += 20
    trace = {}
    expected = calibrated_phase_intervals(image, 31, intensity_scale=2)
    assert calibrated_phase_intervals(image, 31, intensity_scale=2, diagnostics=trace) == expected == []
    rejected = trace['candidate_rejections']
    assert len(rejected) == 3
    assert all(r['reason'] == 'flank_curvature' for r in rejected)
    assert all(max(abs(r['left_curvature']), abs(r['right_curvature'])) > 12 for r in rejected)
    json.dumps(trace, allow_nan=False)


def test_reused_diagnostics_do_not_retain_prior_frame_rejections() -> None:
    trace = {}
    truncated = np.roll(dim_train(), -80, axis=1)
    expected = calibrated_phase_intervals(truncated, 31, intensity_scale=2)
    assert calibrated_phase_intervals(truncated, 31, intensity_scale=2, diagnostics=trace) == expected
    assert trace['candidate_rejections']
    # Carrier rejection occurs before endpoints exist for this seed.
    for rejected in trace['candidate_rejections']:
        if rejected['reason'] == 'carrier_evidence':
            assert rejected['floor_failed'] or rejected['contrast_failed']
            assert 'left' not in rejected and 'right' not in rejected
    calibrated_phase_intervals(dim_train(jet=True), 31, intensity_scale=2, diagnostics=trace)
    assert trace['candidate_rejections'] == []
    assert trace['status'] == 'raw_signal_unresolved'
