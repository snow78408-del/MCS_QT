from __future__ import annotations

import numpy as np
import pytest

from test_phase_intensity_calibration import dim_train
from tools.cross_domain_vision_lab import (
    associate_observations, correct_spatial_bias, endpoint_uncertainty,
    fit_spatial_bias, local_noise_proposals, phase_components, estimate_displacement,
)


def test_spatial_correction_removes_only_declared_phase_bias():
    image = dim_train().astype(float)
    bias = np.linspace(-3, 3, image.shape[1])
    corrected = correct_spatial_bias(image, bias)
    np.testing.assert_allclose(phase_components(corrected)[0],
                               phase_components(image)[0]-bias, atol=1e-12)
    assert image.min() >= 0


def test_uniform_calibration_does_not_invent_spatial_structure():
    frames = [np.full((32,560), 50., dtype=float) for _ in range(10)]
    np.testing.assert_allclose(fit_spatial_bias(frames), 0)
    with pytest.raises(ValueError):
        fit_spatial_bias(frames[:2])


def test_local_noise_proposals_keep_negative_and_filament_guards():
    rng = np.random.default_rng(42)
    filament = dim_train()
    filament[11:21] += 20
    for image in [dim_train(jet=True), np.full((32,560),50,np.uint8),
                  rng.integers(43,57,(32,560),dtype=np.uint8), filament]:
        assert local_noise_proposals(image,31,intensity_scale=2) == []
    trace = {}
    assert len(local_noise_proposals(dim_train(),31,intensity_scale=2,diagnostics=trace)) == 3
    assert trace['measurement_accepted'] is False


def test_tracking_never_fills_gaps_or_duplicates_an_observation():
    before = [(30,100),(160,230)]
    after = [(35,105),(165,235)]
    assert associate_observations(before,after,31,frame_gap=1) == [(0,0),(1,1)]
    assert associate_observations(before,after,31,frame_gap=2) == []
    assert associate_observations(before,[],31,frame_gap=1) == []
    assert len(associate_observations([(30,100),(31,101)],[(35,105)],31,frame_gap=1)) == 1
    assert associate_observations(before,[(35,145)],31,frame_gap=1) == []


def test_length_uncertainty_accounts_for_correlated_endpoints():
    assert endpoint_uncertainty(2,2) == pytest.approx(np.sqrt(8))
    assert endpoint_uncertainty(2,2,4) == 0
    with pytest.raises(ValueError):
        endpoint_uncertainty(2,2,5)


def test_motion_estimate_rejects_periodic_identity_ambiguity():
    rng = np.random.default_rng(4)
    signal = rng.normal(size=560)
    unique = estimate_displacement(signal, np.roll(signal, 27), 31)
    assert unique['accepted'] and unique['shift_px'] == 27
    periodic = np.sin(np.arange(560)*2*np.pi/70)
    ambiguous = estimate_displacement(periodic, np.roll(periodic, 27), 31)
    assert not ambiguous['accepted'] and ambiguous['shift_px'] is None
    assert not estimate_displacement(np.zeros(560), np.zeros(560), 31)['accepted']
