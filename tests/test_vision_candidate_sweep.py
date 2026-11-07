from __future__ import annotations

import numpy as np
import pytest

from test_phase_intensity_calibration import dim_train
from tools.vision_candidate_sweep import METHODS, detect_variant, preprocess, fast_displacement
from tools.cross_domain_vision_lab import estimate_displacement
from backend.vision.capsule_profile import calibrated_phase_intervals


@pytest.mark.parametrize('method',METHODS)
def test_offline_variants_preserve_blank_and_continuous_phase(method):
    for image in (np.full((32,560),50,np.uint8),dim_train(jet=True)):
        assert detect_variant(image,31,method=method,intensity_scale=2) == []


def test_baseline_and_multiscale_keep_synthetic_object_identity():
    image = dim_train()
    expected = calibrated_phase_intervals(image,31,intensity_scale=2)
    assert detect_variant(image,31,method='baseline',intensity_scale=2) == expected
    consensus = detect_variant(image,31,method='multiscale_endpoints',intensity_scale=2)
    assert len(consensus) == len(expected) == 3
    assert all(max(abs(a-c),abs(b-d)) <= 3 for (a,b),(c,d) in zip(expected,consensus))
    assert detect_variant(image,31,method='weak_smoothing_guard',intensity_scale=2) == expected


def test_preprocessing_does_not_mutate_source_and_rejects_unknown_method():
    image = dim_train();copy = image.copy()
    for method in ['median_3','gaussian_06','bilateral','local_quantile_4w','morphological_4w']:
        assert preprocess(image,method).shape == image.shape
        np.testing.assert_array_equal(image,copy)
    with pytest.raises(ValueError):
        detect_variant(image,31,method='unknown')


@pytest.mark.parametrize('shift',[-100,-27,0,27,100])
def test_vectorized_motion_preserves_reference_decisions(shift):
    rng = np.random.default_rng(18)
    a = rng.normal(size=529).astype(np.float32)
    b = (np.roll(a,shift)*2+5).astype(np.float32)
    reference = estimate_displacement(a,b,34)
    fast = fast_displacement(a,b,34)
    assert fast['accepted'] == reference['accepted']
    assert fast['shift_px'] == reference['shift_px'] == shift
    assert fast['correlation'] == pytest.approx(reference['correlation'],abs=1e-6)
    assert fast['separated_peak_margin'] == pytest.approx(reference['separated_peak_margin'],abs=1e-6)


def test_vectorized_motion_retains_periodic_and_blank_rejection():
    periodic = np.sin(np.arange(560)*2*np.pi/70)
    assert not fast_displacement(periodic,np.roll(periodic,17),31)['accepted']
    assert not fast_displacement(np.zeros(560),np.zeros(560),31)['accepted']
    with pytest.raises(ValueError):
        fast_displacement(np.zeros(100),np.zeros(99),31)
