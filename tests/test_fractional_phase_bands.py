from __future__ import annotations

import numpy as np
import pytest

from tools.experimental_fractional_phase import _fractional_row_mean, calibrated_phase_intervals
from backend.vision.capsule_profile import calibrated_phase_intervals as production_phase
from test_phase_intensity_calibration import dim_train


def test_fractional_integration_preserves_constant_and_integer_means():
    a=np.arange(40,dtype=float)[:,None]*np.ones((1,120))
    assert np.allclose(_fractional_row_mean(a,2,8),a[2:8].mean(axis=0))
    assert np.allclose(_fractional_row_mean(np.ones_like(a)*7,2.3,8.9),7)


def test_fractional_boundary_has_no_integer_step():
    a=np.zeros((40,120));a[7]=100
    left=_fractional_row_mean(a,2,7.99999)
    right=_fractional_row_mean(a,2,8.00001)
    assert np.max(abs(left-right))<.001


def test_default_phase_definition_is_unchanged_and_option_is_explicit():
    image=dim_train()
    assert production_phase(image,31,intensity_scale=2)==calibrated_phase_intervals(image,31,intensity_scale=2,fractional_bands=False)
    assert calibrated_phase_intervals(image,31,intensity_scale=2)==calibrated_phase_intervals(image,31,intensity_scale=2,fractional_bands=False)
    assert len(calibrated_phase_intervals(image,31,intensity_scale=2,fractional_bands=True))==3
    with pytest.raises(ValueError,match='boolean'):
        calibrated_phase_intervals(image,31,fractional_bands=1)


def test_fractional_bands_do_not_rescue_continuous_or_blank_phase():
    for image in (dim_train(jet=True),np.full((32,560),50,np.uint8)):
        assert calibrated_phase_intervals(image,31,intensity_scale=2,fractional_bands=True)==[]
