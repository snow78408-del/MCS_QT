from __future__ import annotations

import numpy as np
import pytest

from backend.vision.fluctuation_spectrum import cadence_blocks, spectrum_diagnostic


def test_irregular_timestamps_recover_periodic_signal_after_removing_linear_drift():
    rng = np.random.default_rng(1)
    t = np.cumsum(.05 + rng.uniform(-.005, .005, 1800))
    y = 20. + .2 * t + 3. * np.sin(2*np.pi*.8*t)
    result = spectrum_diagnostic(t, y)
    assert result["dominant_frequency_hz"] == pytest.approx(.8, abs=.015)
    assert result["linear_slope_per_s"] == pytest.approx(.2, abs=.005)
    assert result["above_command_sampling_ceiling"]
    assert not result["pump_cause_identified"] and not result["physical_control_bandwidth_verified"]


def test_burst_base_and_long_acquisition_gaps_are_never_spliced_for_a_single_fft():
    t = np.r_[np.arange(0., 1., .01), np.arange(1., 2., .05), np.arange(4., 5., .05)]
    modes = [True]*100 + [False]*40
    blocks = cadence_blocks(t, modes)
    assert blocks == [(0, 100), (100, 120), (120, 140)]


def test_missing_samples_are_not_zero_filled_and_sparse_coverage_has_no_peak():
    t = np.arange(200)*.05
    y = np.sin(t); y[::2] = np.nan
    result = spectrum_diagnostic(t, y)
    assert result["status"] == "insufficient_coverage" and result["dominant_frequency_hz"] is None
    assert result["finite_samples"] == 100


def test_constant_or_linear_signal_has_no_periodic_residual():
    t = np.arange(200)*.05
    for y in (np.ones(200), 2.+.3*t):
        assert spectrum_diagnostic(t, y)["status"] == "no_periodic_residual"


def test_bad_timestamps_and_large_missing_intervals_are_rejected_or_unresolved():
    with pytest.raises(ValueError):
        spectrum_diagnostic([0., 0.], [1., 2.])
    t = np.arange(200)*.05
    y = np.sin(t); y[70:100] = np.nan
    assert spectrum_diagnostic(t, y)["status"] == "large_measurement_gap"
