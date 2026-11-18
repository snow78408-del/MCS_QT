from __future__ import annotations

import numpy as np
import pytest

from backend.vision.bright_core_feature import BrightCoreObserver


def frame(shift=0):
    image = np.full((30, 400), 60., dtype=np.float32)
    image[8:24, 30:36] = 90.  # Stationary bright artifact.
    for start in (70 + shift, 190 + shift):
        image[9:25, start:start + 35] += 15.
    return image


def test_causal_feature_ignores_static_brightness_and_retains_moving_cores():
    observer = BrightCoreObserver()
    result = None
    for i in range(60):
        result = observer.observe(frame((i * 7) % 55), 30., 100. + i * .1)
    assert result["status"] == "features"
    assert all(row["left"] > 40 for row in result["intervals"])
    assert all(row["raw_flank_contrast_gray"] >= 2. for row in result["intervals"])
    assert all(30. < row["width_px"] < 40. for row in result["intervals"])
    assert not result["physical_diameter_validated"] and not result["control_authorized"]


def test_source_gap_restarts_background_and_repeated_time_is_rejected():
    observer = BrightCoreObserver()
    for i in range(30):
        observer.observe(frame((i * 7) % 55), 30., 100. + i * .1)
    assert observer.observe(frame(), 30., 110.)["status"] == "background_warmup"
    with pytest.raises(ValueError, match="timestamps"):
        observer.observe(frame(), 30., 110.)


def test_identical_source_has_no_moving_feature_and_source_is_unchanged():
    observer = BrightCoreObserver()
    image = frame()
    before = image.copy()
    for i in range(40):
        result = observer.observe(image, 30., 100. + i * .1)
    assert result["intervals"] == []
    assert np.array_equal(image, before)
