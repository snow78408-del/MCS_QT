from __future__ import annotations

import cv2
import numpy as np
import pytest

from backend.vision.fixed_artifact_mask import confirmed_dark_artifact_mask, contour_intersects_artifact


def test_confirmed_static_spot_is_masked_and_passing_body_remains_visible():
    frames = []
    for i in range(30):
        frame = np.full((80, 140), 80, np.uint8)
        cv2.ellipse(frame, (68, 40), (3, 8), 0, 0, 360, 20, -1)
        cv2.circle(frame, (20 + i * 3, 46), 3, 25, -1)
        frames.append(frame)
    originals = [frame.copy() for frame in frames]
    mask = confirmed_dark_artifact_mask(frames, (55, 24, 28, 34))
    assert mask[40, 68] > 0
    assert not mask[:, :55].any()
    assert not mask[46, 56]
    assert all(np.array_equal(before, after) for before, after in zip(originals, frames))
    assert contour_intersects_artifact(np.array([[60, 30], [80, 30], [80, 55], [60, 55]]), mask)
    assert not contour_intersects_artifact(np.array([[10, 30], [30, 30], [30, 55], [10, 55]]), mask)


def test_stationary_uniform_area_does_not_invent_an_artifact():
    frames = [np.full((50, 80), 60, np.uint8) for _ in range(20)]
    assert not confirmed_dark_artifact_mask(frames, (10, 10, 20, 20)).any()
    with pytest.raises(ValueError, match="twenty"):
        confirmed_dark_artifact_mask(frames[:2], (10, 10, 20, 20))


def test_low_contrast_noisy_stationary_spot_survives_temporal_calibration():
    rng = np.random.default_rng(41)
    frames = []
    for _ in range(30):
        source = np.full((60, 80), 65., np.float32)
        cv2.ellipse(source, (40, 30), (3, 8), 0, 0, 360, 53., -1)
        frames.append(np.clip(source + rng.normal(0., 1.5, source.shape), 0, 255).astype(np.uint8))
    mask = confirmed_dark_artifact_mask(frames, (25, 10, 30, 40))
    assert mask[30, 40] > 0
    assert np.count_nonzero(mask) < 300
