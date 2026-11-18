"""Masks for operator-identified stationary image contamination."""
from __future__ import annotations

import cv2
import numpy as np


def confirmed_dark_artifact_mask(frames: list[np.ndarray], confirmed_roi: tuple[int, int, int, int]) -> np.ndarray:
    """Require repeated dark support inside an explicitly confirmed artifact ROI.

    The caller supplies a reviewed contamination region. Stationarity by itself
    cannot distinguish a stopped droplet from contamination.
    """
    if len(frames) < 20 or len({frame.shape for frame in frames}) != 1:
        raise ValueError("at least twenty same-shape source images required")
    if any(frame.ndim != 2 or frame.dtype != np.uint8 for frame in frames):
        raise ValueError("original grayscale uint8 images required")
    x, y, width, height = confirmed_roi
    shape = frames[0].shape
    if min(x, y) < 0 or min(width, height) < 3 or x + width > shape[1] or y + height > shape[0]:
        raise ValueError("confirmed artifact region must be inside the source image")
    samples = np.stack([frame[y:y+height, x:x+width] for frame in frames]).astype(np.float32)
    # A high temporal quantile suppresses transient passing dark structures.
    persistent = np.percentile(samples, 90, axis=0)
    background = cv2.GaussianBlur(np.median(samples, axis=0), (0, 0), 5.)
    residual = samples - np.median(samples, axis=0)[None]
    noise = max(.5, float(1.4826 * np.median(abs(residual - np.median(residual)))))
    # Calibration is a temporal aggregate. Retain a three-gray-level contrast
    # floor and account for the uncertainty of the aggregate estimate.
    supported = ((background - persistent) >= max(3., 5. * noise / np.sqrt(len(frames)))).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(supported)
    selected = np.zeros_like(supported)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= 3:
            selected[labels == index] = 255
    selected = cv2.dilate(selected, np.ones((5, 5), np.uint8))
    mask = np.zeros(shape, np.uint8)
    mask[y:y+height, x:x+width] = selected
    return mask


def contour_intersects_artifact(contour: np.ndarray, mask: np.ndarray) -> bool:
    """Occluded contours remain ineligible for a complete size measurement."""
    points = np.asarray(contour)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("finite source-image polygon required")
    if (points[:, 0].min() < 0 or points[:, 1].min() < 0
            or points[:, 0].max() >= mask.shape[1] or points[:, 1].max() >= mask.shape[0]):
        raise ValueError("polygon outside artifact-mask coordinates")
    region = np.zeros_like(mask)
    cv2.fillPoly(region, [np.rint(points).astype(np.int32)], 255)
    return bool(np.any((region > 0) & (mask > 0)))
