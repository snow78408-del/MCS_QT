"""Bounded endpoint residuals for offline review only; no control integration."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def endpoint_features(gray: np.ndarray, left: float, right: float) -> np.ndarray:
    if (gray.ndim != 2 or min(gray.shape) < 6 or not np.isfinite(gray).all()
            or not np.isfinite([left, right]).all() or not 0 <= left < right < gray.shape[1]):
        raise ValueError("Invalid endpoint feature image or interval")
    height, _ = gray.shape
    values = []
    for endpoint in (left, right):
        xs = np.linspace(endpoint - 12, endpoint + 12, 13)
        ys = np.linspace(2, height - 3, 6)
        mx, my = np.meshgrid(xs, ys)
        patch = cv2.remap(gray.astype(np.float32), mx.astype(np.float32), my.astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        patch = (patch - patch.mean()) / max(float(patch.std()), 5.)
        values.extend(patch.ravel())
    return np.r_[values, (right - left) / 30].astype(float)


def bound_endpoint_proposals(existing, proposals, width: int, *, max_shift_px: float = 8.) -> list[tuple[float, float]]:
    if len(existing) != len(proposals) or not np.isfinite(max_shift_px) or max_shift_px <= 0:
        raise ValueError("Invalid endpoint correction contract")
    original = [tuple(map(float, p)) for p in existing]
    for i, (a, b) in enumerate(original):
        if not np.isfinite([a, b]).all() or not 0 <= a < b < width:
            raise ValueError("Invalid original interval")
        if i and original[i - 1][1] >= a:
            raise ValueError("Original intervals must be ordered and nonoverlapping")
    corrected = []
    for (a, b), proposed in zip(original, proposals):
        c, d = map(float, proposed)
        valid = (np.isfinite([c, d]).all() and 0 <= c < d < width
                 and max(abs(c - a), abs(d - b)) <= max_shift_px + 1e-12)
        corrected.append((c, d) if valid else (a, b))
    # Falling back can itself create an overlap with another proposal, so
    # propagate rejections to a fixed point; no body may split/merge/disappear.
    while True:
        bad = {j for i in range(len(corrected) - 1) if corrected[i][1] >= corrected[i + 1][0]
               for j in (i, i + 1)}
        changed = [i for i in bad if corrected[i] != original[i]]
        if not changed:
            break
        for i in changed:
            corrected[i] = original[i]
    return corrected


class ShadowEndpointCorrection:
    """Ridge regression over local patches; output has no physical authority."""

    def __init__(self, path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as model:
            self.mean = np.asarray(model["mean"], dtype=float)
            self.scale = np.asarray(model["scale"], dtype=float)
            self.coef = np.asarray(model["coef"], dtype=float)
            self.maximum_shift = float(model["maximum_shift_px"])
        if (self.mean.shape != (157,) or self.scale.shape != (157,) or self.coef.shape != (158, 2)
                or not all(np.isfinite(v).all() for v in (self.mean, self.scale, self.coef))
                or np.any(self.scale <= 0) or not 0 < self.maximum_shift <= 8):
            raise ValueError("Invalid shadow endpoint model")

    def predict(self, gray: np.ndarray, existing) -> list[tuple[float, float]]:
        if not existing:
            return []
        x = np.array([endpoint_features(gray, *pair) for pair in existing])
        shifts = np.c_[(x - self.mean) / self.scale, np.ones(len(x))] @ self.coef
        shifts = np.clip(shifts, -self.maximum_shift, self.maximum_shift)
        proposals = np.asarray(existing) + shifts
        return bound_endpoint_proposals(existing, proposals, gray.shape[1], max_shift_px=self.maximum_shift)
