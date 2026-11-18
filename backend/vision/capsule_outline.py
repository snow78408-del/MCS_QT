"""Explicit bright-capsule phase candidate; no automatic phase switching."""
from __future__ import annotations

import cv2
import numpy as np
from collections import deque
import math


class CapsuleOutlineObserver:
    """Bounded causal background for offline/explicit shadow evaluation only.

    Never supplies live control measurements. Background uses preceding frames,
    not future frames; a geometry change requires a new instance or reset.
    """

    def __init__(self) -> None:
        self._profiles: deque[tuple[float, np.ndarray]] = deque(maxlen=320)
        self._shape: tuple[int, int] | None = None
        self._last: float | None = None

    def reset(self) -> None:
        self._profiles.clear()
        self._shape = None
        self._last = None

    def observe(self, gray: np.ndarray, channel: float, stamp: float) -> tuple[list[tuple[int, int]], dict]:
        if not math.isfinite(stamp) or (self._last is not None and stamp <= self._last):
            raise ValueError('strictly increasing finite capture time required')
        if gray.ndim != 2 or gray.shape[0] < 18 or not 14 <= channel <= gray.shape[0]:
            raise ValueError('valid rectified grayscale geometry required')
        if self._shape is not None and gray.shape != self._shape:
            raise ValueError('geometry changed; reset shadow observer')
        # A source gap discards stale optical history rather than joining runs.
        if self._last is not None and stamp - self._last > .5:
            self.reset()
        self._shape = gray.shape
        self._last = stamp
        while self._profiles and self._profiles[0][0] < stamp - 3:
            self._profiles.popleft()
        h = gray.shape[0]
        profile = gray[int(h*.35):int(h*.65)].mean(0) - gray[int(h*.76):int(h*.94)].mean(0)
        info: dict = dict(status='background_warmup', control_qualified=False)
        intervals: list[tuple[int, int]] = []
        if len(self._profiles) >= 20 and stamp - self._profiles[0][0] >= 1:
            background = np.percentile([p for _, p in self._profiles], 15, axis=0)
            intervals = capsule_outline_intervals(gray, channel, background=background, diagnostics=info)
            info['status'] = 'candidates' if intervals else 'unresolved'
        self._profiles.append((stamp, profile))
        return intervals, info


def capsule_outline_intervals(gray: np.ndarray, channel: float, *, background: np.ndarray | None = None,
                              diagnostics: dict | None = None) -> list[tuple[int, int]]:
    """Resolve bright cores bounded by their dark lower capsule outline.

    This optical phase must be selected from reviewed images. It is independent
    of target diameter and does not fall back to the opposite phase.
    """
    if gray.ndim != 2:
        raise ValueError('grayscale capsule strip required')
    h, w = gray.shape
    if not np.isfinite(channel) or not 14 <= channel <= h or h < 18 or w < max(100, h * 3):
        return []
    centre = gray[int(h * .35):int(h * .65)].mean(axis=0)
    lower = gray[int(h * .76):int(h * .94)].mean(axis=0)
    raw = centre - lower
    if background is not None:
        if background.shape != raw.shape or not np.isfinite(background).all():
            raise ValueError('finite matching background profile required')
        raw = raw - background
    signal = cv2.GaussianBlur(raw.astype(np.float32).reshape(1, -1), (0, 0), 2.).ravel()
    low, high = np.percentile(signal, [15, 85])
    noise = max(.25, float(1.4826 * np.median(abs(raw - signal - np.median(raw - signal)))))
    if diagnostics is not None:
        diagnostics.update(raw_span=float(high - low), raw_noise=noise, phase='bright_core_over_lower_outline')
    if high - low < 8 or (high - low) / noise < 12:
        return []
    # Require both dark-outline body support and a return to carrier.
    # Pure shading and an unbroken body do not establish both optical states.
    if high < 8 or low > 5:
        return []
    level = low + .2 * (high - low)
    changes = np.diff(np.r_[0, (signal > level).astype(np.int8), 0])
    pairs = list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))
    accepted = []
    for a, b in pairs:
        length = b - a
        margin = max(4, int(channel * .2))
        if not channel * 1.3 <= length <= channel * 5 or a < margin or b >= w - margin:
            continue
        flank = max(4, int(channel * .35))
        left, right = signal[max(0, a-flank):a], signal[b:min(w, b+flank)]
        if len(left) < flank or len(right) < flank:
            continue
        if max(float(np.median(left)), float(np.median(right))) > level:
            continue
        accepted.append((int(a), int(b)))
    if diagnostics is not None:
        diagnostics.update(seed_count=len(pairs), bounded_count=len(accepted))
    return accepted
