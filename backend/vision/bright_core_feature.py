"""Causal offline axial luminance features, with unresolved physical phase."""
from __future__ import annotations

from collections import deque
import math

import cv2
import numpy as np
from scipy.signal import find_peaks, peak_widths


FEATURE_DOMAIN = "positive_p90_axial_modulation_width_px_v1"


class BrightCoreObserver:
    """Measure the twenty-percent-prominence width of changing bright signals.

    The background uses preceding profiles only. The candidate can include
    optical wall or carrier structure. Phase identity requires separate review.
    The feature never supplies control feedback.
    """

    def __init__(self) -> None:
        self._profiles: deque[tuple[float, np.ndarray]] = deque(maxlen=30)
        self._last: float | None = None
        self._shape: tuple[int, int] | None = None

    def reset(self) -> None:
        self._profiles.clear()
        self._last = None
        self._shape = None

    def observe(self, gray: np.ndarray, channel: float, stamp: float) -> dict:
        if (gray.ndim != 2 or gray.shape[0] < 18 or not np.isfinite(gray).all()
                or not math.isfinite(channel) or channel < 14 or channel > gray.shape[0]):
            raise ValueError("finite grayscale channel geometry required")
        if not math.isfinite(stamp) or self._last is not None and stamp <= self._last:
            raise ValueError("strictly increasing source timestamps required")
        if self._shape is not None and gray.shape != self._shape:
            raise ValueError("reset optical observer after geometry change")
        if self._last is not None and stamp - self._last > .5:
            self.reset()
        self._last, self._shape = stamp, gray.shape
        while self._profiles and self._profiles[0][0] < stamp - 3.:
            self._profiles.popleft()
        height = gray.shape[0]
        profile = np.percentile(gray[int(height * .2):int(height * .95)], 90, axis=0)
        result = dict(status="background_warmup", intervals=[], widths_px=[],
                      feature=FEATURE_DOMAIN,
                      physical_diameter_validated=False, droplet_phase_validated=False,
                      control_authorized=False)
        if len(self._profiles) >= 20 and stamp - self._profiles[0][0] >= 1.:
            background = np.percentile([row for _, row in self._profiles], 10, axis=0)
            raw = profile - background
            raw -= np.percentile(raw, 20)
            smooth = cv2.GaussianBlur(raw.astype(np.float32)[None, :], (0, 0), 1.5).ravel()
            residual = raw - smooth
            noise = max(.25, float(1.4826 * np.median(abs(residual - np.median(residual)))))
            threshold = max(2., 6. * noise)
            peaks, properties = find_peaks(smooth, prominence=threshold, distance=max(4, int(channel * .6)))
            intervals = []
            if len(peaks):
                widths, _, lefts, rights = peak_widths(smooth, peaks, rel_height=.8)
                for width, left, right, prominence in zip(widths, lefts, rights, properties["prominences"]):
                    if channel * .25 <= width <= channel * 6 and left >= 4 and right < gray.shape[1] - 4:
                        a, b = int(math.ceil(left)), int(math.floor(right))
                        flank = max(4, int(channel * .3))
                        before, after = profile[max(0, a-flank):a], profile[b:min(len(profile), b+flank)]
                        if b <= a or len(before) < flank or len(after) < flank:
                            continue
                        contrast = float(np.percentile(profile[a:b], 75) - max(np.mean(before), np.mean(after)))
                        if contrast < max(2., 4. * noise):
                            continue
                        intervals.append(dict(left=float(left), right=float(right), width_px=float(width),
                                              prominence=float(prominence), snr=float(prominence / noise),
                                              raw_flank_contrast_gray=contrast))
            result.update(status="features" if intervals else "unresolved", intervals=intervals,
                          widths_px=[row["width_px"] for row in intervals], noise_gray=noise,
                          minimum_prominence_gray=threshold, background_samples=len(self._profiles))
        self._profiles.append((stamp, profile))
        return result
