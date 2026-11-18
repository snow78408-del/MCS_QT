"""Continuous candidate-change alarm; candidates never become size feedback."""
from __future__ import annotations

from collections import deque
import math

import numpy as np


class CycleCandidateMonitor:
    """Debounce changes against the current acquisition window, without GPU IO.

    A persistent change requests fresh model review. It is deliberately not
    classified as an optical error, physical disturbance or a no-droplet state.
    Callers serialize access with the observer lock.
    """

    def __init__(self, *, persistence_s: float = .5, relative_change: float = .2):
        if not (math.isfinite(persistence_s) and persistence_s > 0
                and math.isfinite(relative_change) and 0 < relative_change < 1):
            raise ValueError('Positive bounded monitor thresholds required')
        self.persistence_s, self.relative_change = persistence_s, relative_change
        self.reset()

    def reset(self) -> None:
        self._index = None
        self._baseline = deque(maxlen=128)
        self._pending = None
        self._alarm = None
        self._latest = None

    def observe(self, *, stamp: float, index: int, acquisition: bool,
                intervals, geometry_valid: bool, hardware_frame_id: int) -> dict:
        if self._index != index:
            self._index = index
            self._baseline.clear()
            self._pending = None
        values = [float(b-a) for a, b in intervals if math.isfinite(a) and math.isfinite(b) and b > a]
        value = float(np.median(values)) if values else None
        if acquisition and geometry_valid and value is not None:
            self._baseline.append(value)
        baseline = float(np.median(self._baseline)) if self._baseline else None
        reason = ('geometry_changed' if not geometry_valid else
                  'candidates_unresolved' if value is None else
                  'reference_unresolved' if len(self._baseline) < 3 else
                  'candidate_length_changed' if baseline is not None and abs(value/baseline-1) > self.relative_change
                  else None)
        if not acquisition:
            if reason is None:
                self._pending = None
            else:
                if (self._pending is None or reason != self._pending['reason']
                        or stamp-self._pending['last'] > max(.5, self.persistence_s)):
                    self._pending = dict(reason=reason, start=stamp, count=0)
                self._pending.update(last=stamp, count=self._pending['count']+1)
                if self._pending['count'] >= 3 and stamp-self._pending['start'] >= self.persistence_s-1e-9:
                    self._alarm = dict(reason=reason, detected_monotonic=stamp,
                        source_start=self._pending['start'], hardware_frame_id=hardware_frame_id)
        self._latest = dict(capture_monotonic=stamp, hardware_frame_id=hardware_frame_id,
            cycle_index=index, candidate_median_length_px=value, baseline_median_length_px=baseline,
            baseline_frames=len(self._baseline), review_required=self._alarm is not None,
            alarm=dict(self._alarm) if self._alarm else None,
            candidates_are_measurements=False)
        return self.snapshot()

    def confirm_review(self, *, source_start: float, valid: bool) -> None:
        # An older in-flight review cannot clear a later alarm. A new complete
        # window must actually have been reviewed at the new condition.
        if valid and self._alarm and source_start > self._alarm['detected_monotonic']:
            self._alarm = None
            if self._latest:
                self._latest.update(review_required=False, alarm=None)

    def snapshot(self) -> dict | None:
        if self._latest is None:
            return None
        return dict(self._latest, alarm=dict(self._alarm) if self._alarm else None,
                    review_required=self._alarm is not None)
