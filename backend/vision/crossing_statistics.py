"""Bounded, time-aware image-track crossings; no motion prior is inferred from frames."""
from __future__ import annotations

from collections import deque
import math
import numpy as np

from .temporal_support import associate_intervals


class CrossingStatistics:
    """One measurement per uniquely associated left-to-right gate crossing.

    Caller supplies an independent motion bound and accepts phase identity.
    Without them, frame candidates remain diagnostic and cannot produce a
    distinct-object distribution. A break, view change or ambiguous step ends
    every active track; no identity is silently carried across that break.
    """

    def __init__(self, *, gate_x: float, maximum_speed_px_s: float | None = None,
                 bound_source: str = "", sample_capacity: int = 256) -> None:
        if (not math.isfinite(gate_x) or gate_x <= 0 or type(sample_capacity) is not int or sample_capacity < 2
                or (maximum_speed_px_s is not None and
                    (not math.isfinite(maximum_speed_px_s) or maximum_speed_px_s <= 0 or not bound_source.strip()))):
            raise ValueError("Invalid crossing-statistics configuration")
        self.gate_x = gate_x
        self.maximum_speed_px_s = maximum_speed_px_s
        self.bound_source = bound_source
        self.samples = deque(maxlen=sample_capacity)
        self.previous = []
        self.tracks = []
        self.time = None
        self.view = None
        self.next_id = 0
        self.total_crossings = 0
        self.frame_candidates = 0
        self.ambiguous_steps = 0

    def update(self, timestamp_s: float, intervals, *, view_id: str, phase_accepted: bool = False) -> dict:
        pairs = [tuple(map(float, p)) for p in intervals]
        if (not math.isfinite(timestamp_s) or not view_id or type(phase_accepted) is not bool
                or (self.time is not None and timestamp_s <= self.time)
                or any(not np.isfinite(p).all() or not 0 <= p[0] < p[1] for p in pairs)
                or any(a[1] >= b[0] for a, b in zip(pairs, pairs[1:]))):
            raise ValueError("Invalid image chronology or candidate intervals")
        self.frame_candidates += len(pairs)
        changed_view = self.view is not None and view_id != self.view
        dt = timestamp_s - self.time if self.time is not None else None
        max_shift = self.maximum_speed_px_s * dt if self.maximum_speed_px_s is not None and dt is not None else None
        reason = "initialise_tracks"
        matches = []
        accepted = phase_accepted and self.maximum_speed_px_s is not None and not changed_view
        # Image pitch cannot independently resolve alias order, but it can reject
        # a supplied bound that permits motion over indistinguishable neighbours.
        spacings = [np.diff([(a + b) / 2 for a, b in source])
                    for source in (self.previous, pairs) if len(source) >= 2]
        pitch = float(min(s.min() for s in spacings)) if spacings else None
        if changed_view:
            reason = "view_changed"
        elif not phase_accepted:
            reason = "phase_not_accepted"
        elif self.maximum_speed_px_s is None:
            reason = "independent_motion_bound_missing"
        elif max_shift is not None and pitch is not None and max_shift >= .5 * pitch:
            accepted = False
            reason = "temporal_alias_risk"
            self.ambiguous_steps += 1
        elif self.previous and max_shift is not None:
            link = associate_intervals(self.previous, pairs, maximum_forward_shift_px=max_shift)
            matches = link["matches"] if link["qualified"] else []
            accepted = accepted and link["qualified"]
            reason = link["status"]
            if not link["qualified"]:
                self.ambiguous_steps += 1
        current_tracks = [None] * len(pairs)
        events = []
        if accepted:
            for match in matches:
                i, j = match["previous_index"], match["current_index"]
                track = self.tracks[i]
                before, after = self.previous[i], pairs[j]
                if track is None:
                    continue
                current_tracks[j] = track
                c0, c1 = sum(before) / 2, sum(after) / 2
                if not track["counted"] and c0 < self.gate_x <= c1:
                    chosen = before if self.gate_x - c0 <= c1 - self.gate_x else after
                    event = dict(track_id=track["id"], timestamp_s=timestamp_s,
                                 estimated_crossing_s=float(self.time + (self.gate_x-c0)/(c1-c0)*dt),
                                 crossing_time_bracket_s=[self.time,timestamp_s],
                                 timing_assumption="linear motion between adjacent accepted observations",
                                 length_px=float(chosen[1] - chosen[0]), view_id=view_id)
                    self.samples.append(event)
                    self.total_crossings += 1
                    track["counted"] = True
                    events.append(event)
        # No uncertain edge is used to join fragments. All new fragments start
        # with a new ID and cannot be counted merely by appearing right of gate.
        for j in range(len(pairs)):
            if current_tracks[j] is None:
                self.next_id += 1
                current_tracks[j] = dict(id=self.next_id, counted=False)
        self.previous, self.tracks = pairs, current_tracks if phase_accepted else [None] * len(pairs)
        self.time, self.view = timestamp_s, view_id
        values = np.array([r["length_px"] for r in self.samples])
        return dict(reason=reason, events=events, total_qualified_image_crossings=self.total_crossings,
                    diagnostic_frame_candidates=self.frame_candidates, rolling_crossing_samples=len(values),
                    mean_length_px=float(values.mean()) if len(values) else None,
                    cv_percent=float(values.std(ddof=1) / values.mean() * 100) if len(values) >= 2 else None,
                    sample_capacity=self.samples.maxlen, ambiguous_steps=self.ambiguous_steps,
                    bound_source=self.bound_source, physical_generated_count=None, control_authorized=False)
