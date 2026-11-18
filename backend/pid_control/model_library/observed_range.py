"""Source-bound single-drop recurrence and operating-point mean envelopes.

Repeated small drops describe the observed population. They do not, by
themselves, establish a setpoint at which the mean size can be held.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class SizeFrame:
    chip_group: str
    session: str
    offset_s: float
    flow: tuple[float, float]
    source_sha256: str
    length_ratios: tuple[float, ...]
    measurement_domain: str

    def __post_init__(self) -> None:
        if (not self.chip_group or not self.session or not self.measurement_domain
                or not math.isfinite(self.offset_s) or self.offset_s < 0
                or len(self.flow) != 2 or any(not math.isfinite(q) or q <= 0 for q in self.flow)
                or len(self.source_sha256) != 64
                or any(c not in '0123456789abcdef' for c in self.source_sha256)
                or any(not math.isfinite(v) or v <= 0 for v in self.length_ratios)):
            raise ValueError('Source-bound finite complete-drop L/W measurements required')


@dataclass(frozen=True)
class RecurrencePolicy:
    band_width_ratio: float = 0.1
    window_s: float = 10.
    minimum_windows: int = 3
    minimum_frames: int = 5

    def __post_init__(self) -> None:
        if (any(isinstance(v, bool) or not math.isfinite(v) or v <= 0
                for v in (self.band_width_ratio, self.window_s))
                or any(type(v) is not int or v < 2 for v in (self.minimum_windows, self.minimum_frames))):
            raise ValueError('Positive recurrence band and independent time support required')


def _recurring_band(samples: list[dict], policy: RecurrencePolicy, *, upper: bool) -> dict | None:
    if not samples:
        return None
    ordered = sorted(samples, key=lambda r: r['ratio'], reverse=upper)
    values = np.asarray([(-1 if upper else 1)*r['ratio'] for r in ordered])
    # Sliding bands retain actual measurements; no interpolation supplies an
    # unobserved small drop between two flow settings.
    frame_counts, window_counts = Counter(), Counter()
    right = 0
    for index, edge in enumerate(values):
        while right < len(values) and values[right] <= edge+policy.band_width_ratio:
            frame_counts[ordered[right]['sha256']] += 1
            window_counts[ordered[right]['window']] += 1
            right += 1
        if len(frame_counts) >= policy.minimum_frames and len(window_counts) >= policy.minimum_windows:
            rows = ordered[index:right]
            frames = set(frame_counts)
            return dict(value_ratio=float(np.median([r['ratio'] for r in rows])),
                        observed_band_ratio=[float(min(r['ratio'] for r in rows)),
                                             float(max(r['ratio'] for r in rows))],
                        drops=len(rows), source_frames=len(frames), time_windows=len(window_counts),
                        flows=sorted({r['flow'] for r in rows}),
                        source_sha256=sorted(frames))
        for counts, key in ((frame_counts, ordered[index]['sha256']),
                            (window_counts, ordered[index]['window'])):
            counts[key] -= 1
            if not counts[key]:
                del counts[key]
    return None


def observed_envelope(frames: list[SizeFrame], policy: RecurrencePolicy | None = None) -> dict:
    """Report individual recurrence separately from sampled time-window means.

    Empty reviewed frames remain unresolved observations. Frame means receive
    equal weight within a time window, so crowded photographs cannot dominate
    the operating-point response merely by containing more drops.
    """
    policy = policy or RecurrencePolicy()
    if not frames or len({(r.chip_group, r.measurement_domain) for r in frames}) != 1:
        raise ValueError('One chip and one measurement definition per envelope required')
    unique = {}
    for frame in frames:
        previous = unique.get(frame.source_sha256)
        if previous is not None and (previous.flow != frame.flow or previous.length_ratios != frame.length_ratios):
            raise ValueError('Conflicting measurements or input attribution for the same source image')
        unique.setdefault(frame.source_sha256, frame)
    samples = []
    windows = defaultdict(list)
    for row in unique.values():
        window = (row.session, row.flow, math.floor(row.offset_s/policy.window_s))
        samples.extend(dict(ratio=v, sha256=row.source_sha256, window=window, flow=row.flow)
                       for v in row.length_ratios)
        if row.length_ratios:
            windows[window].append(float(np.mean(row.length_ratios)))
    window_means = [dict(session=key[0], flow=list(key[1]),
                         start_s=key[2]*policy.window_s, sampled_frame_count=len(values),
                         mean_ratio=float(np.mean(values))) for key, values in sorted(windows.items())]
    conditions = []
    for flow in sorted({r.flow for r in unique.values()}):
        rows = [r for r in window_means if tuple(r['flow']) == flow]
        conditions.append(dict(flow=list(flow), valid_sampled_windows=len(rows),
                               mean_ratio=float(np.mean([r['mean_ratio'] for r in rows])) if rows else None))
    valid = [r['mean_ratio'] for r in conditions if r['mean_ratio'] is not None]
    flow_ratios = [r.flow[0]/r.flow[1] for r in unique.values()]
    low_flow_ratio, high_flow_ratio = min(flow_ratios), max(flow_ratios)
    edge_samples = [r for r in samples if r['flow'][0]/r['flow'][1] in (low_flow_ratio, high_flow_ratio)]
    return dict(
        schema='observed-drop-envelope-v1', chip_group=frames[0].chip_group,
        measurement_domain=frames[0].measurement_domain, unit='source_axial_length/inner_wall_width',
        input_frames=len(frames), unique_source_frames=len(unique), duplicates_removed=len(frames)-len(unique),
        unresolved_frames=sum(not r.length_ratios for r in unique.values()), drops=len(samples),
        observed_extrema_ratio=[min(r['ratio'] for r in samples), max(r['ratio'] for r in samples)] if samples else None,
        recurring_lower=_recurring_band(samples, policy, upper=False),
        recurring_upper=_recurring_band(samples, policy, upper=True),
        edge_flow_recurring_upper=_recurring_band(edge_samples, policy, upper=True),
        operating_point_mean_range_ratio=[min(valid), max(valid)] if valid else None,
        operating_points=conditions, sampled_window_means=window_means,
        recurrence_policy=dict(band_width_ratio=policy.band_width_ratio, window_s=policy.window_s,
                               minimum_windows=policy.minimum_windows, minimum_frames=policy.minimum_frames),
        interpretation='sampled single-drop recurrence and condition means; no unmeasured inter-node observations',
        unsampled_between_flow_values=True, sustained_control_range_proven=False,
        physical_scale_validated=False, control_authorized=False,
    )
