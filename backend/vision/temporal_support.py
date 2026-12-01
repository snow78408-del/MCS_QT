"""Conservative temporal correspondence; appearance alone cannot resolve aliasing."""
from __future__ import annotations

from dataclasses import dataclass
import math
from scipy.optimize import linear_sum_assignment
import numpy as np


@dataclass(frozen=True)
class TemporalReviewSettings:
    maximum_speed_px_s: float
    maximum_frame_gap_s: float
    bound_source: str

    def __post_init__(self) -> None:
        if (not all(math.isfinite(v) and v > 0 for v in (self.maximum_speed_px_s, self.maximum_frame_gap_s))
                or not isinstance(self.bound_source,str) or not self.bound_source.strip()):
            raise ValueError('Temporal review requires a documented speed bound and frame gap')


def bracketed_candidates(earlier, proposals, later, *, timestamps, width: int,
                         direction: str, settings: TemporalReviewSettings) -> list:
    """Find unique moving proposals bracketed by accepted detections on both sides."""
    if direction not in {'left_to_right', 'right_to_left'}:
        raise ValueError('Temporal review requires a known flow direction')
    gaps = np.diff(np.asarray(timestamps,dtype=float))
    if len(gaps) != 2 or not np.isfinite(gaps).all() or min(gaps) <= 0 or max(gaps) > settings.maximum_frame_gap_s:
        return []
    sources = (earlier, proposals, later)
    pitches = [np.diff(sorted((a+b)/2 for a,b in pairs)) for pairs in sources if len(pairs)>1]
    shifts = gaps*settings.maximum_speed_px_s
    if pitches and max(shifts) >= .5*min(min(p) for p in pitches):
        return []
    if direction == 'right_to_left':
        earlier, proposals, later = [[(width-b,width-a) for a,b in pairs] for pairs in sources]
    links_before = associate_intervals(earlier,proposals,maximum_forward_shift_px=shifts[0])
    links_after = associate_intervals(proposals,later,maximum_forward_shift_px=shifts[1])
    if not links_before['qualified'] or not links_after['qualified']:
        return []
    incoming = {r['current_index'] for r in links_before['matches'] if r['shift_px'] >= 1.}
    outgoing = {r['previous_index'] for r in links_after['matches'] if r['shift_px'] >= 1.}
    return sorted(incoming & outgoing)


def associate_intervals(previous, current, *, maximum_forward_shift_px: float | None = None,
                        length_relative_tolerance: float = .25) -> dict:
    """Only a separately justified motion bound can qualify a correspondence.

    The images may contain indistinguishable droplets separated by many pitches
    per camera frame. Missing a match is never proof of absent generation.
    """
    for intervals in (previous, current):
        for a, b in intervals:
            if not np.isfinite([a, b]).all() or not 0 <= a < b:
                raise ValueError("Invalid temporal candidate interval")
    if not 0 < length_relative_tolerance < 1:
        raise ValueError("Invalid length association tolerance")
    if maximum_forward_shift_px is None:
        return dict(status="motion_bound_missing", matches=[], qualified=False,
                    previous_candidates=len(previous), current_candidates=len(current))
    if not math.isfinite(maximum_forward_shift_px) or maximum_forward_shift_px <= 0:
        raise ValueError("Independent positive motion bound required")
    cost = np.full((len(previous), len(current)), 1e6)
    for i, (a, b) in enumerate(previous):
        for j, (c, d) in enumerate(current):
            shift = (c + d - a - b) / 2
            if (0 <= shift <= maximum_forward_shift_px
                    and abs((d - c) / (b - a) - 1) <= length_relative_tolerance):
                cost[i, j] = shift
    eligible = cost < 1e6
    matches = []
    if cost.size:
        ii, jj = linear_sum_assignment(cost)
        for i, j in zip(ii, jj):
            if eligible[i, j] and eligible[i].sum() == 1 and eligible[:, j].sum() == 1:
                matches.append(dict(previous_index=int(i), current_index=int(j), shift_px=float(cost[i, j])))
    ambiguous = bool(np.any(eligible.sum(axis=0) > 1) or np.any(eligible.sum(axis=1) > 1))
    return dict(status="ambiguous" if ambiguous else "bounded_correspondences", matches=matches,
                qualified=bool(matches) and not ambiguous, maximum_forward_shift_px=maximum_forward_shift_px,
                physical_detachment_proven=False)


def fuse_temporal_candidates(anchors, proposals, previous, following, *, width: int,
                             maximum_forward_shift_px: float | None = None) -> dict:
    """Keep conservative measurements; new research candidates require two matches.

    Accepted temporal candidates still require phase/geometry validation before
    physical measurement use. Unknown motion bounds leave all additions pending.
    """
    anchors = [tuple(map(float, p)) for p in anchors]
    proposals = [tuple(map(float, p)) for p in proposals]
    for intervals in (anchors, proposals):
        for i, (a, b) in enumerate(intervals):
            if not np.isfinite([a, b]).all() or not 0 <= a < b < width:
                raise ValueError("Invalid fusion interval")
            if i and intervals[i-1][1] >= a:
                raise ValueError("Fusion objects must be ordered and disjoint")
    forward = associate_intervals(previous, proposals, maximum_forward_shift_px=maximum_forward_shift_px)
    backward = associate_intervals(proposals, following, maximum_forward_shift_px=maximum_forward_shift_px)
    supported = ({r["current_index"] for r in forward["matches"]}
                 & {r["previous_index"] for r in backward["matches"]})
    if not forward["qualified"] or not backward["qualified"]:
        supported = set()
    additions, pending = [], []
    for i, pair in enumerate(proposals):
        if any(min(pair[1], b) > max(pair[0], a) for a, b in anchors):
            continue
        (additions if i in supported else pending).append(pair)
    return dict(conservative_measurements=anchors, temporal_research_additions=additions,
                pending_additions=pending, previous_association=forward, following_association=backward,
                control_authorized=False, independent_drop_count=None)
