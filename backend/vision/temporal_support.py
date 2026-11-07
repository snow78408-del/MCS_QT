"""Conservative temporal correspondence; appearance alone cannot resolve aliasing."""
from __future__ import annotations

import math
from scipy.optimize import linear_sum_assignment
import numpy as np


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
