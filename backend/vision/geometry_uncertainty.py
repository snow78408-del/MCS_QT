"""Per-candidate geometry sensitivity, separate from physical validity.

All intervals use the corresponding rectified strip's axial pixel coordinates.
This is a perturbation diagnostic, not an independent accuracy confidence bound.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence


GEOMETRY_VARIANTS = ('main', 'translation_-1', 'translation_+1', 'width_-1',
                     'width_+1', 'tilt_-1', 'tilt_+1')


def assess_geometry_variants(
    variants: Mapping[str, Sequence[Sequence[float]]],
    *, max_endpoint_spread_px: float = 2.,
) -> dict:
    """Preserve every main candidate; label unique matching and endpoint spread.

`consistent` means all seven algorithmic views agree within the supplied bound.
It does not imply a complete physical droplet or eligibility for feedback.
"""
    if set(variants) != set(GEOMETRY_VARIANTS):
        raise ValueError('All seven named geometry variants are required')
    if isinstance(max_endpoint_spread_px, bool) or not math.isfinite(max_endpoint_spread_px) or max_endpoint_spread_px < 0:
        raise ValueError('Endpoint spread limit must be finite and nonnegative')
    validated: dict[str, list[tuple[float, float]]] = {}
    for name, intervals in variants.items():
        checked = []
        for interval in intervals:
            if len(interval) != 2:
                raise ValueError('Each interval must have two endpoints')
            a, b = interval
            if isinstance(a, bool) or isinstance(b, bool) or not math.isfinite(a) or not math.isfinite(b) or a < 0 or b <= a:
                raise ValueError('Invalid candidate endpoints')
            checked.append((float(a), float(b)))
        if len(set(checked)) != len(checked):
            raise ValueError('Duplicate candidate intervals')
        validated[name] = checked
    main = validated['main']
    candidates = []
    used = {name:set() for name in GEOMETRY_VARIANTS if name != 'main'}
    for index, (left, right) in enumerate(main):
        matched = {'main': [left, right]}
        issues = {}
        for name in used:
            options = [(j, pair) for j, pair in enumerate(validated[name]) if min(right,pair[1])>max(left,pair[0])]
            if len(options) != 1:
                issues[name] = 'missing' if not options else 'split_or_ambiguous'
                continue
            j,(a,b) = options[0]
            if sum(min(b,d)>max(a,c) for c,d in main) != 1:
                issues[name] = 'merged_or_ambiguous'
                continue
            matched[name] = [a,b]
            used[name].add(j)
        ls = [v[0] for v in matched.values()]
        rs = [v[1] for v in matched.values()]
        lengths = [v[1]-v[0] for v in matched.values()]
        spread = max(max(ls)-min(ls), max(rs)-min(rs))
        status = 'unresolved' if issues else 'sensitive' if spread > max_endpoint_spread_px else 'consistent'
        candidates.append(dict(index=index, left=left, right=right, original_length=right-left,
                               status=status, matched_variants=len(matched), matched_endpoints=matched,
                               issues=issues, endpoint_spread_px=spread,
                               length_range_px=[min(lengths),max(lengths)],
                               range_incomplete=bool(issues), accepted_for_control=False))
    unmatched = {name:[j for j in range(len(validated[name])) if j not in indices] for name,indices in used.items()}
    counts = {state:sum(c['status']==state for c in candidates) for state in ('consistent','sensitive','unresolved')}
    if not main:
        state = 'no_main_candidate'
    elif counts['consistent'] == len(main) and not any(unmatched.values()):
        state = 'all_candidates_consistent'
    else:
        state = 'geometry_review_needed'
    return dict(state=state, candidates=candidates, counts=counts,
                unmatched_variant_indices=unmatched, max_endpoint_spread_px=max_endpoint_spread_px,
                physical_state='unreviewed', measurement_accepted=False, accepted_for_control=False)
