"""Review eligibility from actual image bounds and explicit uncertain regions."""

from __future__ import annotations

import math


def interval_review_status(interval, width: int, ignored_ranges=()) -> str:
    """No extra fixed edge strip: complete near-edge objects stay reviewable.

    This classifies evaluation scope, not physical droplet completeness. The
    detector's cap/flank checks and manual complete-object labels remain needed.
    """
    if (
        len(interval) != 2
        or type(width) is not int
        or width < 2
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in interval)
    ):
        raise ValueError("finite endpoints and original view width required")
    left, right = interval
    if not left < right:
        raise ValueError("ordered endpoints required")
    if left <= 0 or right >= width - 1:
        return "image_truncated"
    if any(min(right, b) > max(left, a) for a, b in ignored_ranges):
        return "explicit_uncertain_or_occluded_region"
    return "reviewable_candidate"
