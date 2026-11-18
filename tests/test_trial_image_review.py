from __future__ import annotations

import pytest

from tools.review_trial_images import difference, matched_online


def test_missing_identity_does_not_use_nearby_frame():
    fact = dict(hardware_frame_id=10, host_monotonic_s=2.)
    assert matched_online(fact, {11: dict(capture_monotonic=2.001)}) is None


def test_matching_identity_requires_capture_time_agreement():
    fact = dict(hardware_frame_id=10, host_monotonic_s=2.)
    with pytest.raises(ValueError, match='inconsistent'):
        matched_online(fact, {10: dict(capture_monotonic=3.)})


def test_count_mismatch_is_unresolved_not_zero_error():
    assert difference([70., 80.], [70.]) is None
    assert difference([], []) == 0.
    assert difference([70., 80.], [70., 81.]) == 1.
