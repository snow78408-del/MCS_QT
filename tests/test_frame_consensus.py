from __future__ import annotations

import pytest
from backend.vision.frame_consensus import frame_size_consensus


@pytest.mark.parametrize(
    "sizes,excluded",
    [
        ([100.0, 101.0, 99.0, 160.0], [3]),
        ([45.0, 100.0, 101.0], [0]),
        ([100.0, 104.0, 130.0], [2]),
        ([100.0, 101.0], []),
        ([100.0, 101.0, 130.0, 131.0], []),
        ([80.0, 100.0, 120.0], []),
        ([100.0, 100.0, 100.0], []),
        ([], []),
    ],
)
def test_only_isolated_observations_outside_tight_majority_are_excluded(sizes, excluded):
    result = frame_size_consensus(sizes)
    assert result["raw_sizes"] == sizes
    assert result["excluded_indices"] == excluded
    assert result["cause"] == "unresolved_optical_or_physical_variation"
    assert result["exclusion_scope"] == "control_size_statistics_only"


def test_consensus_is_scale_and_order_invariant():
    assert frame_size_consensus([1.0, 1.01, 0.99, 1.6])["included"] == [True, True, True, False]
    assert frame_size_consensus([160.0, 100.0, 99.0, 101.0])["included"] == [False, True, True, True]


@pytest.mark.parametrize("sizes", [[0.0, 1.0], [-1.0], [[1.0, 2.0]], [float("nan")], [float("inf")]])
def test_invalid_size_inputs_are_rejected(sizes):
    with pytest.raises(ValueError):
        frame_size_consensus(sizes)
