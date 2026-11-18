from __future__ import annotations

import numpy as np
import pytest

from backend.vision.water_topology import classify_water_topology


def test_thin_neck_keeps_apparent_droplet_tip_attached_to_upstream():
    water = np.zeros((20, 100), np.uint8)
    water[5:15, 20:40] = 1
    water[9, 40:70] = 1
    water[7:13, 70:] = 1
    anchor = np.zeros_like(water)
    anchor[9, 98] = 1
    result = classify_water_topology(water, upstream_anchor_mask=anchor, visibility="visible")
    assert len(result["components"]) == 1
    assert result["components"][0]["kind"] == "unbroken_filament"
    assert not result["components"][0]["optical_endpoint_review_eligible"]


def test_true_gap_separates_droplet_from_upstream_thread():
    water = np.zeros((20, 100), np.uint8)
    water[:, 15:35] = 1
    water[5:15, 55:] = 1
    anchor = np.zeros_like(water)
    anchor[10, 99] = 1
    result = classify_water_topology(water, upstream_anchor_mask=anchor, visibility="visible",
                                    segmentation_verified=True, geometry_verified=True)
    assert [c["kind"] for c in result["components"]] == ["complete_droplet", "unbroken_filament"]
    assert result["components"][0]["optical_endpoint_review_eligible"]
    assert all(not c["feedback_eligible"] for c in result["components"])


@pytest.mark.parametrize("start,end", [(0, 20), (80, 100)])
def test_axially_cut_object_without_attachment_evidence_is_partial(start, end):
    water = np.zeros((20, 100), np.uint8)
    water[4:16, start:end] = 1
    result = classify_water_topology(water, visibility="visible")
    assert result["components"][0]["kind"] == "partial_droplet"


def test_empty_mask_does_not_invent_occlusion_or_stable_no_droplet():
    water = np.zeros((20, 100), np.uint8)
    assert classify_water_topology(water, visibility="visible")["status"] == "empty_segmentation_unresolved"
    assert classify_water_topology(water, visibility="occluded")["status"] == "occluded"


def test_unverified_mask_cannot_qualify_endpoints_even_for_an_isolated_component():
    water = np.zeros((20, 100), np.uint8)
    water[4:16, 20:40] = 1
    result = classify_water_topology(water, visibility="visible", geometry_verified=True)
    assert result["components"][0]["kind"] == "complete_droplet"
    assert not result["components"][0]["optical_endpoint_review_eligible"]


def test_diagonal_neck_is_connected_instead_of_falsely_split():
    water = np.eye(20, dtype=np.uint8)
    anchor = np.zeros_like(water)
    anchor[19, 19] = 1
    result = classify_water_topology(water, upstream_anchor_mask=anchor, visibility="visible")
    assert len(result["components"]) == 1
    assert result["components"][0]["kind"] == "unbroken_filament"


@pytest.mark.parametrize("mask", [np.full((5, 5), np.nan), np.full((5, 5), 2), np.zeros((5, 5, 3))])
def test_invalid_masks_are_rejected(mask):
    with pytest.raises(ValueError):
        classify_water_topology(mask)


def test_anchor_requires_same_geometry():
    with pytest.raises(ValueError):
        classify_water_topology(np.zeros((20, 100)), upstream_anchor_mask=np.zeros((20, 99)))


def test_missing_known_upstream_water_prevents_claiming_a_verified_detached_object():
    water = np.zeros((20, 100), np.uint8)
    water[5:15, 20:40] = 1
    anchor = np.zeros_like(water)
    anchor[10, 95] = 1
    result = classify_water_topology(water, upstream_anchor_mask=anchor, visibility="visible",
                                    segmentation_verified=True, geometry_verified=True)
    assert result["status"] == "upstream_anchor_unresolved"
    assert not result["components"][0]["optical_endpoint_review_eligible"]
