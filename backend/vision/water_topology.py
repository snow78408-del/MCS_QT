"""Offline water-mask topology hypotheses; no device or controller interface.

The mask must describe the whole visible water phase, including thin necks.
An upstream anchor is supplied from reviewed scene geometry, never inferred
from a proposed droplet box. Model masks remain unverified by default.
"""
from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

Visibility = Literal["visible", "occluded", "unresolved"]


def classify_water_topology(
    water_mask: np.ndarray,
    *,
    upstream_anchor_mask: np.ndarray | None = None,
    visibility: Visibility = "unresolved",
    segmentation_verified: bool = False,
    geometry_verified: bool = False,
) -> dict:
    """Separate attached water, detached components and axially cropped objects.

    Transverse image edges are channel walls and do not imply a half droplet.
    Empty segmentation is not evidence of occlusion or stable no-droplet flow.
    Eligibility is only for an optical endpoint review, not automatic feedback.
    """
    mask = np.asarray(water_mask)
    if (mask.ndim != 2 or min(mask.shape) < 2 or mask.dtype.kind not in "buif"
            or not np.isfinite(mask).all() or not np.isin(mask, [0, 1, 255]).all()):
        raise ValueError("finite two-dimensional binary water mask required")
    if visibility not in ("visible", "occluded", "unresolved"):
        raise ValueError("explicit supported visibility state required")
    if type(segmentation_verified) is not bool or type(geometry_verified) is not bool:
        raise ValueError("explicit boolean verification states required")
    binary = (mask > 0).astype(np.uint8)
    anchor = np.zeros_like(binary, dtype=bool)
    if upstream_anchor_mask is not None:
        supplied = np.asarray(upstream_anchor_mask)
        if (supplied.shape != binary.shape or supplied.dtype.kind not in "buif"
                or not np.isfinite(supplied).all()
                or not np.isin(supplied, [0, 1, 255]).all()):
            raise ValueError("binary upstream anchor in the same source coordinates required")
        anchor = supplied > 0
    anchor_expected = bool(anchor.any())
    anchor_observed = bool(np.any(anchor & (binary > 0)))
    anchor_resolved = not anchor_expected or anchor_observed
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    components = []
    for component_id in range(1, count):
        x, y, width, height, area = map(int, stats[component_id])
        connected = bool(np.any(anchor & (labels == component_id)))
        touches_axial_edge = x == 0 or x + width == binary.shape[1]
        kind = ("unbroken_filament" if connected else
                "partial_droplet" if touches_axial_edge else "complete_droplet")
        components.append(dict(
            component_id=component_id, kind=kind, bbox_xywh=[x, y, width, height],
            area_px=area, connected_to_upstream=connected,
            touches_axial_edge=touches_axial_edge,
            optical_endpoint_review_eligible=bool(
                kind == "complete_droplet" and area >= 3 and visibility == "visible"
                and segmentation_verified and geometry_verified and anchor_resolved),
            feedback_eligible=False,
        ))
    status = ("occluded" if visibility == "occluded" else
              "visibility_unresolved" if visibility == "unresolved" else
              "upstream_anchor_unresolved" if not anchor_resolved else
              "water_components" if components else "empty_segmentation_unresolved")
    return dict(status=status, visibility=visibility, components=components,
                segmentation_verified=segmentation_verified,
                geometry_verified=geometry_verified,
                upstream_anchor_expected=anchor_expected,
                upstream_anchor_observed=anchor_observed,
                classification_scope="topology_hypotheses_from_supplied_water_mask",
                physical_size_validated=False, control_authorized=False)
