"""Task-trained DINOv2 heads for the revisable part of Route 1."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


NECK_TASK = "connected"
BODY_TASK = "roi_truncated"
SCHEMA = "route1-dino-gray-head-v1"
EDGE_REVIEW_CHANNEL_WIDTHS = 0.5


def truncation_features(body, image_shape, intervals):
    """Combine DINO body embeddings and position relative to the measurement view."""
    height, width = image_shape
    pairs = np.asarray(intervals, dtype=float).reshape(-1, 2)
    edge = np.sort(np.column_stack((pairs[:, 0], width - 1 - pairs[:, 1])), axis=1)
    return np.column_stack((body, np.clip(edge / (height - 1), 0, 2)))


class DinoGrayReviewer:
    """Score learned connection and truncation while retaining local neck evidence."""

    def __init__(
        self, path: Path, *, backbone_sha256: str, image_size: int, corroborate=False,
        oil_gap_evidence: str = "single_column", guard_weak_body: bool = False,
    ):
        with np.load(path, allow_pickle=False) as bundle:
            self.metadata = json.loads(str(bundle["metadata"].item()))
            self.neck_coef = np.asarray(bundle["neck_coef"], dtype=float)
            self.body_coef = np.asarray(bundle["body_coef"], dtype=float)
            self.intercepts = np.asarray(bundle["intercepts"], dtype=float)
        if (self.metadata["schema"] != SCHEMA or self.metadata["backbone_sha256"] != backbone_sha256
                or self.metadata["encoder_image_size"] != image_size
                or self.metadata["production_authorized"] is not False
                or self.neck_coef.ndim != 1 or self.body_coef.shape != (len(self.neck_coef) + 2,)
                or self.intercepts.shape != (2,)
                or not all(np.isfinite(v).all() for v in (self.neck_coef, self.body_coef, self.intercepts))):
            raise ValueError("Invalid Route 1 DINO head bundle")
        self.thresholds = self.metadata["thresholds"]
        self.corroborate = corroborate
        if oil_gap_evidence not in {"single_column", "corroborated", "dual_endcaps", "disabled"}:
            raise ValueError("Unsupported oil-gap evidence policy")
        self.oil_gap_evidence = oil_gap_evidence
        self.guard_weak_body = guard_weak_body
        if any(not 0 < self.thresholds[k] < 1 for k in (NECK_TASK, BODY_TASK)):
            raise ValueError("Finite probability thresholds required")

    def predict(self, body, neck, image_shape, intervals):
        logits = np.column_stack((
            neck @ self.neck_coef,
            truncation_features(body, image_shape, intervals) @ self.body_coef,
        )) + self.intercepts
        score = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
        return [dict(connected=float(p), roi_truncated=float(q)) for p, q in score]

    def needs_edge_review(self, decision, image_shape):
        if not self.corroborate or decision["category"] != "clean_intact_droplet":
            return False
        height, width = image_shape
        left, right = decision["interval"]
        return min(left, width - 1 - right) <= EDGE_REVIEW_CHANNEL_WIDTHS * (height - 1)

    def decide(self, local, learned, *, decision=None, edge_only=False):
        """Use trained phase and local evidence to adjudicate an optical candidate."""
        reasons = []
        oil_gap = self.corroborate and decision is not None and decision.get("clear_upstream_oil_gap", False)
        learned_connected = learned[NECK_TASK] >= self.thresholds[NECK_TASK]
        isolated_neck = oil_gap and decision.get("isolated_neck_disagreement", False) and not learned_connected
        if local.neck_anomalous and not edge_only and not isolated_neck:
            reasons.append("local_neck_anomaly")
        if (self.guard_weak_body and not edge_only and decision
                and decision.get("body_artifact_risk", decision.get("weak_or_supplemental_candidate")) and local.body_anomalous
                and (local.neck_anomalous or not decision.get("dual_endcaps_with_oil"))):
            reasons.append("local_body_anomaly")
        ribbon_conflict = decision is not None and decision.get("ribbon_conflict", False)
        if not edge_only and learned_connected and (not oil_gap or ribbon_conflict):
            reasons.append("learned_connected")
        if (edge_only and decision and decision.get("check_local_edge_anomaly")
                and local.body_anomalous and local.neck_anomalous):
            reasons.append("local_edge_body_and_neck_anomaly")
        if learned[BODY_TASK] >= self.thresholds[BODY_TASK]:
            reasons.append("learned_roi_truncated")
        return reasons
