"""Bounded, same-image parameter feedback from CNN and complete-extent DINO review."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import threading

import numpy as np

from .endpoint_review_policy import interval_review_status
from .reference_endpoints import phase_probability_intervals


class FeedbackParameterState:
    """Small optical parameter state owned by one geometry-bound observer."""

    def __init__(self, threshold: float, maximum_length: float) -> None:
        self._lock = threading.RLock()
        self._default_threshold = threshold
        self._default_length = maximum_length
        self.threshold = threshold
        self.maximum_length = maximum_length
        self.generation = 0
        self.sequence = 0
        self.committed_sequence = 0

    def snapshot(self) -> dict:
        with self._lock:
            self.sequence += 1
            return dict(
                generation=self.generation,
                sequence=self.sequence,
                cnn_threshold=self.threshold,
                maximum_length_channels=self.maximum_length,
            )

    def reset(self, *, keep_parameters: bool) -> None:
        with self._lock:
            self.generation += 1
            self.sequence = self.committed_sequence = 0
            if not keep_parameters:
                self.threshold = self._default_threshold
                self.maximum_length = self._default_length

    def is_current(self, snapshot: dict) -> bool:
        with self._lock:
            return snapshot.get("generation") == self.generation

    def commit(self, snapshot: dict, result: dict, span: int, maximum_length: float) -> dict:
        with self._lock:
            if not self.is_current(snapshot) or snapshot["sequence"] <= self.committed_sequence:
                return dict(committed=False, reason="superseded_context_or_frame")
            self.committed_sequence = snapshot["sequence"]
            trusted = [
                r
                for r in result["candidate_reviews"]
                if r["status"] == "accepted_optical_candidate"
                and r["dino_score"] >= 0.8
                and r["dino_extent_score"] >= 0.8
                and r["cnn_endpoints_supported"]
            ]
            if not trusted:
                return dict(committed=False, reason="insufficient_consistent_reviews")
            before = dict(cnn_threshold=self.threshold, maximum_length_channels=self.maximum_length)
            corrected = [r["cnn_threshold"] for r in trusted if r["source"] == "cnn_feedback"]
            if corrected:
                self.threshold = 0.75 * self.threshold + 0.25 * float(np.median(corrected))
            longest = max((r["interval"][1] - r["interval"][0]) / span for r in trusted)
            self.maximum_length = min(maximum_length, max(self.maximum_length, 1.1 * longest))
            after = dict(cnn_threshold=self.threshold, maximum_length_channels=self.maximum_length)
            return dict(
                committed=True, changed=before != after, trusted_candidates=len(trusted), before=before, after=after
            )


@dataclass(frozen=True)
class RecognitionFeedbackPolicy:
    cnn_thresholds: tuple[float, ...] = (0.4, 0.7)
    minimum_phase_score: float = 0.5
    minimum_extent_score: float = 0.5
    maximum_candidates: int = 32
    maximum_length_channels: float = 32.0
    weak_extent_recovery: bool = True
    endpoint_search_fraction: float = 0.0
    minimum_endpoint_score: float = 0.0
    strong_extent_score: float = 1.0
    endpoint_search_mode: str = 'symmetric'
    early_stop_extent_score: float = .5
    early_stop_overlap: float = .8
    local_endpoint_consistency_weight: float = 0.

    def __post_init__(self) -> None:
        if (isinstance(self.local_endpoint_consistency_weight, bool)
                or not math.isfinite(self.local_endpoint_consistency_weight)
                or not 0 <= self.local_endpoint_consistency_weight <= 1):
            raise ValueError('Bounded local endpoint consistency weight required')
        if (
            not 1 <= len(self.cnn_thresholds) <= 3
            or any(isinstance(v, bool) or not math.isfinite(v) or not 0 < v < 1 for v in self.cnn_thresholds)
            or isinstance(self.minimum_phase_score, bool)
            or not math.isfinite(self.minimum_phase_score)
            or not 0 < self.minimum_phase_score < 1
            or isinstance(self.minimum_extent_score, bool)
            or not math.isfinite(self.minimum_extent_score)
            or not 0 < self.minimum_extent_score < 1
            or type(self.maximum_candidates) is not int
            or not 1 <= self.maximum_candidates <= 64
            or isinstance(self.maximum_length_channels, bool)
            or not math.isfinite(self.maximum_length_channels)
            or not 0.75 < self.maximum_length_channels <= 32
            or type(self.weak_extent_recovery) is not bool
            or isinstance(self.endpoint_search_fraction, bool)
            or not math.isfinite(self.endpoint_search_fraction)
            or not 0 <= self.endpoint_search_fraction <= .15
            or isinstance(self.minimum_endpoint_score, bool)
            or not math.isfinite(self.minimum_endpoint_score)
            or not 0 <= self.minimum_endpoint_score < 1
            or isinstance(self.strong_extent_score, bool)
            or not math.isfinite(self.strong_extent_score)
            or not self.minimum_extent_score <= self.strong_extent_score <= 1
            or self.endpoint_search_mode not in ('symmetric', 'both_ends')
            or any(isinstance(v, bool) or not math.isfinite(v) or not 0 < v <= 1
                   for v in (self.early_stop_extent_score, self.early_stop_overlap))
        ):
            raise ValueError("Bounded finite recognition feedback parameters required")


def _overlap(first, second) -> float:
    a, b = first
    c, d = second
    return max(0.0, min(b, d) - max(a, c)) / (max(b, d) - min(a, c))


def _select(reviews: list[dict]) -> list[dict]:
    accepted = []
    for row in sorted(reviews, key=lambda r: r["selection_score"], reverse=True):
        if row["status"] != "accepted_optical_candidate":
            continue
        if any(min(row["interval"][1], p["interval"][1]) > max(row["interval"][0], p["interval"][0]) for p in accepted):
            continue
        accepted.append(row)
    return sorted(accepted, key=lambda r: r["interval"][0])


def review_with_feedback(gray: np.ndarray, prepared: dict, classifier, policy: RecognitionFeedbackPolicy) -> dict:
    """Re-decode this CNN map and re-evaluate actual image crops at each step.

    The call has no shared mutable parameters. Concurrent observers, changed
    geometry and discarded epochs cannot learn from another frame's result.
    """
    if (
        prepared.get("frame_sha256") != hashlib.sha256(gray.tobytes()).hexdigest()
        or tuple(prepared.get("frame_shape", ())) != gray.shape
    ):
        raise ValueError("Recognition feedback must use its exact prepared image")
    probability = np.asarray(prepared["cnn_probability"], dtype=float)
    if probability.shape != (gray.shape[1],) or not np.isfinite(probability).all():
        raise ValueError("One finite same-frame CNN probability per axial column required")
    endpoint_probability = prepared.get('endpoint_probability')
    local_shifts = prepared.get('local_endpoint_shifts')
    if policy.local_endpoint_consistency_weight:
        local_shifts = np.asarray(local_shifts, dtype=float)
        if (local_shifts.shape != (gray.shape[1], 2) or not np.isfinite(local_shifts).all()
                or np.any(abs(local_shifts) > .8+1e-7)):
            raise ValueError('Same-frame bounded trained endpoint residuals required')
    if policy.minimum_endpoint_score:
        endpoint_probability = np.asarray(endpoint_probability, dtype=float)
        if (endpoint_probability.shape != (gray.shape[1], 2) or not np.isfinite(endpoint_probability).all()
                or np.any(endpoint_probability < 0) or np.any(endpoint_probability > 1)):
            raise ValueError('Same-frame left and right endpoint probability maps required')
    ignored = prepared["ignored_ranges"]
    visible = np.ones(len(probability), dtype=bool)
    for left, right in ignored:
        visible[max(0, math.floor(left)) : min(len(visible), math.ceil(right) + 1)] = False
    reviews = []
    trace = []
    score_cache = {}
    feature_cache = {}
    cropped = 0
    encoded_crops = 0
    truncated = False
    current_cnn = prepared["cnn_proposals"]
    thresholds = [prepared["cnn_threshold"], *policy.cnn_thresholds]
    maximum_length = prepared.get("cnn_maximum_length_channels", 6.0)
    exploratory_length = max(maximum_length, policy.maximum_length_channels)
    selected = []
    for iteration, threshold in enumerate(thresholds):
        changes = np.diff(np.r_[False, probability >= threshold, False].astype(np.int8))
        edge_positions = [np.flatnonzero(changes == 1) - 0.5, np.flatnonzero(changes == -1) - 0.5]
        edge_positions = [values[(values > 0) & (values < gray.shape[1] - 1)] for values in edge_positions]
        if iteration:
            current_cnn = phase_probability_intervals(probability, gray.shape[0], threshold, exploratory_length)
            # Preserve independent CNN endpoints. Refining them through the
            # failed initial forest would erase the corrective observation.
            proposals = [dict(interval=p, source="cnn_feedback", cnn_agreement=True) for p in current_cnn]
            if iteration == 1:
                proposals += [
                    dict(interval=p, source="cnn_feedback", cnn_agreement=True) for p in prepared["cnn_proposals"]
                ]
            proposals += [
                dict(interval=[first[0], second[1]], source="cnn_feedback", cnn_agreement=True,
                     merged_cnn_intervals=[list(first), list(second)])
                for first, second in zip(current_cnn, current_cnn[1:])
                if second[0] - first[1] <= 0.5 * (gray.shape[0] - 1)
                # Close droplets can have gaps narrower than the channel.
                # A split CNN body needs an independent full-body proposal
                # before joining, even when DINO favors a larger crop.
                and any(candidate['source'] == 'endpoint_model'
                        and _overlap([first[0], second[1]], candidate['interval']) >= .8
                        for candidate in prepared['candidates'])
            ]
            # Review a local change to the actual proposed endpoints as well
            # as occupancy thresholds. Coarse object embeddings alone may
            # approve a consistently short box. Every changed crop is scored
            # again, and all variants share the existing finite budget.
            margin = policy.endpoint_search_fraction*(gray.shape[0]-1)
            if margin:
                adjustments = [(-1, 1), (1, -1)]
                if policy.endpoint_search_mode == 'both_ends':
                    adjustments += [(-1, 0), (0, 1), (1, 0), (0, -1), (-1, -1), (1, 1)]
                # Round-robin over bodies prevents the first object from
                # consuming all of a bounded endpoint search budget.
                for dl, dr in adjustments:
                    for previous in selected:
                        left, right = previous['interval']
                        a, b = left+dl*margin, right+dr*margin
                        if (0 < a < b < gray.shape[1]-1 and
                                .75*(gray.shape[0]-1) <= b-a <= exploratory_length*(gray.shape[0]-1)):
                            proposals.append(dict(interval=[a, b], source='endpoint_feedback',
                                                  cnn_agreement=False,
                                                  endpoint_adjustments_px=[dl*margin, dr*margin]))
        else:
            proposals = prepared["candidates"]
        candidates = []
        new_candidates = []
        round_keys = set()
        for row in proposals:
            key = tuple(round(float(v), 4) for v in row["interval"])
            if key in round_keys:
                continue
            round_keys.add(key)
            if key not in score_cache and len(score_cache) + len(new_candidates) >= policy.maximum_candidates:
                truncated = True
                continue
            candidates.append(row)
            if key not in score_cache:
                new_candidates.append(row)
        if callable(getattr(classifier, "review_candidates", None)):
            assessed = classifier.review_candidates(
                gray, [r["interval"] for r in new_candidates], feature_cache=feature_cache
            )
            scores = assessed["reviews"]
            encoded_crops += assessed["encoder_crops"]
        else:
            values = classifier.scores(gray, [r["interval"] for r in new_candidates]) if new_candidates else []
            scores = [dict(phase_score=v, extent_score=v) for v in values]
            encoded_crops += 2 * len(new_candidates)
        if len(scores) != len(new_candidates) or any(
            not math.isfinite(v) or not 0 <= v <= 1
            for score in scores
            for v in (score["phase_score"], score["extent_score"])
        ):
            raise ValueError("Every feedback candidate requires an actual finite DINO review")
        for row, score in zip(new_candidates, scores):
            score_cache[tuple(round(float(v), 4) for v in row["interval"])] = score
        cropped += len(new_candidates)
        for row in candidates:
            scores = score_cache[tuple(round(float(v), 4) for v in row["interval"])]
            score = scores["phase_score"]
            extent_score = scores["extent_score"]
            interval = list(row["interval"])
            cnn_support = max((_overlap(interval, p) for p in current_cnn), default=0.0)
            left, right = int(math.ceil(interval[0])), int(math.floor(interval[1])) + 1
            inside = probability[left:right][visible[left:right]]
            margin = max(3, round(0.15 * (right - left)))
            outside_indices = np.r_[
                np.arange(max(0, left - margin), left), np.arange(right, min(len(probability), right + margin))
            ]
            outside = probability[outside_indices][visible[outside_indices]]
            if len(inside) and len(outside):
                # A narrow CNN notch can split a complete body into two
                # proposals. Retain its full occupancy and carrier evidence.
                cnn_support = max(cnn_support, float(np.mean(inside) - np.mean(outside)))
            endpoint_distance = [
                min((abs(edge - point) for point in edge_positions[side]), default=math.inf)
                for side, edge in enumerate(interval)
            ]
            endpoints_supported = bool(max(endpoint_distance) <= 0.25 * (gray.shape[0] - 1))
            status = interval_review_status(interval, gray.shape[1], ignored)
            body_occluded = status == "explicit_uncertain_or_occluded_region"
            endpoints_clear = not any(a - 3 <= edge <= b + 3 for edge in interval for a, b in ignored)
            if body_occluded and endpoints_clear:
                status = "reviewable_candidate"
            if status == "reviewable_candidate":
                cnn_supported = cnn_support >= 0.5 or row.get("cnn_agreement", False)
                extent_supported = (
                    extent_score >= policy.minimum_extent_score
                    or policy.weak_extent_recovery and extent_score >= 0.2
                    and score >= 0.8
                    and cnn_support >= 0.8
                    and endpoints_supported
                )
                complete_endpoints = endpoints_supported or extent_score >= policy.minimum_extent_score
                status = (
                    "accepted_optical_candidate"
                    if score >= policy.minimum_phase_score and cnn_supported and extent_supported and complete_endpoints
                    else "extent_or_cnn_disagreement"
                )
            endcap_scores = None
            residual_disagreement = 0.
            if policy.local_endpoint_consistency_weight:
                residual_disagreement = float(np.mean([abs(np.interp(edge, np.arange(gray.shape[1]),local_shifts[:,side]))
                                                       for side,edge in enumerate(interval)]))
            if policy.minimum_endpoint_score:
                endcap_scores = [float(endpoint_probability[
                    max(0, round(edge)-2):min(gray.shape[1], round(edge)+3), side].max())
                    for side, edge in enumerate(interval)]
                if (status == 'accepted_optical_candidate' and extent_score < policy.strong_extent_score
                        and min(endcap_scores) < policy.minimum_endpoint_score):
                    status = 'weak_endpoint_or_extent_support'
            if not prepared["raw_phase_evidence"]["sufficient"]:
                status = "insufficient_raw_phase_evidence"
            if any(min(interval[1], b) > max(interval[0], a) for a, b in prepared["unclosed_structure_ranges"]):
                status = "unclosed_axial_structure"
            reviews.append(
                dict(
                    row,
                    interval=interval,
                    dino_score=float(score),
                    dino_extent_score=float(extent_score),
                    dino_review_task=getattr(classifier, "review_task", "complete_extent"),
                    cnn_overlap=float(cnn_support),
                    cnn_threshold=float(threshold),
                    feedback_iteration=iteration,
                    body_occluded=body_occluded,
                    endpoints_clear=endpoints_clear,
                    cnn_endpoints_supported=endpoints_supported,
                    endpoint_scores=endcap_scores,
                    local_endpoint_residual_disagreement=residual_disagreement,
                    outside_training_length=(interval[1] - interval[0]) > maximum_length * (gray.shape[0] - 1),
                    maximum_length_channels=exploratory_length if iteration else maximum_length,
                    selection_score=float(0.5 * score + 0.5 * extent_score + 0.1 * cnn_support
                                          - policy.local_endpoint_consistency_weight * residual_disagreement),
                    status=status,
                    votes=dict(
                        endpoint=row["source"] == "endpoint_model",
                        cnn=cnn_support >= 0.5,
                        dino=score >= policy.minimum_phase_score,
                    ),
                )
            )
        selected = _select(reviews)
        trace.append(
            dict(
                iteration=iteration,
                cnn_threshold=float(threshold),
                evaluated_candidates=len(candidates),
                selected_intervals=[r["interval"] for r in selected],
            )
        )
        low_threshold_proposals = phase_probability_intervals(
            probability, gray.shape[0], min(thresholds), exploratory_length
        )
        if (
            selected
            and (not policy.endpoint_search_fraction or iteration == len(thresholds)-1)
            and all(r["dino_extent_score"] >= policy.early_stop_extent_score for r in selected)
            and low_threshold_proposals
            and all(any(_overlap(pair, r["interval"]) >= policy.early_stop_overlap for r in selected)
                    for pair in low_threshold_proposals)
        ):
            break
    selected = _select(reviews)
    selected_ids = {id(r) for r in selected}
    for row in reviews:
        if row["status"] == "accepted_optical_candidate" and id(row) not in selected_ids:
            row["status"] = "superseded_by_higher_extent_support"
    intervals = [r["interval"] for r in selected]
    initial = trace[0]["selected_intervals"]
    return dict(
        intervals=intervals,
        candidate_reviews=reviews,
        excluded=prepared["excluded"],
        cnn_proposals=prepared["cnn_proposals"],
        cnn_refined=prepared["cnn_refined"],
        feedback_trace=trace,
        feedback_changed=intervals != initial,
        feedback_budget_exhausted=truncated,
        selected_parameters=[
            dict(
                interval=r["interval"],
                cnn_threshold=r["cnn_threshold"],
                source=r["source"],
                maximum_length_channels=r["maximum_length_channels"],
            )
            for r in selected
        ],
        models_executed=["endpoint_model", "adapted_sam_weak_cnn"] + (["dinov2_review_head"] if cropped else []),
        model_calls=dict(endpoint=1, cnn=1, dino_crops=cropped, dino_encoder_crops=encoded_crops),
        decision_policy="cnn_and_complete_extent_dino_bounded_feedback",
        local_endpoint_fusion=dict(enabled=bool(policy.minimum_endpoint_score),
                                   minimum_endpoint_score=policy.minimum_endpoint_score,
                                   strong_extent_score=policy.strong_extent_score),
        raw_phase_evidence=prepared["raw_phase_evidence"],
        unclosed_structure_ranges=prepared["unclosed_structure_ranges"],
        frame_status="reviewed_optical_candidates" if intervals else "model_review_unresolved",
        physical_measurement_accepted=False,
        control_authorized=False,
    )
