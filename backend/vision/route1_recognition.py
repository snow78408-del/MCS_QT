"""Explicit Route 1 optical session for the existing reviewed-recognition interface."""
from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .kymograph_guard import KymographGuardConfig, KymographTemporalGuard
from .per_chip_anomaly_dino import (
    PerChipAnomalyDinoBank, TemporalBackgroundEstimator, expected_span_px_range_for_geometry, route1_review_frame,
    select_route1_candidates,
)
from .endpoint_review_policy import interval_review_status
from .route1_endpoint_model import MAX_SHIFT_FRACTION
from .special_case_gate import SpecialCaseGateConfig
from .yolo_recognition import bound_endpoint_proposals, overlap


@dataclass(frozen=True)
class Route1Optics:
    """Stages of the same measurement path, independently switchable for replay."""

    yolo: bool = True
    cnn: bool = True
    cnn_supplements: bool = True
    refine_endpoints: bool = True
    dino: bool = True
    temporal_background: bool = True
    cnn_endcap_guard: bool = False
    adaptive_endcap_evidence: bool = False
    isolated_neck_override: bool = False
    cnn_gate_evidence: bool = True

    def __post_init__(self):
        if not (self.yolo or (self.cnn and self.cnn_supplements)):
            raise ValueError("Route 1 requires at least one proposal source")
        if self.adaptive_endcap_evidence and not self.cnn_endcap_guard:
            raise ValueError("Adaptive endcap evidence requires the CNN endcap review stage")


class Route1RecognitionSession:
    """Binds a reviewed chip bank to the existing prepare/review measurement path."""

    measurement_coordinates = "source_channel_metric"

    def __init__(self, detector, bank, reviewer, *, native_shape=None, candidate_confidence=0.1,
                 optics: Route1Optics | None = Route1Optics(), endpoint_refiner=None):
        flow = detector.metadata["flow_direction"]
        if bank.flow_direction != flow or not bank.is_ready or bank.bank_size < 5:
            raise ValueError("Route 1 requires a verified startup bank for the declared flow direction")
        if not 0.1 <= candidate_confidence <= detector.parameters["confidence"]:
            raise ValueError("Route 1 candidate confidence must preserve the primary threshold")
        self.detector = detector
        self.bank = bank
        self.reviewer = reviewer
        self.native_shape = tuple(native_shape) if native_shape is not None else None
        self.candidate_confidence = candidate_confidence
        self.optics = optics
        self.endpoint_refiner = endpoint_refiner
        self.metadata = dict(detector.metadata, optical_model="route1_chip_local_dino", chip_id=bank.chip_id)
        self.metadata.pop("optical_error_model", None)
        self._gate = SpecialCaseGateConfig(flow_direction=flow,
                                           primary_yolo_confidence=detector.parameters["confidence"])
        self._span_range = expected_span_px_range_for_geometry(
            channel_width_um=detector.metadata.get("channel_width_um", 50.),
            um_per_px=detector.metadata.get("um_per_px"),
        )
        self._temporal = KymographTemporalGuard(KymographGuardConfig(flow_direction=flow))
        self._background = TemporalBackgroundEstimator() if optics and optics.temporal_background else None
        self._sequence = None
        self._bank_valid = True
        self._lock = threading.RLock()

    def new_session(self):
        with self._lock:
            session = Route1RecognitionSession(
                self.detector.new_session(), self.bank, self.reviewer,
                native_shape=self.native_shape, candidate_confidence=self.candidate_confidence,
                optics=self.optics,
                endpoint_refiner=self.endpoint_refiner,
            )
            session._bank_valid = self._bank_valid
        return session

    @classmethod
    def from_verified_references(cls, detector, reviewer, *, chip_id, frames, optics=Route1Optics(),
                                 endpoint_refiner=None):
        """Initialize the same chip from separately reviewed channel strips and endcaps."""
        samples = []
        shapes = set()
        seen = set()
        for gray, intervals in frames:
            if gray.ndim != 2 or gray.dtype != np.uint8 or min(gray.shape) < 8:
                raise ValueError("Verified references must be native grayscale channel views")
            digest = hashlib.sha256(gray.tobytes()).hexdigest()
            if digest in seen or not len(intervals) or any(not 0 < a < b < gray.shape[1] - 1 for a, b in intervals):
                raise ValueError("Reference frames must be distinct and contain confirmed complete droplets")
            seen.add(digest)
            shapes.add(gray.shape)
            samples.extend((gray, pair) for pair in intervals)
        if len(seen) < 2 or len(shapes) != 1 or not 5 <= len(samples) <= 10:
            raise ValueError("Provide 5 to 10 confirmed droplets from distinct frames in the same view")
        bank = PerChipAnomalyDinoBank(chip_id=chip_id, flow_direction=detector.metadata["flow_direction"])
        with detector._review_lock:
            bank.fit_from_clean_samples(detector.classifier.encoder, samples, source_label="verified_startup")
        return cls(detector, bank, reviewer, native_shape=shapes.pop(), optics=optics,
                   endpoint_refiner=endpoint_refiner)

    def reset_feedback(self, *, keep_parameters=False):
        with self._lock:
            self.detector.reset_feedback(keep_parameters=keep_parameters)
            if not keep_parameters:
                self._bank_valid = False
            self._temporal.reset()
            if self._background is not None:
                self._background.reset()
            self._sequence = None

    def feedback_context_current(self, prepared):
        return self.detector.feedback_context_current(prepared)

    def commit_feedback(self, prepared, result):
        return self.detector.commit_feedback(prepared, result)

    def prepare(self, gray, *, ignored_ranges=()):
        if self.native_shape is not None and gray.shape != self.native_shape:
            raise ValueError("Route 1 needs new verified references for this measurement view")
        return self.detector.prepare(gray, ignored_ranges=ignored_ranges)

    def predict(self, gray, *, ignored_ranges=()):
        return self.review(gray, self.prepare(gray, ignored_ranges=ignored_ranges))

    def review(self, gray, prepared):
        return self._review(gray, prepared, sequence=prepared.get("route1_sequence"))

    def prepare_ordered(self, gray, *, ignored_ranges=(), capture_id, frame_number):
        sequence = self._capture_sequence(capture_id, frame_number)
        return dict(self.prepare(gray, ignored_ranges=ignored_ranges), route1_sequence=sequence)

    def review_many(self, frames, prepared_frames, *, encoder_batch_size=16):
        if not 1 <= len(frames) == len(prepared_frames) <= 16 or not 1 <= encoder_batch_size <= 32:
            raise ValueError("Route 1 requires matching bounded review batches")
        return [self.review(gray, row) for gray, row in zip(frames, prepared_frames, strict=True)]

    def review_ordered(self, gray, prepared, *, capture_id, frame_number):
        """Enable the temporal guard for consecutive frames in one verified capture."""
        return self._review(gray, prepared, sequence=self._capture_sequence(capture_id, frame_number))

    @staticmethod
    def _capture_sequence(capture_id, frame_number):
        if not capture_id or type(frame_number) is not int or frame_number < 0:
            raise ValueError("Explicit capture identity and frame number required")
        return capture_id, frame_number

    def _review(self, gray, prepared, *, sequence=None):
        if self.native_shape is not None and gray.shape != self.native_shape:
            raise ValueError("Route 1 needs new verified references for this measurement view")
        with self._lock, self.detector._review_lock:
            self.detector._validate_prepared(gray, prepared)
            proposals = self.optics
            if self.endpoint_refiner is not None and proposals is not None and proposals.refine_endpoints:
                proposals = replace(proposals, refine_endpoints=False)
            candidates, native = route1_proposal_inputs(
                prepared, self.detector.parameters["variant"], self.candidate_confidence, optics=proposals, gray=gray,
            )
            temporal = None
            foreground_background = None
            if sequence is not None:
                capture, frame = sequence
                if self._sequence != (capture, frame - 1):
                    self._temporal.reset()
                if self._background is not None:
                    if self._sequence is None or self._sequence[0] != capture or frame <= self._sequence[1]:
                        self._background.reset()
                    foreground_background = self._background.background
                self._sequence = sequence
                temporal = self._temporal.update(gray, [p["interval"] for p in candidates], cnn_prob_native=native)
                static = {tuple(p) for p in temporal["rejected_stationary_intervals"]}
                candidates = [p for p in candidates if tuple(p["interval"]) not in static]
            elif self._sequence is not None:
                self._temporal.reset()
                if self._background is not None:
                    self._background.reset()
                self._sequence = None
            result = route1_review_frame(
                gray, candidates, cnn_prob_native=native, ignored_ranges=prepared["ignored_ranges"],
                cnn_gate_evidence=self.optics is None or self.optics.cnn_gate_evidence,
                gate_config=self._gate,
                dino_bank=self.bank if self._bank_valid and (self.optics is None or self.optics.dino) else None,
                dino_encoder=self.detector.classifier.encoder,
                dino_gray_reviewer=self.reviewer,
                resolve_conflicting_evidence=self.optics is not None,
                expected_span_px_range=self._span_range,
                isolated_neck_override=bool(self.optics and self.optics.isolated_neck_override),
                foreground_background_gray=foreground_background,
                verify_cnn_endcaps=self.optics is not None and self.optics.cnn_endcap_guard,
                adaptive_endcap_evidence=self.optics is not None and self.optics.adaptive_endcap_evidence,
            )
            if self.optics is not None:
                for candidate, decision in zip(candidates, result["records"], strict=True):
                    decision.update(
                        proposal_source=candidate["proposal_source"],
                        anchor_interval=candidate["anchor_interval"],
                    )
            endpoint_calls = 0
            if self.endpoint_refiner is not None and self._bank_valid:
                endpoint_calls = self._qualify_measurements(gray, native, prepared, candidates, result)
            self.detector._validate_prepared(gray, prepared)
            if self._background is not None and sequence is not None:
                self._background.update(gray)
            bank_valid = self._bank_valid
        if not bank_valid:
            result = dict(
                result, size_feedback_eligible_intervals=[],
                records=[dict(row, final_size_feedback_eligible=False, final_status="held_reference_invalidated")
                         for row in result["records"]],
            )
        intervals = result["size_feedback_eligible_intervals"]
        detected = result.get("detected_intervals", intervals)
        pending = result.get("size_pending_intervals", [])
        dino_calls = result["dino_wakeup_count"]
        return dict(
            intervals=intervals, detected_intervals=detected, size_pending_intervals=pending,
            candidate_reviews=result["records"],
            route1_trace=result, temporal_guard=temporal,
            model_calls=dict(prepared["model_calls"], dino_candidates=dino_calls, dino_encoder_crops=2 * dino_calls,
                             **({"joint_endpoint": endpoint_calls} if self.endpoint_refiner is not None else {})),
            models_executed=["yolo26n", "native_context_cnn"] + (["dinov2_chip_gray_review"] if dino_calls else [])
            + (["joint_endpoint"] if endpoint_calls else []),
            measurement_source="route1_chip_local_dino", optical_error_model=None,
            frame_status=("reviewed_optical_candidates" if intervals else "size_pending" if detected
                          else "model_review_unresolved") if bank_valid else "route1_reference_invalidated",
            raw_phase_evidence=result.get("frame_phase_evidence"),
            physical_measurement_accepted=False, control_authorized=False,
        )

    def _qualify_measurements(self, gray, native, prepared, candidates, result):
        """Keep phase decisions and measured endpoint positions independently traceable."""
        accepted = [
            (candidate, decision) for candidate, decision in zip(candidates, result["records"], strict=True)
            if decision["final_size_feedback_eligible"]
        ]
        if not accepted:
            return 0
        anchors = [c.get("anchor_interval", c["interval"]) for c, _ in accepted]
        priors = [
            _learned_anchor(c.get("anchor_interval", c["interval"]), c["yolo_confidence"], prepared["candidates"])
            if c.get("proposal_source") == "yolo" and not getattr(self.endpoint_refiner, "optical_quality", False)
            else anchors[i]
            for i, (c, _) in enumerate(accepted)
        ]
        predicted, risks = self.endpoint_refiner.predict(gray, native, anchors, priors)
        base = [list(anchor) for anchor in anchors]
        proposed = []
        for observed, pair in zip(base, predicted, strict=True):
            endpoints = tuple(map(float, pair))
            valid = np.isfinite(endpoints).all() and endpoints[0] < endpoints[1] and (
                interval_review_status(endpoints, gray.shape[1], prepared["ignored_ranges"]) == "reviewable_candidate"
            )
            proposed.append(endpoints if valid else observed)
        # Refine the confirmed set together. A pending object's original extent
        # continues to occupy the channel and may not be crossed by its neighbor.
        limit = self.endpoint_refiner.maximum_measurable_risk
        eligible = [native is not None and limit is not None and np.isfinite(risk) and risk <= limit
                    and np.array_equal(pair, candidate)
                    for risk, pair, candidate in zip(risks, proposed, predicted, strict=True)]
        constrained = bound_endpoint_proposals(
            base, [pair if eligible[i] else base[i] for i, pair in enumerate(proposed)],
            gray.shape[1], max_shift_px=MAX_SHIFT_FRACTION * (gray.shape[0] - 1),
        )
        measured, detected, pending = [], [], []
        for i, ((_, decision), pair, originally_seen) in enumerate(zip(accepted, constrained, base, strict=True)):
            valid = eligible[i] and np.allclose(pair, predicted[i], rtol=0, atol=1e-8)
            decision.update(
                detection_interval=list(originally_seen),
                proposed_measurement_interval=list(map(float, proposed[i])),
                measurement_risk=float(risks[i]) if np.isfinite(risks[i]) else None,
                measurement_interval=list(pair) if valid else None, final_size_feedback_eligible=bool(valid),
                measurement_status="qualified_optical_size" if valid else "size_pending",
            )
            if valid:
                measured.append(list(pair))
                detected.append(list(pair))
            else:
                pending.append(originally_seen)
                detected.append(originally_seen)
        result.update(size_feedback_eligible_intervals=measured, detected_intervals=detected, size_pending_intervals=pending)
        return 1


def route1_proposal_inputs(prepared, variant, confidence, *, optics: Route1Optics | None = None, gray=None):
    probability = prepared["normalized_cnn_probability"]
    scale = float(prepared["matrix"][0][0])
    native = np.interp(np.arange(prepared["native_shape"][1]) * scale, np.arange(len(probability)), probability)
    rows = prepared["candidates"]
    if optics is None:
        return select_route1_candidates(rows, variant, min_yolo_confidence=confidence), native

    yolo = select_route1_candidates(rows, "raw", min_yolo_confidence=confidence) if optics.yolo else []
    cnn = [r for r in rows if ["cnn", "raw"] in r["origins"]] if optics.cnn else []
    seeds = [dict(r, proposal_source="yolo") for r in yolo]
    span = prepared["native_shape"][0] - 1
    for row in sorted(cnn if optics.cnn_supplements else (), key=lambda r: -r["cnn_body_probability"]):
        pair = row["interval"]
        if 0.5 not in row["cnn_thresholds"] or not span <= pair[1] - pair[0] <= 4 * span:
            continue
        if len(_phase_endpoints(pair, cnn, span)) < 2:
            continue
        if any(min(pair[1], r["interval"][1]) >= max(pair[0], r["interval"][0]) for r in seeds):
            continue
        seeds.append(dict(row, proposal_source="cnn", yolo_confidence=None))

    seeds.sort(key=lambda r: r["interval"][0])
    anchors = [r["interval"] for r in seeds]
    if optics.refine_endpoints:
        # Search beyond the correction bound so an outlying cap on one side
        # does not discard usable observations on the opposite side.
        phases = [_phase_endpoints(anchor, cnn, span, search_radius=0.6) for anchor in anchors]
        corrected = [_refined_endpoints(r, rows, phase, span) for r, phase in zip(seeds, phases, strict=True)]
        if gray is not None and seeds:
            corrected = _verify_refined_endcaps(gray, anchors, corrected, phases)
        corrected = [
            anchor if any(min(pair[1], b) > max(pair[0], a) for a, b in prepared["ignored_ranges"]) else pair
            for anchor, pair in zip(anchors, corrected, strict=True)
        ]
        fitted = bound_endpoint_proposals(anchors, corrected, len(native), max_shift_px=0.3 * span)
    else:
        fitted = anchors
    selected = []
    for row, anchor, pair in zip(seeds, anchors, fitted, strict=True):
        candidate = dict(row, interval=list(pair), anchor_interval=list(anchor))
        if optics.cnn:
            inside = native[int(np.ceil(pair[0])):int(np.floor(pair[1])) + 1]
            candidate["cnn_body_probability"] = float(inside.mean()) if len(inside) else 0.0
            candidate["cnn_agreement"] = max((overlap(pair, p["interval"]) for p in cnn), default=0.0)
        else:
            candidate.pop("cnn_body_probability", None)
            candidate.pop("cnn_agreement", None)
        selected.append(candidate)
    return selected, native if optics.cnn else None


def _phase_endpoints(pair, cnn, span, *, search_radius=0.3):
    matches = {}
    for level in (0.3, 0.5, 0.7):
        best = max((r["interval"] for r in cnn if level in r["cnn_thresholds"]),
                   key=lambda p: overlap(pair, p), default=None)
        if (best is not None and overlap(pair, best) >= 0.5
                and max(abs(a - b) for a, b in zip(pair, best, strict=True)) <= search_radius * span):
            matches[level] = best
    return matches


def _learned_anchor(pair, score, rows):
    return max((r["interval"] for r in rows if ["yolo", "local_mlp"] in r["origins"]
                and r["yolo_confidence"] == score), key=lambda p: overlap(pair, p), default=pair)


def _refined_endpoints(row, rows, phase, span):
    pair = row["interval"]
    learned = pair
    if row["proposal_source"] == "yolo":
        learned = _learned_anchor(pair, row["yolo_confidence"], rows)
    learned_shift = np.subtract(learned, pair)
    samples = np.asarray(list(phase.values()))
    if len(samples) < 2 or np.any(np.ptp(samples, axis=0) > 0.2 * span):
        # An unsupported shift can improve registration without changing the
        # measured length. Require both cap estimates to alter the span.
        return (np.asarray(pair) + learned_shift.mean() / 2).tolist()
    phase_shift = np.clip(np.median(samples, axis=0) - pair, -0.3 * span, 0.3 * span)
    translation = (learned_shift.mean() + phase_shift.mean()) / 2
    learned_span_change = learned_shift[1] - learned_shift[0]
    phase_span_change = phase_shift[1] - phase_shift[0]
    span_change = 0.0
    if learned_span_change * phase_span_change > 0:
        span_change = np.copysign(min(abs(learned_span_change), abs(phase_span_change)), learned_span_change)
    return [pair[0] + translation - span_change / 2, pair[1] + translation + span_change / 2]


def _verify_refined_endcaps(gray, anchors, corrections, phases):
    """Limit span changes to those supported by the native axial edge signal."""
    span = gray.shape[0] - 1
    inset = span // 5
    interior = gray[inset:gray.shape[0] - inset].astype(np.float32)
    edge = np.median(abs(gaussian_filter1d(interior, 1.0, order=1, axis=1)), axis=0)
    radius = 0.3 * span
    verified = []
    for anchor, proposed, phase in zip(anchors, corrections, phases, strict=True):
        # Compact bodies need native evidence for length changes. Well
        # separated, sharp phase fronts can corroborate each other.
        if (anchor[1] - anchor[0] >= 2.5 * span and len(phase) == 3
                and np.all(np.ptp(list(phase.values()), axis=0) <= 0.1 * span)):
            verified.append(proposed)
            continue
        shift = np.subtract(proposed, anchor)
        change = shift[1] - shift[0]
        if np.isclose(change, 0):
            verified.append(proposed)
            continue
        peaks = []
        for source in anchor:
            neighborhood = np.arange(max(1, int(np.ceil(source - radius))),
                                     min(len(edge) - 1, int(np.floor(source + radius)) + 1))
            peak = neighborhood[np.argmax(edge[neighborhood] / (1 + ((neighborhood - source) / radius) ** 2))]
            peaks.append(peak)
        translation = shift.mean()
        native_change = (peaks[1] - peaks[0]) - (anchor[1] - anchor[0])
        if change * native_change <= 0:
            change = 0.0
        else:
            change = np.copysign(min(abs(change), abs(native_change)), change)
        verified.append([anchor[0] + translation - change / 2, anchor[1] + translation + change / 2])
    return verified
