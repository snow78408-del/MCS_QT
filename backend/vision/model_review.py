"""Explicit CNN and DINO review of private-chip endpoint candidates."""
from __future__ import annotations

import json
import hashlib
import math
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment

from .learned_phase import (build_network, normalized_strip, build_native_context_network,
                            native_context_strip, native_context_features)
from .reference_endpoints import ReferenceEndpointModel, phase_probability_intervals
from .unclosed_structure import unclosed_axial_ranges


class PhaseSource(Protocol):
    def propose(self, gray: np.ndarray) -> list[list[float]]: ...


class CandidateClassifier(Protocol):
    def scores(self, gray: np.ndarray, intervals) -> list[float]: ...


def axial_phase_evidence(gray: np.ndarray, ignored_ranges=()) -> dict:
    """Check raw axial phase modulation independently of normalized networks."""
    if gray.ndim != 2 or min(gray.shape) < 8 or not np.isfinite(gray).all():
        raise ValueError("Finite grayscale channel strip required")
    height, width = gray.shape
    upper = np.mean(gray[max(1, int(height * .08)):int(height * .25)], axis=0)
    lower = np.mean(gray[int(height * .76):int(height * .94)], axis=0)
    raw = (lower - upper).astype(np.float32)
    return _phase_trace_evidence(raw, ignored_ranges)


def _phase_trace_evidence(raw: np.ndarray, ignored_ranges) -> dict:
    width = len(raw)
    smooth = cv2.GaussianBlur(raw.reshape(1, -1), (13, 1), 2.).ravel()
    usable = np.ones(width, dtype=bool)
    for left, right in ignored_ranges:
        usable[max(0, math.floor(left) - 6):min(width, math.ceil(right) + 7)] = False
    if np.count_nonzero(usable) < 8:
        return dict(sufficient=False, reason="insufficient_unoccluded_phase_columns")
    differences = np.diff(raw)[usable[:-1] & usable[1:]]
    noise = float(np.median(np.abs(differences)) / (.67448975 * math.sqrt(2))) if len(differences) else 0.
    kernel = cv2.getGaussianKernel(13, 2.)
    smooth_noise = noise * float(np.linalg.norm(kernel))
    low, high = np.percentile(smooth[usable], [2, 98])
    span = float(high - low)
    required = max(1., 6 * smooth_noise)
    return dict(sufficient=span >= required, contrast_span=span, required_span=required,
                raw_signal_noise_std=noise, smoothed_noise_std=smooth_noise,
                signal_to_noise_ratio=span / max(.1, smooth_noise),
                excluded_columns=int(np.count_nonzero(~usable)), percentiles=[2, 98])


def multiband_phase_evidence(gray: np.ndarray, ignored_ranges=()) -> dict:
    """Retain center/shoulder evidence when upper and lower traces cancel."""
    axial = axial_phase_evidence(gray, ignored_ranges)
    height = gray.shape[0]
    upper = np.mean(gray[max(1,int(height*.08)):int(height*.25)],axis=0)
    lower = np.mean(gray[int(height*.76):int(height*.94)],axis=0)
    center = np.mean(gray[int(height*.35):int(height*.65)],axis=0)
    curvature = _phase_trace_evidence((center-(upper+lower)/2).astype(np.float32),ignored_ranges)
    evidence = max((axial,curvature),key=lambda r:r.get('contrast_span',0)/r.get('required_span',1))
    return dict(evidence,method='raw_axial_and_center_shoulder',band_evidence=[axial,curvature])


class CurrentChipCnn:
    def __init__(self, path: str | Path, *, device: str = 'cpu') -> None:
        import torch

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint.get("schema") != "rough-phase-cnn-v1"
                or checkpoint.get("production_authorized") is not False
                or checkpoint.get("training_method") not in (
                    "current_chip_review_adaptation", "multi_chip_review_training")):
            raise ValueError("Current-chip adapted CNN checkpoint required")
        if checkpoint['training_method'] == 'multi_chip_review_training':
            groups = checkpoint.get('training_chip_groups')
            if (not isinstance(groups, list) or len(groups) < 2
                    or any(not isinstance(g, str) or not g.strip() for g in groups)
                    or len(set(groups)) != len(groups)):
                raise ValueError('Multi-chip CNN requires distinct explicit training groups')
        self.gain = checkpoint.get("photometric_gain")
        if (isinstance(self.gain, bool) or not isinstance(self.gain, (int, float))
                or not math.isfinite(self.gain) or not 0 < self.gain <= 8):
            raise ValueError("Explicit finite CNN radiometric calibration required")
        if any(not torch.isfinite(value).all() for value in checkpoint["state_dict"].values()):
            raise ValueError("Finite CNN weights required")
        self.torch = torch
        self.training_image_sha256 = checkpoint.get('training_image_sha256',checkpoint.get('training_images'))
        self.input_preprocessing = checkpoint.get('input_preprocessing', {})
        self.device = torch.device(device)
        self.architecture = checkpoint.get('architecture','rough_phase_cnn_v1')
        if self.architecture not in ('rough_phase_cnn_v1','native_context_cnn_v1'):
            raise ValueError('Unsupported CNN architecture')
        self.network = build_native_context_network() if self.architecture == 'native_context_cnn_v1' else build_network()
        self.network.load_state_dict(checkpoint["state_dict"], strict=True)
        self.network.to(self.device).eval()
        self.threshold = float(checkpoint["threshold"])
        if not 0 < self.threshold < 1:
            raise ValueError("Finite CNN threshold required")
        self.maximum_length_channels = checkpoint.get("maximum_length_channels", 6.)
        if (isinstance(self.maximum_length_channels,bool) or not math.isfinite(self.maximum_length_channels)
                or not .75 < self.maximum_length_channels <= 32):
            raise ValueError("Finite supported CNN length range required")

    def propose(self, gray: np.ndarray) -> list[list[float]]:
        return phase_probability_intervals(self.probability(gray), gray.shape[0], self.threshold,
                                           self.maximum_length_channels)

    def probability(self, gray: np.ndarray) -> np.ndarray:
        """Expose the same-frame CNN map for bounded feedback re-decoding."""
        raw = gray.astype(np.float32) * self.gain
        image = native_context_strip(raw) if self.architecture == 'native_context_cnn_v1' else normalized_strip(raw)
        with self.torch.inference_mode():
            values = self.network(self.torch.from_numpy(image)[None].to(self.device)).sigmoid()[0, 0].cpu().numpy()
        if self.architecture == 'native_context_cnn_v1':
            return values
        return np.interp(np.arange(gray.shape[1]), np.linspace(0, gray.shape[1] - 1, 720), values)


ENDPOINT_CONTEXT_LAYOUT = 'candidate_context_with_endpoints_v1'
DINO_LAYOUTS = ('candidate', 'candidate_context_v1', 'candidate_context_v2', ENDPOINT_CONTEXT_LAYOUT)


def dino_candidate_crops(
    gray: np.ndarray, intervals, feature_layout: str, *, context_margin_scale: float = 1.0
) -> list[np.ndarray]:
    """Keep candidate and surrounding endcaps aligned between fitting and inference."""
    if feature_layout not in DINO_LAYOUTS:
        raise ValueError("Unsupported DINO candidate feature layout")
    if (isinstance(context_margin_scale, bool) or not isinstance(context_margin_scale, (int, float))
            or not math.isfinite(context_margin_scale) or not 1 <= context_margin_scale <= 4):
        raise ValueError("DINO context margin scale must be finite and between 1 and 4")
    if feature_layout == 'candidate' and context_margin_scale != 1:
        raise ValueError("Wider DINO context requires a context feature layout")
    crops = []
    for left, right in intervals:
        if not 0 <= left < right < gray.shape[1]:
            raise ValueError("Candidate lies outside the channel image")
        margins = [.2 * (gray.shape[0] - 1)]
        if feature_layout != "candidate":
            margins.append(context_margin_scale * max(gray.shape[0] - 1, .5 * (right - left)))
        reference_start = max(0, math.floor(left - margins[-1]))
        reference_stop = min(gray.shape[1], math.ceil(right + margins[-1]) + 1)
        low, high = np.percentile(gray[:, reference_start:reference_stop], [1, 99])
        for margin in margins:
            start = max(0, math.floor(left - margin))
            stop = min(gray.shape[1], math.ceil(right + margin) + 1)
            crop = gray[:, start:stop]
            if feature_layout in ("candidate_context_v2", ENDPOINT_CONTEXT_LAYOUT):
                # Both views use the same surrounding-image normalization.
                # The raw-image evidence gate retains the original SNR.
                crop = np.clip((crop.astype(np.float32) - low) * 255 / max(float(high - low), 2.), 0, 255).astype(np.uint8)
            crops.append(crop)
    return crops


def dino_candidate_features(features: np.ndarray, count: int, feature_layout: str, *,
                            gray: np.ndarray | None = None, intervals=None) -> np.ndarray:
    """Normalize each actual encoding before joining candidate/context views."""
    if feature_layout not in DINO_LAYOUTS:
        raise ValueError('Unsupported DINO candidate feature layout')
    views = 1 if feature_layout == "candidate" else 2
    features = np.asarray(features, dtype=float)
    if features.ndim != 2 or features.shape[0] != count * views or not np.isfinite(features).all():
        raise ValueError("Invalid actual DINO feature vectors")
    norms = np.linalg.norm(features, axis=1)
    if np.any(norms < 1e-12):
        raise ValueError("Invalid actual DINO feature vectors")
    result = (features / norms[:, None]).reshape(count, -1) / math.sqrt(views)
    if feature_layout == ENDPOINT_CONTEXT_LAYOUT:
        if gray is None or intervals is None or len(intervals) != count:
            raise ValueError('Same-image endpoints required for fine-resolution DINO review')
        pairs = np.asarray(intervals, dtype=float)
        if (pairs.shape != (count, 2) or not np.isfinite(pairs).all()
                or np.any(pairs[:, 0] < 0) or np.any(pairs[:, 1] >= gray.shape[1])
                or np.any(pairs[:, 0] >= pairs[:, 1])):
            raise ValueError('Ordered in-image endpoints required for fine-resolution review')
        # DINO patch encoding supplies object/context evidence. Unresized
        # sensor-column features retain the small endpoint shifts that a
        # resized crop can hide. Both observations use this exact image.
        maps = native_context_features(gray)
        left = np.floor(pairs).astype(int)
        right = np.minimum(left+1, len(maps)-1)
        fraction = pairs-left
        local = (maps[left]*(1-fraction[..., None])+maps[right]*fraction[..., None]).reshape(count, -1)
        local /= np.maximum(np.linalg.norm(local, axis=1, keepdims=True), 1e-12)
        result = np.concatenate([result, local], axis=1)/math.sqrt(2)
    return result


class DinoCandidateClassifier:
    def __init__(self, head_path: str | Path, encoder: Callable[[np.ndarray], np.ndarray], backbone_sha256: str) -> None:
        with np.load(head_path, allow_pickle=False) as archive:
            self.coef = np.asarray(archive["coef"], dtype=float)
            self.intercept = np.asarray(archive["intercept"], dtype=float)
            classes = archive["classes"]
            metadata = json.loads(str(archive["metadata"].item()))
            architecture = metadata.get('head_architecture', 'linear')
            hidden = (np.asarray(archive['hidden_coef'], dtype=float),
                      np.asarray(archive['hidden_intercept'], dtype=float)) if (
                          architecture == 'context_mlp_v1' and
                          {'hidden_coef', 'hidden_intercept'}.issubset(archive.files)) else None
        expected_heads = {'phase_and_extent': 2, 'phase_object_and_extent': 3}.get(metadata.get('review_task'), 1)
        if (self.coef.ndim != 2 or self.coef.shape[0] != expected_heads or self.intercept.shape != (expected_heads,)
                or not np.isfinite(self.coef).all() or not np.isfinite(self.intercept).all()
                or list(classes) != [0, 1] or metadata.get("backbone_sha256") != backbone_sha256
                or metadata.get("production_authorized") is not False):
            raise ValueError("DINO candidate head and backbone binding differ")
        if architecture not in ('linear', 'context_mlp_v1'):
            raise ValueError('Unsupported DINO review head architecture')
        self.hidden = hidden
        if architecture == 'context_mlp_v1':
            if (hidden is None or hidden[0].ndim != 2 or not 1 <= hidden[0].shape[0] <= 256
                    or not 1 <= hidden[0].shape[1] <= 4096 or hidden[1].shape != (hidden[0].shape[0],)
                    or self.coef.shape[1] != hidden[0].shape[0]
                    or not all(np.isfinite(v).all() for v in hidden)):
                raise ValueError('Invalid bounded DINO context head weights')
        self.feature_count = hidden[0].shape[1] if hidden is not None else self.coef.shape[1]
        self.encoder = encoder
        self.metadata = metadata
        if (hasattr(encoder, 'image_size')
                and metadata.get('encoder_image_size', encoder.image_size) != encoder.image_size):
            raise ValueError('DINO head and encoder input resolution differ')
        self.feature_layout = metadata.get("feature_layout", "candidate")
        self.review_task = metadata.get("review_task", "phase")
        self.context_margin_scale = metadata.get('context_margin_scale', 1.0)
        # Validate the metadata using the same contract as real crop creation.
        dino_candidate_crops(np.zeros((8, 8), np.uint8), [], self.feature_layout,
                             context_margin_scale=self.context_margin_scale)
        if self.feature_layout not in DINO_LAYOUTS:
            raise ValueError("Unsupported DINO candidate feature layout")
        if self.review_task not in ("phase", "complete_extent", "phase_and_extent", "phase_object_and_extent"):
            raise ValueError("Unsupported DINO review task")
        if self.review_task != "phase" and self.feature_layout == "candidate":
            raise ValueError("Complete-extent review requires surrounding image context")

    def scores(self, gray: np.ndarray, intervals) -> list[float]:
        return [row['phase_score'] for row in self.review_candidates(gray, intervals)['reviews']]

    def review_candidates(self, gray: np.ndarray, intervals, *, feature_cache: dict | None = None) -> dict:
        """Keep phase identity and proposed-extent evidence as separate observations."""
        crops = dino_candidate_crops(gray, intervals, self.feature_layout,
                                     context_margin_scale=self.context_margin_scale)
        if not crops:
            return dict(reviews=[], encoder_crops=0)
        keys = [(crop.shape, crop.dtype.str, hashlib.sha256(crop.tobytes()).digest()) for crop in crops]
        cache = {} if feature_cache is None else feature_cache
        # Reuse only byte-identical views. Candidate endpoint features and
        # opinions remain independent even when integer crop bounds coincide.
        pending = list(dict.fromkeys(keys))
        pending = [key for key in pending if key not in cache]
        by_key = dict(zip(keys, crops))
        pending_crops = [by_key[key] for key in pending]
        encode_many = getattr(self.encoder, "encode_many", None)
        if pending_crops:
            encoded = np.asarray(encode_many(pending_crops) if callable(encode_many)
                                 else [np.asarray(self.encoder(crop)).ravel() for crop in pending_crops], dtype=float)
            if encoded.ndim != 2 or len(encoded) != len(pending_crops) or not np.isfinite(encoded).all():
                raise ValueError("Invalid actual DINO feature vectors")
            cache.update(zip(pending, encoded))
        features = np.stack([cache[key] for key in keys])
        return self._review_encoded(gray, intervals, features, len(pending_crops))

    def review_frames(self, frames, *, encoder_batch_size: int = 16) -> list[dict]:
        """Encode crops together and preserve each frame's candidate ordering."""
        if not 1 <= len(frames) <= 16:
            raise ValueError('A review batch requires between 1 and 16 source frames')
        if type(encoder_batch_size) is not int or not 1 <= encoder_batch_size <= 32:
            raise ValueError('DINO crop batch size must be an integer between 1 and 32')
        crops = []
        counts = []
        inverse_indices = []
        requested_crops = 0
        for gray, intervals in frames:
            frame_crops = dino_candidate_crops(gray, intervals, self.feature_layout,
                                               context_margin_scale=self.context_margin_scale)
            requested_crops += len(frame_crops)
            if requested_crops > 8192:
                raise ValueError('Review batch exceeds the bounded crop budget')
            # A cache never crosses source frames or review calls.
            unique = {}
            inverse = []
            for crop in frame_crops:
                key = (crop.shape, crop.dtype.str, hashlib.sha256(crop.tobytes()).digest())
                if key not in unique:
                    unique[key] = len(crops)
                    crops.append(crop)
                inverse.append(unique[key])
            counts.append(len(unique))
            inverse_indices.append(inverse)
        if not crops:
            return [dict(reviews=[], encoder_crops=0) for _ in frames]
        encode_many = getattr(self.encoder, 'encode_many', None)
        encoded = np.asarray(
            encode_many(crops, batch_size=encoder_batch_size) if callable(encode_many)
            else [np.asarray(self.encoder(crop)).ravel() for crop in crops], dtype=float)
        if encoded.ndim != 2 or len(encoded) != len(crops) or not np.isfinite(encoded).all():
            raise ValueError('Invalid actual DINO feature vectors')
        results = []
        for (gray, intervals), count, inverse in zip(frames, counts, inverse_indices):
            result = self._review_encoded(gray, intervals, encoded[inverse], count) if count else dict(reviews=[], encoder_crops=0)
            results.append(result)
        return results

    def _review_encoded(self, gray, intervals, features, encoded_crops: int) -> dict:
        features = dino_candidate_features(features, len(intervals), self.feature_layout,
                                           gray=gray, intervals=intervals)
        if features.shape != (len(intervals), self.feature_count):
            raise ValueError("Invalid actual DINO feature vectors")
        if self.hidden is not None:
            features = np.tanh(features @ self.hidden[0].T + self.hidden[1])
        logits = features @ self.coef.T + self.intercept
        probabilities = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
        extent_column = {'phase_and_extent': 1, 'phase_object_and_extent': 2}.get(self.review_task, 0)
        reviews = [dict(phase_score=float(row[0]),
                        extent_score=float(row[extent_column]) if self.review_task != 'phase' else None)
                   for row in probabilities]
        if self.review_task == 'phase_object_and_extent':
            for opinion, row in zip(reviews, probabilities):
                opinion['object_score'] = float(row[1])
        return dict(reviews=reviews, encoder_crops=encoded_crops)


def _iou(first, second) -> np.ndarray:
    result = np.zeros((len(first), len(second)))
    for i, (a, b) in enumerate(first):
        for j, (c, d) in enumerate(second):
            result[i, j] = max(0., min(b, d) - max(a, c)) / (max(b, d) - min(a, c))
    return result


class ReviewedEndpointModel:
    def __init__(self, endpoint_model: ReferenceEndpointModel, cnn: PhaseSource, classifier: CandidateClassifier,
                 *, feedback: dict | None = None) -> None:
        if getattr(classifier, 'review_task', None) == 'phase_object_and_extent':
            raise ValueError('Three-head review requires the explicit YOLO object/size policy')
        self.endpoint_model = endpoint_model
        self.metadata = endpoint_model.metadata
        self.cnn = cnn
        self.classifier = classifier
        self.feedback = None
        self._feedback_state = None
        self.measurement_coordinates = 'rectified_index'
        if feedback is not None:
            from .recognition_feedback import RecognitionFeedbackPolicy

            settings = dict(feedback)
            self.feedback = RecognitionFeedbackPolicy(**settings)
            if (getattr(classifier, "review_task", None) not in ("complete_extent", "phase_and_extent")
                    or not callable(getattr(cnn, "probability", None))):
                raise ValueError("Recognition feedback requires actual CNN maps and a complete-extent DINO head")

    def predict(self, gray: np.ndarray, *, ignored_ranges=()) -> dict:
        prepared = self.prepare(gray, ignored_ranges=ignored_ranges)
        result = self.review(gray, prepared)
        result['feedback_parameter_update'] = self.commit_feedback(prepared,result)
        return result

    def new_session(self):
        """Share immutable weights while isolating optical adaptation by view."""
        if self.feedback is None:
            return self
        from .recognition_feedback import FeedbackParameterState

        model = ReviewedEndpointModel(self.endpoint_model,self.cnn,self.classifier,feedback=asdict(self.feedback))
        model._feedback_state = FeedbackParameterState(self.cnn.threshold,self.cnn.maximum_length_channels)
        model.measurement_coordinates = self.measurement_coordinates
        return model

    def reset_feedback(self, *, keep_parameters: bool = False) -> None:
        if self._feedback_state is not None:
            self._feedback_state.reset(keep_parameters=keep_parameters)

    def feedback_context_current(self, prepared: dict | None) -> bool:
        return (self._feedback_state is None or prepared is not None
                and self._feedback_state.is_current(prepared.get('feedback_parameters',{})))

    def commit_feedback(self, prepared: dict, result: dict) -> dict:
        if self._feedback_state is None:
            return dict(committed=False,reason='same_frame_feedback_only')
        return self._feedback_state.commit(prepared['feedback_parameters'],result,prepared['frame_shape'][0]-1,
                                           self.feedback.maximum_length_channels)

    def prepare(self, gray: np.ndarray, *, ignored_ranges=()) -> dict:
        """Run the phase models before asynchronous candidate classification."""
        parameters = self._feedback_state.snapshot() if self._feedback_state is not None else {}
        threshold = parameters.get('cnn_threshold',getattr(self.cnn,'threshold',None))
        maximum_length = parameters.get('maximum_length_channels',getattr(self.cnn,'maximum_length_channels',6.))
        cnn_probability = self.cnn.probability(gray) if self.feedback is not None else None
        cnn_proposals = (phase_probability_intervals(cnn_probability, gray.shape[0], threshold,maximum_length)
                         if cnn_probability is not None else self.cnn.propose(gray))
        endpoint_maps = None
        if self.feedback is not None and self.feedback.minimum_endpoint_score:
            method = getattr(self.endpoint_model, 'predict_and_refine_with_maps', None)
            if not callable(method):
                raise ValueError('Local endpoint fusion requires actual same-frame endcap maps')
            original, cnn_result, endpoint_maps = method(gray, cnn_proposals, ignored_ranges=())
        else:
            original, cnn_result = self.endpoint_model.predict_and_refine(
                gray, cnn_proposals, ignored_ranges=() if self.feedback is not None else ignored_ranges)
        first, second = original["intervals"], cnn_result["intervals"]
        overlap = _iou(first, second)
        matched = {}
        if overlap.size:
            ii, jj = linear_sum_assignment(1 - overlap)
            matched = {int(i): int(j) for i, j in zip(ii, jj) if overlap[i, j] >= .5}
        candidates = [dict(interval=pair, source="endpoint_model", cnn_agreement=i in matched)
                      for i, pair in enumerate(first)]
        matched_cnn = set(matched.values())
        candidates.extend(dict(interval=pair, source="cnn_addition", cnn_agreement=True)
                          for i, pair in enumerate(second) if i not in matched_cnn)
        local_shifts = None
        if self.feedback is not None and self.feedback.local_endpoint_consistency_weight:
            local_shifts = self.endpoint_model.local_endpoint_shifts(gray)
        return dict(candidates=candidates, excluded=original["excluded"] + cnn_result["excluded"],
                    cnn_proposals=cnn_proposals, cnn_refined=second,
                    unclosed_structure_ranges=unclosed_axial_ranges(gray),
                    raw_phase_evidence=(multiband_phase_evidence(gray, ignored_ranges) if self.feedback is not None
                                        else axial_phase_evidence(gray, ignored_ranges)),
                    cnn_probability=cnn_probability, cnn_threshold=threshold,
                    endpoint_probability=endpoint_maps,
                    local_endpoint_shifts=local_shifts,
                    cnn_maximum_length_channels=maximum_length,feedback_parameters=parameters,
                    ignored_ranges=[list(pair) for pair in ignored_ranges],
                    frame_sha256=hashlib.sha256(gray.tobytes()).hexdigest() if self.feedback is not None else None,
                    frame_shape=list(gray.shape))

    def review(self, gray: np.ndarray, prepared: dict) -> dict:
        """Review candidates from this exact frame, retaining each model's vote."""
        if self.feedback is not None:
            from .recognition_feedback import review_with_feedback

            return review_with_feedback(gray, prepared, self.classifier, self.feedback)
        candidates = prepared["candidates"]
        probabilities = self.classifier.scores(gray, [row["interval"] for row in candidates])
        if len(probabilities) != len(candidates) or any(not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities):
            raise ValueError("Every candidate requires a finite DINO review score")
        reviews = []
        for row, value in zip(candidates, probabilities):
            votes = dict(endpoint=row["source"] == "endpoint_model", cnn=row["cnn_agreement"], dino=value >= .5)
            supporting = sum(votes.values())
            status = "accepted_optical_candidate" if supporting >= 2 else "model_rejected_phase"
            if supporting >= 2 and votes["endpoint"] != votes["cnn"] and value < .6:
                status = "weak_dino_single_phase_support"
            if not prepared["raw_phase_evidence"]["sufficient"]:
                status = "insufficient_raw_phase_evidence"
            if any(min(row['interval'][1],b)>max(row['interval'][0],a)
                   for a,b in prepared.get('unclosed_structure_ranges',[])):
                status = 'unclosed_axial_structure'
            reviews.append(dict(**row, dino_score=value, votes=votes, supporting_models=supporting,
                                model_disagreement=supporting < 3, status=status))
        # Multiple incompatible proposals preserve a disagreement for review.
        approved = [i for i, row in enumerate(reviews) if row["status"] == "accepted_optical_candidate"]
        conflicts = set()
        for position, i in enumerate(approved):
            a, b = reviews[i]["interval"]
            for j in approved[position + 1:]:
                c, d = reviews[j]["interval"]
                if min(b, d) > max(a, c):
                    conflicts.update((i, j))
        for i in conflicts:
            reviews[i]["status"] = "overlapping_model_proposals"
        accepted = sorted(row["interval"] for row in reviews if row["status"] == "accepted_optical_candidate")
        return dict(intervals=accepted, candidate_reviews=reviews,
                    excluded=prepared["excluded"],
                    cnn_proposals=prepared["cnn_proposals"], cnn_refined=prepared["cnn_refined"],
                    models_executed=["endpoint_model", "adapted_sam_weak_cnn"] + (["dinov2_review_head"] if candidates else []),
                    model_calls=dict(endpoint=1, cnn=1, dino_crops=len(candidates)),
                    decision_policy="two_of_three_with_single_phase_dino_margin",
                    single_phase_dino_minimum_score=.6,
                    raw_phase_evidence=prepared["raw_phase_evidence"],
                    unclosed_structure_ranges=prepared.get('unclosed_structure_ranges',[]),
                    frame_status="reviewed_optical_candidates" if accepted else "model_review_unresolved",
                    physical_measurement_accepted=False, control_authorized=False)
