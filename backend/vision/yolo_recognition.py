"""Portable YOLO/CNN/endpoint/DINO recognition for sync and staged workers."""

from __future__ import annotations

import copy
import hashlib
import threading
import uuid
from dataclasses import dataclass

import cv2
import numpy as np

from .endpoint_shadow import bound_endpoint_proposals
from .endpoint_review_policy import interval_review_status
from .recognition_preprocess import model_view
from .reference_endpoints import endpoint_context_features, phase_probability_intervals
from .object_size_review import finish_object_review, validate_object_policy


YOLO_PREPROCESS_MODES = frozenset(
    {"percentile_1_99", "robust_interior_iqr", "channel_model_view",
     "isotropic_percentile_1_99", "isotropic_padded_1_99"}
)


@dataclass(frozen=True)
class AxialYoloTransform:
    x_scale: float = 1.0
    x_offset: float = 0.0
    y_scale: float = 1.0
    y_offset: float = 0.0
    content_rows: tuple[float, float] = (0.0, 128.0)

    def forward_x(self, value: float) -> float:
        return value * self.x_scale + self.x_offset

    def inverse_x(self, value: float) -> float:
        return (value - self.x_offset) / self.x_scale


def axial_yolo_input(
    gray,
    *,
    preprocess_mode: str = "percentile_1_99",
    normalized=None,
    matrix=None,
    return_transform: bool = False,
):
    """Return BGR and exact axial scale, or the full affine when requested."""
    if preprocess_mode not in YOLO_PREPROCESS_MODES:
        raise ValueError(f"Unsupported YOLO preprocess_mode: {preprocess_mode!r}")

    def pack(image: np.ndarray, transform: AxialYoloTransform):
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), transform if return_transform else transform.x_scale

    def stretch(view: np.ndarray) -> np.ndarray:
        low, high = np.percentile(view, [1, 99])
        return np.clip((view.astype(np.float32) - low) * 255 / max(float(high - low), 2.0), 0, 255).astype(np.uint8)

    def resize(view: np.ndarray, *, x_scale: float = 1.0, y_scale: float = 1.0):
        vertical_resize = 128 / view.shape[0]
        return pack(cv2.resize(view, (view.shape[1], 128)), AxialYoloTransform(
            x_scale=x_scale, y_scale=y_scale * vertical_resize, y_offset=(vertical_resize - 1) / 2,
        ))

    if preprocess_mode == "percentile_1_99":
        return resize(stretch(gray))
    if preprocess_mode == "isotropic_percentile_1_99":
        view, mat = model_view(gray, dict(channel_span_px=31, row_center=False))
        return resize(stretch(view), x_scale=float(mat[0, 0]), y_scale=float(mat[1, 1]))
    if preprocess_mode == "isotropic_padded_1_99":
        height, width = gray.shape
        if min(height, width) < 2:
            raise ValueError("Padded YOLO preprocessing requires a two-dimensional channel strip")
        scale = min(111 / (height - 1), 8191 / (width - 1))
        pad = (127 - (height - 1) * scale) / 2
        view = cv2.warpAffine(stretch(gray), np.array([[scale, 0., 0.], [0., scale, pad]]),
                              (min(8192, int(np.ceil((width - 1) * scale)) + 1), 128),
                              flags=cv2.INTER_LINEAR, borderValue=114)
        return pack(view, AxialYoloTransform(scale, 0., scale, pad, (pad, 128 - pad)))
    if preprocess_mode == "robust_interior_iqr":
        height = int(gray.shape[0])
        margin = max(1, int(round(0.10 * height))) if height >= 10 else 0
        interior = gray[margin : height - margin, :] if margin > 0 else gray
        q25, q75 = np.percentile(interior, [25, 75])
        iqr = max(float(q75 - q25), 2.0)
        med = float(np.median(interior))
        low = med - 2.5 * iqr
        high = med + 2.5 * iqr
        image = np.clip((gray.astype(np.float32) - low) * 255 / max(high - low, 2.0), 0, 255).astype(np.uint8)
        return resize(image)
    # channel_model_view preserves model_view width and reports exact horizontal scale matrix[0, 0].
    if normalized is not None and matrix is not None:
        view, mat = normalized, matrix
    else:
        view, mat = model_view(gray, dict(channel_span_px=31, row_center=True))
    x_scale = float(mat[0, 0])
    low, high = np.percentile(view, [2, 98])
    image = np.clip((view.astype(np.float32) - low) * 255 / max(float(high - low), 1e-3), 0, 255).astype(np.uint8)
    return resize(image, x_scale=x_scale, y_scale=float(mat[1, 1]))


def axial_yolo_image(gray, *, preprocess_mode: str = "percentile_1_99", normalized=None):
    return axial_yolo_input(gray, preprocess_mode=preprocess_mode, normalized=normalized)[0]


def overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0])) / (max(a[1], b[1]) - min(a[0], b[0]))


def _cnn_extent_supported(interval, proposal):
    interval_length = interval[1] - interval[0]
    proposal_length = proposal[1] - proposal[0]
    tolerance = .10 * proposal_length
    return max(abs(interval[0] - proposal[0]), abs(interval[1] - proposal[1]),
               abs(interval_length - proposal_length)) <= tolerance


class YoloReviewedRecognition:
    measurement_coordinates = "source_channel_metric"

    def __init__(
        self, yolo, cnn, classifier, *, parameters, flow_direction, device="cpu", mlp=None, ridge=None, generation=""
    ):
        if flow_direction not in ("right_to_left", "left_to_right"):
            raise ValueError("Explicit flow direction required")
        config = dict(parameters)
        object_policy = validate_object_policy(classifier, config)
        if (
            config.get("variant") not in ("raw", "local_ridge", "local_mlp")
            or not 0 < config.get("confidence", 0) < 1
            or config.get("profile") not in ("yolo_endpoint", "soft_fusion")
        ):
            raise ValueError("Validated YOLO selection parameters required")
        if config["variant"] == "local_mlp" and mlp is None or config["variant"] == "local_ridge" and ridge is None:
            raise ValueError("Selected endpoint weights are missing")
        review_confidence = config.get("review_confidence", config["confidence"])
        if (isinstance(review_confidence, bool) or not isinstance(review_confidence, (int, float))
                or not np.isfinite(review_confidence) or not 0.1 <= review_confidence <= config["confidence"]):
            raise ValueError("YOLO review confidence must be between 0.1 and primary confidence")
        for name in ("primary_phase_min", "primary_extent_min", "rescue_phase_min", "rescue_extent_min"):
            if name in config and (isinstance(config[name], bool) or not isinstance(config[name], (int, float))
                    or not np.isfinite(config[name]) or not 0 <= config[name] <= 1):
                raise ValueError("Finite review thresholds in [0, 1] required")
        preprocess_mode = config.get("preprocess_mode", "percentile_1_99")
        if preprocess_mode not in YOLO_PREPROCESS_MODES:
            raise ValueError(f"YOLO preprocess_mode must be one of {sorted(YOLO_PREPROCESS_MODES)}")
        config["preprocess_mode"] = preprocess_mode
        if review_confidence < config["confidence"] and not object_policy and not all(
                name in config for name in ("rescue_phase_min", "rescue_extent_min")):
            raise ValueError("Lower-confidence rescue requires explicit phase and extent thresholds")
        self.yolo, self.cnn, self.classifier = yolo, cnn, classifier
        self.parameters = config
        self.device = device
        self.mlp, self.ridge = mlp, ridge
        self.metadata = dict(
            flow_direction=flow_direction, optical_model="yolo_cnn_dino_reviewed_v1", generation=generation
        )
        self._lock = threading.RLock()
        # YOLO's mutable predictor is serialized independently of the read-only
        # DINO stage, so the next cycle can prepare candidates during review.
        self._review_lock = threading.RLock()
        self._session = uuid.uuid4().hex

    def new_session(self):
        result = copy.copy(self)
        result.metadata = copy.deepcopy(self.metadata)
        result.parameters = copy.deepcopy(self.parameters)
        result._session = uuid.uuid4().hex
        return result

    def reset_feedback(self, *, keep_parameters=False):
        self._session = uuid.uuid4().hex

    def feedback_context_current(self, prepared):
        return prepared is not None and prepared.get("session") == self._session

    def commit_feedback(self, prepared, result):
        return dict(committed=False, reason="frozen_shared_weights_private_calibration_is_explicit")

    def _correction_maps(self, gray, normalized):
        result = {}
        if self.mlp is not None:
            features = endpoint_context_features(normalized)
            hidden = np.tanh(features @ self.mlp["hidden"].T + self.mlp["hidden_bias"])
            result["local_mlp"] = np.clip(hidden @ self.mlp["coef"].T + self.mlp["bias"], -0.8, 0.8)
        if self.ridge is not None:
            context = gray.astype(np.float32) - np.median(gray, axis=1, keepdims=True)
            result["local_ridge"] = np.clip(
                endpoint_context_features(context) @ self.ridge["coef"] + self.ridge["intercept"], -0.8, 0.8
            )
        return result

    def prepare(self, gray, *, ignored_ranges=()):
        normalized, matrix = model_view(gray, dict(channel_span_px=31, row_center=True))
        with self._lock:
            probability = self.cnn.probability(normalized)
            yolo_img, yolo_transform = axial_yolo_input(
                gray,
                preprocess_mode=self.parameters.get("preprocess_mode", "percentile_1_99"),
                normalized=normalized,
                matrix=matrix,
                return_transform=True,
            )
            output = self.yolo.predict(
                yolo_img,
                imgsz=640,
                conf=0.001,
                iou=0.5,
                max_det=64,
                device=self.device,
                verbose=False,
                rect=True,
            )[0]
            boxes = output.boxes.xyxy.detach().cpu().numpy()
            confidence = output.boxes.conf.detach().cpu().numpy()
            maps = self._correction_maps(gray, normalized)
        kept = []
        for box, score in sorted(zip(boxes, confidence), key=lambda v: -float(v[1])):
            pair = [yolo_transform.inverse_x(float(box[index])) for index in (0, 2)]
            if (
                float(score) >= 0.1
                and 0 < pair[0] < pair[1] < gray.shape[1] - 1
                and not any(min(pair[1], p[1]) >= max(pair[0], p[0]) for p, _ in kept)
            ):
                kept.append((pair, float(score)))
        kept.sort(key=lambda v: v[0][0])
        cnn_groups = {
            threshold: [
                [a / matrix[0, 0], b / matrix[0, 0]]
                for a, b in phase_probability_intervals(
                    probability, normalized.shape[0], threshold, maximum_length_channels=32.0
                )
            ]
            for threshold in (0.3, 0.5, 0.7)
        }
        candidates = {}
        groups = [("yolo", [p for p, _ in kept], [v for _, v in kept], None)]
        groups += [("cnn", pairs, [0.0] * len(pairs), threshold) for threshold, pairs in cnn_groups.items()]
        for origin, pairs, scores, threshold in groups:
            variants = {"raw": pairs}
            for name, shifts in maps.items():
                proposed = np.asarray(pairs, dtype=float).reshape(-1, 2).copy()
                for side in (0, 1):
                    scale = matrix[0, 0] if name == "local_mlp" else 1.0
                    span = (normalized.shape[0] - 1) / scale if name == "local_mlp" else gray.shape[0] - 1
                    proposed[:, side] += (
                        0.375 * span * np.interp(proposed[:, side] * scale, np.arange(len(shifts)), shifts[:, side])
                    )
                variants[name] = bound_endpoint_proposals(pairs, proposed, gray.shape[1], max_shift_px=0.3 * span)
            for variant, proposals in variants.items():
                for pair, score in zip(proposals, scores):
                    a, b = map(float, pair)
                    if not 0 <= a < b < gray.shape[1] - 1:
                        continue
                    key = tuple(round(v, 4) for v in (a, b))
                    row = candidates.setdefault(
                        key, dict(interval=[a, b], origins=[], yolo_confidence=0.0, cnn_thresholds=[])
                    )
                    row["origins"].append([origin, variant])
                    row["yolo_confidence"] = max(row["yolo_confidence"], score)
                    if threshold is not None and threshold not in row["cnn_thresholds"]:
                        row["cnn_thresholds"].append(threshold)
        for row in candidates.values():
            a, b = row["interval"]
            left = max(0, int(np.ceil(a * matrix[0, 0])))
            right = min(len(probability), int(np.floor(b * matrix[0, 0])) + 1)
            row["cnn_body_probability"] = float(np.mean(probability[left:right])) if right > left else 0.0
            row["cnn_agreement"] = max(
                (overlap(row["interval"], p) for pairs in cnn_groups.values() for p in pairs), default=0.0
            )
        return dict(
            candidates=list(candidates.values()),
            monitor_intervals=[row['interval'] for row in candidates.values()
                if ['yolo', self.parameters['variant']] in row['origins']
                and row['yolo_confidence'] >= self.parameters['confidence']
                and not any(min(row['interval'][1], b) > max(row['interval'][0], a)
                            for a, b in ignored_ranges)],
            normalized=normalized,
            normalized_cnn_probability=probability,
            matrix=matrix.tolist(),
            native_shape=list(gray.shape),
            native_sha256=hashlib.sha256(gray.tobytes()).hexdigest(),
            ignored_ranges=[list(p) for p in ignored_ranges],
            session=self._session,
            model_calls=dict(
                yolo=1, cnn=1, endpoint_mlp=int(self.mlp is not None), endpoint_ridge=int(self.ridge is not None)
            ),
        )

    def _validate_prepared(self, gray, prepared):
        if (
            not self.feedback_context_current(prepared)
            or list(gray.shape) != prepared["native_shape"]
            or hashlib.sha256(gray.tobytes()).hexdigest() != prepared["native_sha256"]
        ):
            raise ValueError("YOLO review requires its exact source frame and current session")

    def _review_indices(self, prepared: dict) -> list[int]:
        """Keep geometric support from every proposal, encode decision inputs only."""
        config = self.parameters
        additions = config['profile'] == 'soft_fusion' and config.get('allow_cnn_additions', False)
        return [i for i, row in enumerate(prepared['candidates']) if (
            ['yolo', config['variant']] in row['origins']
            and row['yolo_confidence'] >= config.get('review_confidence', config['confidence'])
        ) or (
            additions and ['cnn', config['variant']] in row['origins']
            and config.get('cnn_threshold', .5) in row['cnn_thresholds']
        )]

    def _review_input(self, prepared):
        scale = prepared["matrix"][0][0]
        return prepared['normalized'], [
            [prepared['candidates'][i]['interval'][0] * scale,
             prepared['candidates'][i]['interval'][1] * scale] for i in self._review_indices(prepared)
        ]

    def review(self, gray, prepared):
        self._validate_prepared(gray, prepared)
        with self._review_lock:
            review = self.classifier.review_candidates(*self._review_input(prepared))
        if not self.feedback_context_current(prepared):
            raise ValueError('Recognition session changed during review')
        return self._finish_review(gray, prepared, review)

    def review_many(self, frames, prepared_frames, *, encoder_batch_size: int = 16):
        """Review a bounded cycle of prepared frames with unchanged selection."""
        if len(frames) != len(prepared_frames) or not 1 <= len(frames) <= 16:
            raise ValueError('Review requires matching batches of 1 to 16 source frames')
        for gray, prepared in zip(frames, prepared_frames):
            self._validate_prepared(gray, prepared)
        with self._review_lock:
            reviews = self.classifier.review_frames(
                [self._review_input(prepared) for prepared in prepared_frames],
                encoder_batch_size=encoder_batch_size,
            )
        if len(reviews) != len(frames):
            raise ValueError('Every source frame requires its own review result')
        if not all(self.feedback_context_current(prepared) for prepared in prepared_frames):
            raise ValueError('Recognition session changed during batch review')
        return [self._finish_review(gray, prepared, review) for gray, prepared, review in zip(frames, prepared_frames, reviews)]

    def review_temporal_frame(self, gray, prepared, result, earlier, later, *, timestamps, settings):
        """Recheck a bracketed missed proposal on its original image."""
        from .temporal_support import bracketed_candidates

        self._validate_prepared(gray, prepared)
        width = gray.shape[1]
        existing = result.get('detected_intervals', result['intervals'])
        earlier_pairs, later_pairs = earlier['intervals'], later['intervals']
        if not earlier_pairs or not later_pairs:
            return result
        candidates = [row for row in prepared['candidates']
            if ['yolo', self.parameters['variant']] in row['origins']
            and .1 <= row['yolo_confidence'] < self.parameters['confidence']
            and not any(min(row['interval'][1], b) > max(row['interval'][0], a) for a,b in existing)
            and interval_review_status(row['interval'],width,prepared['ignored_ranges'])=='reviewable_candidate']
        indices = bracketed_candidates(earlier_pairs,[row['interval'] for row in candidates],later_pairs,
            timestamps=timestamps,width=width,direction=self.metadata['flow_direction'],settings=settings)
        if not indices:
            return result
        indices = indices[:8]
        intervals = [candidates[i]['interval'] for i in indices]
        scale = prepared['matrix'][0][0]
        with self._review_lock:
            review = self.classifier.review_candidates(prepared['normalized'],
                [[scale*a,scale*b] for a,b in intervals])
        if not self.feedback_context_current(prepared) or len(review['reviews']) != len(intervals):
            raise ValueError('Temporal review requires an opinion from the same source session for every candidate')
        opinions = [dict(interval=pair,**opinion) for pair,opinion in zip(intervals,review['reviews'])]
        accepted = [row['interval'] for row in opinions if all(v is not None and np.isfinite(v) and v >= .6
                    for v in (row['phase_score'],row['extent_score'],row.get('object_score',1.)))]
        return dict(result, detected_intervals=sorted([*existing,*accepted]),
            size_pending_intervals=sorted([*result.get('size_pending_intervals',[]),*accepted]),
            temporal_review=dict(opinions=opinions,added_objects=accepted,
                bound_source=settings.bound_source,timestamps=list(timestamps),size_feedback_eligible=False),
            model_calls=dict(result['model_calls'],temporal_dino_candidates=len(indices),
                             temporal_dino_encoder_crops=review['encoder_crops']))

    def _finish_review(self, gray, prepared, review):
        candidates = copy.deepcopy(prepared['candidates'])
        indices = self._review_indices(prepared)
        if len(indices) != len(review['reviews']):
            raise ValueError('Every decision candidate requires its own review opinion')
        for row in candidates:
            row.update(dino_review_status='not_required_by_selection', phase_score=None, extent_score=None,
                       selection_status='not_selected_for_review')
        for i, opinion in zip(indices, review["reviews"]):
            candidates[i].update(opinion, dino_review_status='executed', selection_status='reviewed_not_selected')
        config = self.parameters
        if validate_object_policy(self.classifier, config):
            result = finish_object_review(gray, prepared, candidates, indices, review, config,
                                          list(self._correction_names()))
            result['optical_error_model'] = copy.deepcopy(self.metadata.get('optical_error_model'))
            return result
        primary = [
            r
            for r in candidates
            if ["yolo", config["variant"]] in r["origins"] and r["yolo_confidence"] >= config["confidence"]
        ]
        selected = []
        for row in sorted(primary, key=lambda r: -r["yolo_confidence"]):
            if any(name in config and (row[score] is None or not np.isfinite(row[score])
                    or row[score] < config[name]) for name, score in (
                        ('primary_phase_min', 'phase_score'), ('primary_extent_min', 'extent_score'))):
                row['selection_status'] = 'rejected_primary_deep_review'
                continue
            if (
                config["profile"] == "soft_fusion"
                and row["phase_score"] < 0.1
                and row["cnn_agreement"] < 0.2
                and row["yolo_confidence"] < 0.5
            ):
                row['selection_status'] = 'rejected_weak_phase_support'
                continue
            if not any(
                min(row["interval"][1], p["interval"][1]) > max(row["interval"][0], p["interval"][0]) for p in selected
            ):
                selected.append(row)
                row['selection_status'] = 'selected_yolo_primary'
            else:
                row['selection_status'] = 'overlaps_selected_candidate'
        # Review low-confidence YOLO proposals before discarding them. This is
        # an explicit bundle policy, so old validated bundles keep their output.
        # Rescue needs both phase and complete-extent evidence from the existing
        # DINO head; lowering the proposal threshold alone cannot accept a box.
        if config.get('review_confidence', config['confidence']) < config['confidence']:
            rescue = [candidates[i] for i in indices if ['yolo', config['variant']] in candidates[i]['origins']
                      and config['review_confidence'] <= candidates[i]['yolo_confidence'] < config['confidence']]
            for row in sorted(rescue, key=lambda r: -r['yolo_confidence']):
                if any(row[score] is None or not np.isfinite(row[score]) or row[score] < config[name]
                       for name, score in (('rescue_phase_min', 'phase_score'),
                                           ('rescue_extent_min', 'extent_score'))):
                    row['selection_status'] = 'rejected_rescue_deep_review'
                elif any(min(row['interval'][1], p['interval'][1]) > max(row['interval'][0], p['interval'][0])
                         for p in selected):
                    row['selection_status'] = 'overlaps_selected_candidate'
                else:
                    selected.append(row)
                    row['selection_status'] = 'selected_yolo_rescue'
        if config["profile"] == "soft_fusion" and config.get("allow_cnn_additions", False):
            for row in sorted((candidates[i] for i in indices), key=lambda r: -r["extent_score"]):
                if (
                    row['selection_status'] != 'rejected_primary_deep_review'
                    and ["cnn", config["variant"]] in row["origins"]
                    and config.get("cnn_threshold", 0.5) in row["cnn_thresholds"]
                    and min(row["phase_score"], row["extent_score"]) >= config.get("addition_threshold", 0.9)
                    and row["cnn_body_probability"] >= 0.7
                    and not any(
                        min(row["interval"][1], p["interval"][1]) > max(row["interval"][0], p["interval"][0])
                        for p in selected
                    )
                ):
                    support = [r['interval'] for r in candidates
                               if r['yolo_confidence'] >= 0.1 and overlap(row['interval'], r['interval']) >= 0.5]
                    if not support:
                        continue
                    # An overlapping CNN mask may cover only the droplet body.
                    if not any(_cnn_extent_supported(row['interval'], pair) for pair in support):
                        row['selection_status'] = 'cnn_extent_not_corroborated'
                        continue
                    selected.append(row)
                    row['selection_status'] = 'selected_cnn_addition'
        pairs = []
        excluded = []
        for row in sorted(selected, key=lambda r: r["interval"][0]):
            status = interval_review_status(row["interval"], gray.shape[1], prepared["ignored_ranges"])
            if status == "reviewable_candidate":
                pairs.append(row["interval"])
            else:
                row['selection_status'] = status
                excluded.append(dict(interval=row["interval"], reason=status))
        calls = dict(
            prepared["model_calls"], dino_candidates=len(indices), dino_encoder_crops=review["encoder_crops"],
            dino_skipped_candidates=len(candidates) - len(indices)
        )
        return dict(
            intervals=pairs,
            candidate_reviews=candidates,
            excluded=excluded,
            model_calls=calls,
            models_executed=["yolo26n", "native_context_cnn"]
            + list(self._correction_names())
            + (["dinov2_phase_extent_head"] if indices else []),
            interval_source="reviewed_yolo_primary",
            measurement_source="async_yolo_cnn_endpoint_dino",
            decision_policy=dict(config),
            optical_error_model=copy.deepcopy(self.metadata.get('optical_error_model')),
            frame_status="reviewed_optical_candidates" if pairs else "model_review_unresolved",
            physical_measurement_accepted=False,
            control_authorized=False,
        )

    def _correction_names(self):
        return [
            name
            for name, active in (("endpoint_mlp", self.mlp is not None), ("endpoint_ridge", self.ridge is not None))
            if active
        ]

    def predict(self, gray, *, ignored_ranges=()):
        return self.review(gray, self.prepare(gray, ignored_ranges=ignored_ranges))
