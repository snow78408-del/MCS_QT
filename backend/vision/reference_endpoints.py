"""Source-bound offline body and endpoint inference using array-only forests."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .endpoint_review_policy import interval_review_status
from .endpoint_shadow import bound_endpoint_proposals


DENSE_OFFSETS = (-32, -24, -16, -12, -8, -6, -4, -2, 0, 2, 4, 6, 8, 12, 16, 24, 32)


def endpoint_context_features(gray: np.ndarray, kind: str = "raw") -> np.ndarray:
    if gray.ndim != 2 or min(gray.shape) < 8 or not np.isfinite(gray).all():
        raise ValueError("Finite grayscale channel image required")
    if kind not in ("raw", "rowcenter"):
        raise ValueError("Unsupported endpoint feature normalization")
    image = gray.astype(np.float32)
    if kind == "rowcenter":
        image -= np.median(image, axis=1, keepdims=True)
    width = image.shape[1]
    strip = cv2.resize(image, (width, 12), interpolation=cv2.INTER_AREA)
    strip = (strip - np.median(strip)) / max(float(strip.std()), 2.0)
    padded = np.pad(strip, ((0, 0), (32, 32)), mode="edge")
    return np.concatenate([padded[:, 32 + offset:32 + offset + width].T
                           for offset in DENSE_OFFSETS], axis=1).astype(np.float32)


def phase_probability_intervals(probability, height: int, threshold: float,
                                maximum_length_channels: float = 6.) -> list[list[float]]:
    """Decode bodies whose two occupancy crossings are visible in the frame."""
    values = np.asarray(probability, np.float32)
    if (values.ndim != 1 or len(values) < 8 or not np.isfinite(values).all()
            or np.any(values < 0) or np.any(values > 1) or not 0 < threshold < 1 or height < 8
            or isinstance(maximum_length_channels,bool) or not math.isfinite(maximum_length_channels)
            or not .75 < maximum_length_channels <= 32):
        raise ValueError("Invalid axial probability contract")
    values = cv2.GaussianBlur(values.reshape(1, -1), (0, 0), 1.0).ravel()
    active = values >= threshold
    changes = np.diff(np.r_[False, active, False].astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    result = []
    for start, end in zip(starts, ends):
        # Require a measured crossing on each side, including near-edge bodies.
        if start == 0 or end == len(values) - 1:
            continue
        left = start - 1 + (threshold - values[start - 1]) / max(float(values[start] - values[start - 1]), 1e-9)
        right = end + (values[end] - threshold) / max(float(values[end] - values[end + 1]), 1e-9)
        if .75 * (height - 1) <= right - left <= maximum_length_channels * (height - 1):
            result.append([float(left), float(right)])
    return result


def _subpixel_peak(values: np.ndarray, index: int) -> float:
    if index <= 0 or index >= len(values) - 1:
        return float(index)
    left, center, right = values[index - 1:index + 2]
    denominator = left - 2 * center + right
    if denominator >= -1e-10:
        return float(index)
    return float(index + np.clip(.5 * (left - right) / denominator, -.5, .5))


def refine_endpoint_heatmaps(seeds, scores: np.ndarray, height: int,
                             radius_fraction: float, move_penalty: float) -> list[tuple[float, float]]:
    if (scores.ndim != 2 or scores.shape[1] != 3 or scores.shape[0] < 8
            or not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1)
            or height < 8 or not 0 < radius_fraction <= .8
            or not math.isfinite(move_penalty) or move_penalty < 0):
        raise ValueError("Finite bounded body and endpoint probability maps required")
    width = len(scores)
    original = bound_endpoint_proposals(seeds, seeds, width)
    radius = radius_fraction * (height - 1)
    left_map = gaussian_filter1d(scores[:, 1], .7)
    right_map = gaussian_filter1d(scores[:, 2], .7)
    x = np.arange(width)
    proposals = []
    for index, (left, right) in enumerate(original):
        lower = original[index - 1][1] + 1 if index else 1.0
        upper = original[index + 1][0] - 1 if index + 1 < len(original) else width - 2.0
        left_indices = np.arange(max(1, math.ceil(max(lower, left - radius))), min(width - 2, math.floor(left + radius)) + 1)
        right_indices = np.arange(max(1, math.ceil(right - radius)), min(width - 2, math.floor(min(upper, right + radius))) + 1)
        if (not len(left_indices) or not len(right_indices)
                or np.ptp(left_map[left_indices]) < .02 or np.ptp(right_map[right_indices]) < .02):
            proposals.append((left, right))
            continue
        left_score = left_map - move_penalty * ((x - left) / (height - 1)) ** 2
        right_score = right_map - move_penalty * ((x - right) / (height - 1)) ** 2
        objective = left_score[left_indices, None] + right_score[None, right_indices]
        length = right_indices[None, :] - left_indices[:, None]
        feasible = (length >= .75 * (height - 1)) & (length <= 6 * (height - 1))
        if not feasible.any():
            proposals.append((left, right))
            continue
        objective = np.where(feasible, objective, -np.inf)
        i, j = np.unravel_index(np.argmax(objective), objective.shape)
        refined_left = _subpixel_peak(left_score, int(left_indices[i]))
        refined_right = _subpixel_peak(right_score, int(right_indices[j]))
        valid_length = .75 * (height - 1) <= refined_right - refined_left <= 6 * (height - 1)
        proposals.append((refined_left, refined_right) if valid_length else (left, right))
    return bound_endpoint_proposals(original, proposals, width, max_shift_px=radius)


class ReferenceEndpointModel:
    """Pure array inference for a reviewed chip's optical research candidate."""

    def __init__(self, path: str | Path) -> None:
        try:
            with np.load(path, allow_pickle=False) as archive:
                self.metadata = json.loads(str(archive["metadata"].item()))
                self.arrays = {key: np.array(archive[key], copy=True) for key in archive.files if key != "metadata"}
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("Unreadable array endpoint model") from exc
        metadata = self.metadata
        if not isinstance(metadata, dict):
            raise ValueError("Endpoint metadata must be an object")
        parameters = [metadata.get(name) for name in ("threshold", "radius_fraction", "move_penalty")]
        if (any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                for value in parameters)
                or metadata.get("schema") != "reference-endpoint-forest-v1"
                or metadata.get("control_authorized") is not False
                or metadata.get("feature_kind") not in ("raw", "rowcenter")
                or not 0 < metadata.get("threshold", 0) < 1
                or not 0 < metadata.get("radius_fraction", 0) <= .8
                or not math.isfinite(metadata.get("move_penalty", -1))
                or metadata["move_penalty"] < 0):
            raise ValueError("Invalid reference endpoint model metadata")
        self.head_scale = np.asarray(metadata.get("head_scale"), float)
        if self.head_scale.shape != (3,) or not np.isfinite(self.head_scale).all() or np.any(self.head_scale <= 0):
            raise ValueError("Invalid endpoint output scales")
        if not {"roots", "left", "right", "feature", "threshold", "values"}.issubset(self.arrays):
            raise ValueError("Incomplete endpoint forest")
        roots = self.arrays["roots"]
        left, right, feature, threshold, values = (self.arrays[key] for key in ("left", "right", "feature", "threshold", "values"))
        if left.ndim != 1 or not np.issubdtype(values.dtype, np.number) or not np.issubdtype(threshold.dtype, np.number):
            raise ValueError("Numeric one-dimensional forest structure required")
        count = len(left)
        if (not 0 < count <= 2_000_000 or roots.ndim != 1 or not 0 < len(roots) <= 1024
                or any(array.shape != (count,) for array in (left, right, feature, threshold))
                or values.shape != (count, 3) or not np.isfinite(values).all() or not np.isfinite(threshold).all()
                or any(not np.issubdtype(array.dtype, np.integer) for array in (roots, left, right, feature))
                or roots[0] != 0 or np.any(np.diff(roots) <= 0) or roots[-1] >= count):
            raise ValueError("Invalid array forest shapes or values")
        for start, stop in zip(roots, np.r_[roots[1:], count]):
            indices = np.arange(start, stop)
            leaves = left[start:stop] == -1
            if (np.any(right[start:stop][leaves] != -1)
                    or np.any(left[start:stop][~leaves] <= indices[~leaves])
                    or np.any(right[start:stop][~leaves] <= indices[~leaves])
                    or np.any(left[start:stop][~leaves] >= stop) or np.any(right[start:stop][~leaves] >= stop)
                    or np.any(feature[start:stop][~leaves] < 0) or np.any(feature[start:stop][~leaves] >= 204)):
                raise ValueError("Invalid forest child or feature indices")
        if np.any(values < 0) or np.any(values > self.head_scale[None, :] + 1e-8):
            raise ValueError("Endpoint forest outputs exceed declared scales")
        local = metadata.get("local_correction")
        if local is not None:
            if (not isinstance(local, dict) or local.get("feature_kind") not in ("raw", "rowcenter")
                    or isinstance(local.get("strength"), bool)
                    or not isinstance(local.get("strength"), (int, float))
                    or not math.isfinite(local["strength"]) or not 0 < local["strength"] <= 1):
                raise ValueError("Invalid local endpoint correction")
            architecture = local.get('architecture', 'linear')
            hidden = self.arrays.get('local_hidden_coef', np.empty(0))
            input_features = 204
            keys = ['local_coef', 'local_intercept']
            if architecture == 'context_mlp_v1':
                if (hidden.ndim != 2 or hidden.shape[1] != 204 or not 1 <= hidden.shape[0] <= 128
                        or self.arrays.get('local_hidden_intercept', np.empty(0)).shape != (hidden.shape[0],)):
                    raise ValueError('Invalid bounded local endpoint hidden layer')
                input_features = hidden.shape[0]
                keys.extend(['local_hidden_coef', 'local_hidden_intercept'])
            elif architecture != 'linear':
                raise ValueError('Unsupported local endpoint correction architecture')
            if (self.arrays.get('local_coef', np.empty(0)).shape != (input_features, 2)
                    or self.arrays.get('local_intercept', np.empty(0)).shape != (2,)
                    or any(not np.isfinite(self.arrays[key]).all() for key in keys)):
                raise ValueError('Invalid local endpoint correction weights')
        for array in self.arrays.values():
            array.setflags(write=False)

    def predict_scores(self, gray: np.ndarray) -> np.ndarray:
        features = endpoint_context_features(gray, self.metadata["feature_kind"])
        result = np.zeros((len(features), 3), float)
        left, right, split, threshold, values = (self.arrays[key] for key in ("left", "right", "feature", "threshold", "values"))
        roots = self.arrays["roots"]
        # Traverse a bounded group of trees together to amortize Python work.
        for start in range(0, len(roots), 64):
            group = roots[start:start + 64]
            nodes = np.broadcast_to(group[:, None], (len(group), len(features))).copy()
            for _ in range(64):
                active = left[nodes] >= 0
                if not active.any():
                    break
                trees, rows = np.nonzero(active)
                current = nodes[trees, rows]
                branch = features[rows, split[current]] <= threshold[current]
                nodes[trees, rows] = np.where(branch, left[current], right[current])
            else:
                raise ValueError("Endpoint forest exceeded its bounded traversal depth")
            result += values[nodes].sum(axis=0)
        return np.clip(result / len(self.arrays["roots"]) / self.head_scale, 0, 1)

    def predict(self, gray: np.ndarray, *, ignored_ranges=()) -> dict:
        scores = self.predict_scores(gray)
        seeds = phase_probability_intervals(scores[:, 0], gray.shape[0], self.metadata["threshold"])
        return self._finish(gray, scores, seeds, ignored_ranges)

    def refine_candidates(self, gray: np.ndarray, intervals, *, ignored_ranges=()) -> dict:
        """Refine externally proposed bodies using the same endpoint model."""
        return self._finish(gray, self.predict_scores(gray), intervals, ignored_ranges)

    def predict_and_refine(self, gray: np.ndarray, intervals, *, ignored_ranges=()) -> tuple[dict, dict]:
        """Share the forest maps between occupancy and CNN endpoint refinement."""
        original, refined, _ = self.predict_and_refine_with_maps(gray, intervals, ignored_ranges=ignored_ranges)
        return original, refined

    def predict_and_refine_with_maps(self, gray: np.ndarray, intervals, *, ignored_ranges=()):
        """Expose same-frame endcap evidence without a second forest inference."""
        scores = self.predict_scores(gray)
        seeds = phase_probability_intervals(scores[:, 0], gray.shape[0], self.metadata["threshold"])
        return (self._finish(gray, scores, seeds, ignored_ranges),
                self._finish(gray, scores, intervals, ignored_ranges), scores[:, 1:])

    def _finish(self, gray: np.ndarray, scores: np.ndarray, seeds, ignored_ranges) -> dict:
        ignored = np.asarray(ignored_ranges, dtype=float)
        if ignored.size and (ignored.ndim != 2 or ignored.shape[1] != 2
                             or not np.isfinite(ignored).all() or np.any(ignored[:, 0] >= ignored[:, 1])):
            raise ValueError("Ordered finite ignored intervals required")
        intervals = refine_endpoint_heatmaps(seeds, scores, gray.shape[0], self.metadata["radius_fraction"], self.metadata["move_penalty"])
        local = self.metadata.get("local_correction")
        if local is not None and intervals:
            shifts = self.local_endpoint_shifts(gray)
            proposals = np.asarray(intervals, dtype=float)
            for side in (0, 1):
                proposals[:, side] += (local["strength"] * (gray.shape[0] - 1)
                                       * np.interp(proposals[:, side], np.arange(len(shifts)), shifts[:, side]))
            for index, (left, right) in enumerate(proposals):
                if not .75 * (gray.shape[0] - 1) <= right - left <= 6 * (gray.shape[0] - 1):
                    proposals[index] = intervals[index]
            intervals = bound_endpoint_proposals(intervals, proposals, gray.shape[1],
                                                 max_shift_px=.8 * local["strength"] * (gray.shape[0] - 1))
        accepted, excluded = [], []
        for pair in intervals:
            status = interval_review_status(pair, gray.shape[1], ignored_ranges)
            if status == "reviewable_candidate":
                accepted.append(list(pair))
            else:
                excluded.append(dict(interval=list(pair), reason=status))
        return dict(intervals=accepted, excluded=excluded, seed_count=len(seeds),
                    frame_status="optical_candidates" if accepted else "unresolved",
                    physical_measurement_accepted=False, control_authorized=False)

    def local_endpoint_shifts(self, gray: np.ndarray) -> np.ndarray:
        """Predict bounded residuals at native columns before candidate review."""
        local = self.metadata.get('local_correction')
        if local is None:
            raise ValueError('No trained local endpoint correction installed')
        features = endpoint_context_features(gray, local['feature_kind'])
        if local.get('architecture', 'linear') == 'context_mlp_v1':
            features = np.tanh(features @ self.arrays['local_hidden_coef'].T
                               + self.arrays['local_hidden_intercept'])
        return np.clip(features @ self.arrays['local_coef'] + self.arrays['local_intercept'], -.8, .8)
