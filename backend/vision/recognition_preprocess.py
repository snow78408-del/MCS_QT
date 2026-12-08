"""Source-coordinate preserving model inputs for different camera magnifications."""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from types import MappingProxyType

import cv2
import numpy as np

from .review_coordinates import bounded_channel_view


def model_view(gray: np.ndarray, settings: dict) -> tuple[np.ndarray, np.ndarray]:
    if (gray.ndim != 2 or min(gray.shape) < 8 or not np.isfinite(gray).all()
            or set(settings)-{'channel_span_px', 'row_center', 'flip_transverse'}):
        raise ValueError('Finite channel image and explicit supported preprocessing required')
    span = settings.get('channel_span_px')
    center = settings.get('row_center', False)
    flip=settings.get('flip_transverse',False)
    if (type(center) is not bool or type(flip) is not bool
            or span is not None and (type(span) is not int or not 7 <= span <= 127)):
        raise ValueError('Bounded integer channel span and boolean row centering required')
    height, width = gray.shape
    target_height = span+1 if span is not None else height
    scale = (target_height-1)/(height-1)
    target_width = round((width-1)*scale)+1
    if not .25 <= scale <= 4 or not 8 <= target_width <= 8192:
        raise ValueError('Model normalization exceeds its bounded image budget')
    matrix = np.diag([(target_width-1)/(width-1), scale, 1.])
    image = gray if (target_height, target_width) == gray.shape else cv2.warpPerspective(
        gray, matrix, (target_width, target_height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if center:
        image = image.astype(np.float32)-np.median(image, axis=1, keepdims=True).astype(np.float32)
    if flip:
        image=np.ascontiguousarray(image[::-1])
        matrix=np.array([[1.,0.,0.],[0.,-1.,target_height-1.],[0.,0.,1.]])@matrix
    return image, matrix


def training_case(row: dict) -> dict:
    uncertainty = row.get('endpoint_uncertainty_px', 0.)
    if (isinstance(uncertainty, bool) or not isinstance(uncertainty, (int, float))
            or not math.isfinite(uncertainty) or uncertainty < 0):
        raise ValueError('Finite nonnegative endpoint annotation uncertainty required')
    path = Path(row['source'])
    raw = np.load(path, allow_pickle=False) if path.suffix.lower() == '.npy' else cv2.imread(str(path), 0)
    if raw is None:
        raise ValueError('Training original cannot be decoded')
    native, _, _ = bounded_channel_view(raw, row['walls'])
    image, matrix = model_view(native, row.get('input_preprocessing', {}))
    result = dict(row, view=image, native_view_shape=list(native.shape), native_to_model=matrix.tolist())
    if row.get('reference_coordinates', 'native_channel_view') == 'native_channel_view':
        native_ranges = {}
        for key in ('references', 'ignored_ranges', 'training_excluded_ranges', 'negative_ranges',
                    'noncomplete_ranges', 'scoring_excluded_ranges'):
            if key in row:
                native_ranges[key] = row[key]
                result[key] = [[float(a*matrix[0, 0]), float(b*matrix[0, 0])] for a,b in row[key]]
        result.update(reference_coordinates='model_input', native_ranges=native_ranges)
        if 'endpoint_uncertainty_px' in row:
            result.update(native_endpoint_uncertainty_px=uncertainty,
                endpoint_uncertainty_px=float(uncertainty*matrix[0, 0]))
    elif row.get('reference_coordinates') != 'model_input':
        raise ValueError('Explicit native or model reference coordinates required')
    return result


def reference_weight(case: dict) -> float:
    """Keep approximate assistant references below explicit user supervision."""
    return .25 if 'assistant' in str(case.get('annotation_source', '')).lower() else 1.


def endpoint_reference_weight(case: dict, approximate_weight: float = 0.) -> float:
    """Keep approximate class labels out of endpoint regression by default."""
    if not 0. <= approximate_weight <= 1.:
        raise ValueError("Approximate reference weight must be in [0, 1]")
    source = f"{case.get('annotation_source', '')} {case.get('reference_kind', '')}".lower()
    return approximate_weight if any(word in source for word in ("assistant", "approximate")) else 1.


def _scaled_result(result: dict, scale: float) -> dict:
    result = copy.deepcopy(result)
    def pairs(rows):
        return [[float(a*scale), float(b*scale)] for a,b in rows]
    for key in ('intervals', 'cnn_proposals', 'cnn_refined', 'unclosed_structure_ranges'):
        if key in result:
            result[key] = pairs(result[key])
    for key in ('candidate_reviews', 'excluded', 'selected_parameters'):
        for row in result.get(key, []):
            if 'interval' in row:
                row['interval'] = [float(v*scale) for v in row['interval']]
            for name in ('endpoint_adjustments_px',):
                if name in row:
                    row[name] = [float(v*scale) for v in row[name]]
            if 'endpoint_margin_px' in row:
                row['endpoint_margin_px'] *= scale
    for row in result.get('feedback_trace', []):
        row['selected_intervals'] = pairs(row['selected_intervals'])
    return result


class PreprocessedRecognition:
    """Keep model-scale inference internal and return native-view endpoints.

    Each observer still owns its base model's feedback generation. Native
    image identity and raw SNR remain required even if normalization removes
    an optical offset from the network input.
    """
    def __init__(self, base, settings: dict) -> None:
        model_view(np.zeros((32, 100), np.uint8), settings)
        self.base = base
        self.settings = MappingProxyType(dict(settings))

    def __getattr__(self, name):
        return getattr(self.base, name)

    @property
    def measurement_coordinates(self):
        return self.base.measurement_coordinates

    @measurement_coordinates.setter
    def measurement_coordinates(self, value):
        self.base.measurement_coordinates = value

    def new_session(self):
        return PreprocessedRecognition(self.base.new_session(), self.settings)

    def reset_feedback(self, *, keep_parameters=False):
        return self.base.reset_feedback(keep_parameters=keep_parameters)

    def prepare(self, gray: np.ndarray, *, ignored_ranges=()) -> dict:
        from .model_review import multiband_phase_evidence
        image, matrix = model_view(gray, self.settings)
        ranges = [[a*matrix[0,0], b*matrix[0,0]] for a,b in ignored_ranges]
        prepared = self.base.prepare(image, ignored_ranges=ranges)
        prepared['raw_phase_evidence'] = multiband_phase_evidence(gray, ignored_ranges)
        return dict(base_prepared=prepared, model_image=image, matrix=matrix,
                    candidates=_scaled_result(dict(candidate_reviews=prepared.get('candidates', [])),
                                               1/matrix[0,0])['candidate_reviews'],
                    feedback_parameters=prepared.get('feedback_parameters', {}),
                    native_sha256=hashlib.sha256(gray.tobytes()).hexdigest(), native_shape=list(gray.shape))

    def _check(self, gray, prepared):
        if (list(gray.shape) != prepared['native_shape']
                or hashlib.sha256(gray.tobytes()).hexdigest() != prepared['native_sha256']):
            raise ValueError('Preprocessed review requires its exact native source image')

    def review(self, gray, prepared):
        self._check(gray, prepared)
        result = self.base.review(prepared['model_image'], prepared['base_prepared'])
        result = _scaled_result(result, 1/prepared['matrix'][0,0])
        previous=result.get('input_preprocessing_chain',
                            [result['input_preprocessing']] if 'input_preprocessing' in result else [])
        result['input_preprocessing'] = dict(settings=dict(self.settings), native_shape=prepared['native_shape'],
            model_shape=list(prepared['model_image'].shape), native_to_model=prepared['matrix'].tolist(),
            native_sha256=prepared['native_sha256'], returned_coordinates='native_channel_view')
        result['input_preprocessing_chain']=[result['input_preprocessing'],*previous]
        return result

    def feedback_context_current(self, prepared):
        return self.base.feedback_context_current(prepared['base_prepared'] if prepared else None)

    def commit_feedback(self, prepared, result):
        return self.base.commit_feedback(prepared['base_prepared'],
                                          _scaled_result(result, prepared['matrix'][0,0]))

    def predict(self, gray, *, ignored_ranges=()):
        prepared = self.prepare(gray, ignored_ranges=ignored_ranges)
        result = self.review(gray, prepared)
        result['feedback_parameter_update'] = self.commit_feedback(prepared, result)
        return result
