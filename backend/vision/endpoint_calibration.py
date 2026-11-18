"""Source-grouped private optical calibration after complete-object detection."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .endpoint_shadow import bound_endpoint_proposals, endpoint_features
from .recognition_preprocess import model_view


def _features(gray: np.ndarray, pairs) -> np.ndarray:
    view, matrix = model_view(gray, dict(channel_span_px=31, row_center=True))
    return np.asarray([endpoint_features(view, a*matrix[0, 0], b*matrix[0, 0]) for a, b in pairs])


def _fit(x, y, groups, kind: str, ridge: float):
    # Each original has equal weight; a crowded image is not an independent
    # collection of calibration experiments.
    weights = np.array([1./np.count_nonzero(groups == g) for g in groups])
    if kind == 'bias':
        # Median of source medians prevents a crowded original from voting
        # many times while retaining resistance to individual endpoint errors.
        return np.zeros((157, 2)), np.median(
            [np.median(y[groups == g], axis=0) for g in np.unique(groups)], axis=0)
    center = np.average(x, axis=0, weights=weights)
    target = np.average(y, axis=0, weights=weights)
    xx, yy = (x-center)*np.sqrt(weights[:, None]), (y-target)*np.sqrt(weights[:, None])
    # Solve in sample space when the private calibration set is small.
    coef = xx.T@np.linalg.solve(xx@xx.T+ridge*np.eye(len(xx)), yy)
    return coef, target-center@coef


@dataclass(frozen=True)
class EndpointCalibration:
    """A bounded correction bound to one explicitly named imaging context.

    This changes neither candidate count nor phase classification. Empirical
    validation errors describe optical labels, not physical measurement truth.
    """
    coef: np.ndarray
    intercept: np.ndarray
    metadata: dict

    def __post_init__(self) -> None:
        meta = self.metadata
        hashes = meta.get('training_source_sha256', [])
        if (np.shape(self.coef) != (157, 2) or np.shape(self.intercept) != (2,)
                or not np.isfinite(self.coef).all() or not np.isfinite(self.intercept).all()
                or meta.get('schema') != 'private-endpoint-calibration-v1'
                or not isinstance(meta.get('context_id'), str) or not meta['context_id']
                or meta.get('control_authorized') is not False
                or not hashes or len(set(hashes)) != len(hashes)
                or any(not isinstance(h, str) or len(h) != 64 or any(c not in '0123456789abcdef' for c in h) for h in hashes)):
            raise ValueError('Finite private calibration and explicit source/context binding required')

    def predict(self, gray: np.ndarray, pairs, *, context_id: str) -> dict:
        if context_id != self.metadata['context_id']:
            raise ValueError('Private optical calibration belongs to a different imaging context')
        model_view(gray, dict(channel_span_px=31, row_center=True))
        original = bound_endpoint_proposals(pairs, pairs, gray.shape[1])
        if not original:
            return dict(intervals=[], reviews=[], control_authorized=False)
        shifts = np.clip(_features(gray, original)@self.coef+self.intercept, -.3, .3)*(gray.shape[0]-1)
        proposed = np.asarray(original)+shifts
        corrected = bound_endpoint_proposals(original, proposed, gray.shape[1], max_shift_px=.3*(gray.shape[0]-1))
        reviews = [dict(original=list(old), interval=list(new), proposed_shift_px=shift.tolist(),
                        applied_shift_px=(np.asarray(new)-old).tolist(),
                        bounded_fallback=not np.allclose(new, proposal),
                        validation_length_error_p90=self.metadata.get('validation_length_error_p90'))
                   for old, new, proposal, shift in zip(original, corrected, proposed, shifts)]
        return dict(intervals=[list(p) for p in corrected], reviews=reviews, control_authorized=False)

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, coef=self.coef, intercept=self.intercept,
                            metadata=json.dumps(self.metadata, allow_nan=False))

    @classmethod
    def load(cls, path: str | Path) -> EndpointCalibration:
        with np.load(path, allow_pickle=False) as arrays:
            return cls(arrays['coef'], arrays['intercept'], json.loads(str(arrays['metadata'].item())))


def fit_endpoint_calibration(cases: list[dict], *, context_id: str) -> EndpointCalibration:
    """Fit matched, explicitly reviewed pairs; choose complexity by source LOO.

    Each case supplies gray, predictions, references and source_sha256. Pairs
    must already be matched one-to-one by the caller. Unmatched detections are
    retained in the separate detection audit and do not become training labels.
    """
    xs, ys, sources = [], [], []
    originals = {}
    seen = set()
    for case in cases:
        source = case['source_sha256']
        if source in seen:
            raise ValueError('A calibration original must appear only once')
        seen.add(source)
        gray = case['gray']
        predicted, reference = case['predictions'], case['references']
        model_view(gray, dict(channel_span_px=31, row_center=True))
        if len(predicted) != len(reference) or not len(predicted):
            raise ValueError('Nonempty one-to-one calibration endpoint pairs required')
        bound_endpoint_proposals(predicted, predicted, gray.shape[1])
        bound_endpoint_proposals(reference, reference, gray.shape[1])
        if any(not 0 < a < b < gray.shape[1]-1 for a, b in reference):
            raise ValueError('Calibration references must have complete visible endpoints')
        xs.extend(_features(gray, predicted))
        ys.extend((np.asarray(reference)-predicted)/(gray.shape[0]-1))
        sources.extend([source]*len(predicted))
        originals[source] = case
    if not xs:
        raise ValueError('Reviewed private optical calibration data required')
    x, y, groups = np.asarray(xs), np.asarray(ys), np.asarray(sources)
    # A single original cannot reveal whether its apparent bias transfers.
    # Preserve the prior endpoints until a second original supports selection.
    configs = [('identity', 0.), ('bias', 0.), *[('context', v) for v in (1., 10., 100.)]]
    validations = []
    if len(seen) >= 2:
        for kind, ridge in configs:
            errors, frame_scores, folds = [], [], []
            for source in sorted(seen):
                keep = groups != source
                coef, intercept = (np.zeros((157, 2)), np.zeros(2)) if kind == 'identity' else _fit(x[keep], y[keep], groups[keep], kind, ridge)
                case = originals[source]
                pairs = np.asarray(case['predictions'], dtype=float)
                shifts = np.clip(x[~keep]@coef+intercept, -.3, .3)*(case['gray'].shape[0]-1)
                # Select using exactly the same non-overlap/boundary fallback
                # as predict, rather than an impossible unconstrained shift.
                bounded = np.asarray(bound_endpoint_proposals(
                    pairs, pairs+shifts, case['gray'].shape[1],
                    max_shift_px=.3*(case['gray'].shape[0]-1)))
                ref_length = np.diff(np.asarray(case['references']), axis=1).ravel()
                corrected_length = np.diff(bounded, axis=1).ravel()
                residual = np.log(corrected_length/ref_length)
                error = abs(corrected_length/ref_length-1)
                errors.extend(error.tolist())
                frame_scores.append(float(np.mean(error)+.25*np.percentile(error, 90)))
                folds.append(dict(source_sha256=source, log_length_residuals=residual.tolist(),
                    bounded_fallbacks=int(np.count_nonzero(np.any(abs(bounded-pairs-shifts)>1e-7, axis=1)))))
            validations.append(dict(kind=kind, ridge=ridge, score=float(np.mean(frame_scores)),
                length_error_p90=float(np.percentile(errors, 90)), folds=folds,
                log_length_error_rms=float(np.sqrt(np.mean([
                    np.mean(np.square(fold['log_length_residuals'])) for fold in folds])))))
        chosen = min(validations, key=lambda v: v['score'])
    else:
        chosen = dict(kind='identity', ridge=0., length_error_p90=None)
    coef, intercept = (np.zeros((157, 2)), np.zeros(2)) if chosen['kind'] == 'identity' else _fit(x, y, groups, chosen['kind'], chosen['ridge'])
    metadata = dict(schema='private-endpoint-calibration-v1', context_id=context_id,
                    control_authorized=False, training_source_sha256=sorted(seen),
                    calibration_objects=len(x), selected=chosen, validations=validations,
                    validation_length_error_p90=chosen['length_error_p90'],
                    validation_log_length_error_rms=chosen.get('log_length_error_rms'),
                    validation_applies_runtime_bounds=True,
                    validation_scope='leave-one-original-out' if validations else 'single-original-no-independent-validation')
    return EndpointCalibration(coef, intercept, metadata)
