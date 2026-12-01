"""Separate learned complete-object evidence from usable optical endpoints."""
from __future__ import annotations

import math

from .endpoint_review_policy import interval_review_status


OBJECT_THRESHOLDS = ('object_phase_min', 'object_complete_min', 'size_extent_min')


def validate_object_policy(classifier, parameters: dict) -> bool:
    enabled = getattr(classifier, 'review_task', None) == 'phase_object_and_extent'
    supplied = any(name in parameters for name in OBJECT_THRESHOLDS)
    if enabled != supplied:
        raise ValueError('Three-head object review requires an explicit matching object/size policy')
    if enabled:
        for name in OBJECT_THRESHOLDS:
            value = parameters.get(name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not .5 <= value <= 1.):
                raise ValueError('Explicit object/size review thresholds must be finite and in [0.5, 1]')
    return enabled


def finish_object_review(gray, prepared: dict, candidates: list[dict], indices: list[int],
                         review: dict, config: dict, correction_names: list[str]) -> dict:
    """Keep uncertain sizes outside the legacy interval/feedback interface.

    The third learned output distinguishes a connected water tip from a full
    droplet whose proposed endpoints need more work. Neither output qualifies
    physical size or control; observer gates still own those decisions.
    """
    accepted = []
    excluded = []
    for index in indices:
        row = candidates[index]
        for score in ('phase_score', 'object_score', 'extent_score'):
            value = row.get(score)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError('Every three-head candidate requires finite phase/object/extent probabilities')
        if row['phase_score'] < config['object_phase_min']:
            row['selection_status'] = 'rejected_object_phase'
        elif row['object_score'] < config['object_complete_min']:
            row['selection_status'] = 'complete_object_not_confirmed'
        else:
            status = interval_review_status(row['interval'], gray.shape[1], prepared['ignored_ranges'])
            if status != 'reviewable_candidate':
                row['selection_status'] = status
                excluded.append(dict(interval=row['interval'], reason=status))
            else:
                accepted.append(row)
    # Prefer a model-qualified endpoint proposal for the same detected object.
    # Pending-size objects remain visible and cannot displace that measurement.
    accepted.sort(key=lambda r: (r['extent_score'] >= config['size_extent_min'],
                                  min(r['phase_score'], r['object_score']), r['yolo_confidence']), reverse=True)
    selected = []
    for row in accepted:
        if any(min(row['interval'][1], p['interval'][1]) > max(row['interval'][0], p['interval'][0])
               for p in selected):
            row['selection_status'] = 'overlaps_selected_candidate'
            continue
        row['selection_status'] = ('selected_complete_object_size_candidate'
                                   if row['extent_score'] >= config['size_extent_min']
                                   else 'selected_complete_object_size_pending')
        selected.append(row)
    selected.sort(key=lambda r: r['interval'][0])
    usable = [r['interval'] for r in selected if r['extent_score'] >= config['size_extent_min']]
    pending = [r['interval'] for r in selected if r['extent_score'] < config['size_extent_min']]
    return dict(intervals=usable, detected_intervals=[r['interval'] for r in selected],
        size_pending_intervals=pending, candidate_reviews=candidates, excluded=excluded,
        model_calls=dict(prepared['model_calls'], dino_candidates=len(indices),
                         dino_encoder_crops=review['encoder_crops'], dino_skipped_candidates=len(candidates)-len(indices)),
        models_executed=['yolo26n', 'native_context_cnn'] + correction_names
                        + (['dinov2_phase_object_extent_head'] if indices else []),
        interval_source='complete_object_with_reviewed_extent', measurement_source='async_yolo_cnn_endpoint_dino',
        decision_policy=dict(config), frame_status=('complete_objects_size_pending' if selected and not usable
                                                   else 'reviewed_optical_candidates' if selected
                                                   else 'model_review_unresolved'),
        physical_measurement_accepted=False, control_authorized=False)
