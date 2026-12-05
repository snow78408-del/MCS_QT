"""Shared optical-result vocabulary; observing an object never authorizes control."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping


@dataclass(frozen=True)
class OpticalObject:
    interval_px: tuple[float, float]
    detection_status: str
    extent_status: str
    size_status: str
    feedback_eligible: bool = False


def observation_summary(result: Mapping) -> dict:
    """Adapt existing model dictionaries without changing their selection or sizes.

    This is the model boundary, before observer timing, geometry and control
    gates. Even an accepted optical interval is only a complete-object proposal.
    Explicit exclusions are retained; an empty output does not mean no droplets
    or occlusion. Exact source identity remains owned by the pipeline trace.
    """
    objects = []
    measured = {_pair(pair) for pair in result.get('intervals', [])}
    detected = result.get('detected_intervals', result.get('intervals', []))
    pending = {_pair(pair) for pair in result.get('size_pending_intervals', [])}
    complete = {_pair(pair) for pair in detected}
    if not measured.issubset(complete):
        raise ValueError('Every optical measurement must belong to a detected object')
    if pending & measured or not pending.issubset(complete):
        raise ValueError('Pending optical measurements must belong to unmeasured detections')
    for pair in detected:
        interval = _pair(pair)
        size = 'optical_geometry_only' if interval in measured else 'unavailable'
        objects.append(OpticalObject(interval, 'detected', 'complete_candidate', size))
    for excluded in result.get('excluded', []):
        reason = str(excluded.get('reason', 'unresolved'))
        explicit = excluded.get('extent_status')
        extent = (explicit if explicit in {'occluded', 'unbroken_filament', 'partial_in_measurement_view'} else
                  'partial_in_measurement_view' if any(word in reason for word in ('partial', 'truncat', 'boundary'))
                  else 'unresolved')
        objects.append(OpticalObject(_pair(excluded['interval']), 'excluded', extent, 'unavailable'))
    return dict(
        schema='recognition-observation-v1',
        frame_status='objects_proposed' if detected else 'unresolved',
        objects=[asdict(obj) for obj in objects],
        candidate_count=len(result['candidate_reviews']) if 'candidate_reviews' in result else None,
        model_calls=dict(result.get('model_calls', {})),
        physical_size_accepted=False,
        feedback_eligible=False,
        qualification_stage='model_output_before_observer_gates',
    )


def _pair(pair) -> tuple[float, float]:
    if len(pair) != 2:
        raise ValueError('Recognition interval requires two finite ordered endpoints')
    a, b = map(float, pair)
    if not math.isfinite(a) or not math.isfinite(b) or not a < b:
        raise ValueError('Recognition interval requires two finite ordered endpoints')
    return a, b
