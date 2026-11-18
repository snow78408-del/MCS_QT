"""Source-bound acceptance before a raw survey may advance across flow nodes."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from ..pid_control.model_library.models import digest


def survey_binding(plan: dict) -> dict:
    reference = Path(plan["geometry_reference_image"])
    return dict(
        walls=plan["reference_walls"],
        reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
        flow_direction=plan.get("flow_direction"),
        camera=plan["apparatus"]["camera_unique_id"],
        imaging={k: plan["capture_plan"].get(k) for k in ("requested_exposure_us", "requested_fps", "requested_gain")},
    )


def readiness_errors(plan: dict) -> list[str]:
    """A single raw diagnostic is allowed; multi-node capture needs actual review.

    No accepted flag from a plan can replace source files, disjoint validation
    frames, current geometry/imaging bindings or measured error/blur limits.
    This function performs no device discovery or hardware calls.
    """
    if plan.get("flow_direction") not in ("right_to_left", "left_to_right"):
        return ["Declare current flow_direction before capture"]
    stages = plan.get("identification_stages", [])
    if plan.get('capture_intent') == 'online_identification':
        config = plan.get('online_recognition', {})
        if (config.get('enabled') is not True or config.get('feedback_control_enabled') is not False
                or config.get('data_status') != 'pending_review'):
            return ['Online identification requires actual recognition and pending-review acquisition without automatic feedback']
        for name in ('channel_width_um', 'channel_depth_um'):
            value = config.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                return ['Declare positive channel width and depth for online identification']
        return []
    if len(stages) == 1 and plan.get("capture_intent") == "raw_diagnostic":
        return []
    if plan.get("capture_intent") != "measurement_survey":
        return ["Multi-node capture requires measurement_survey readiness; use one raw_diagnostic node first"]
    path = plan.get("measurement_readiness_file")
    if not path:
        return ["Source-bound measurement readiness evidence is required"]
    try:
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != plan.get("measurement_readiness_sha256"):
            raise ValueError("readiness file hash mismatch")
        evidence = json.loads(raw)
        if evidence.get("schema") != "survey-measurement-readiness-v1":
            raise ValueError("unsupported readiness schema")
        if evidence.get("binding_sha256") != digest(survey_binding(plan)):
            raise ValueError("geometry, direction or imaging binding changed")
        sources = evidence.get("source_sha256")
        if not isinstance(sources, dict) or not sources:
            raise ValueError("review source hashes required")
        for source, expected in sources.items():
            if hashlib.sha256(Path(source).read_bytes()).hexdigest() != expected:
                raise ValueError("review source changed")
        if evidence.get("model_source") not in sources or evidence.get("blur_evidence_source") not in sources:
            raise ValueError("model and blur comparison sources must be bound")
        train, test = evidence.get("training_image_sha256", []), evidence.get("validation_image_sha256", [])
        if (
            not isinstance(train, list)
            or not train
            or not isinstance(test, list)
            or len(set(test)) < 10
            or set(train) & set(test)
            or any(v not in sources.values() for v in train + test)
        ):
            raise ValueError("at least ten source-bound independent validation images required")
        if any(
            evidence.get(name) is not True
            for name in ("walls_reviewed", "droplet_phase_reviewed", "endpoints_reviewed")
        ):
            raise ValueError("wall, phase and endpoint reference review required")
        if evidence.get("motion_bound_kind") != "measured_exposure_comparison":
            raise ValueError("a theoretical flow budget does not validate motion blur")
        limits = dict(
            endpoint_p90_px=(0.0, 2.0),
            length_relative_p90=(0.0, 0.05),
            precision=(0.95, 1.0),
            recall=(0.95, 1.0),
            valid_frame_fraction=(0.9, 1.0),
            motion_blur_upper_px=(0.0, 2.0),
        )
        for name, (lo, hi) in limits.items():
            value = evidence.get("metrics", {}).get(name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not lo <= value <= hi
            ):
                raise ValueError(f"measurement acceptance failed: {name}")
        count = evidence.get("complete_reference_objects")
        if type(count) is not int or count < 20:
            raise ValueError("at least twenty complete reference objects required")
        support = evidence.get("validated_flow_points", [])
        for stage in stages:
            target = [stage["q1_ul_min"], stage["q2_ul_min"]]
            if target not in support:
                raise ValueError(f"flow point not optically validated: {target}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [f"Measurement readiness rejected: {exc}"]
    return []
