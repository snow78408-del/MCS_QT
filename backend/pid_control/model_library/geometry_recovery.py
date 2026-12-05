"""Pre-observation optical ridge proposals for offline pixel-signal recovery."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from ...vision.rectified_roi import wall_line_quad
from ...vision.rectified_measurement import precheck_wall_centering
from .corpus_review import read_image
from .session_corpus import confined_path, read_json, read_ndjson, sha256


def propose_optical_walls(
    images: list[np.ndarray], walls: list[dict], *, radius: int = 12,
    expected_span_px_range: tuple[float, float] | None = None,
) -> tuple[list | None, dict]:
    from tools.full_vision_replay import ridge_diagnostic
    if (not images or len({im.shape for im in images}) != 1 or any(im.ndim != 2 for im in images)
            or type(radius) is not int or not 1 <= radius <= 16):
        raise ValueError("fixed grayscale calibration images and bounded ridge search required")
    median = np.median(images, axis=0)
    centering = precheck_wall_centering(images, walls, radius=max(5, radius),
                                       expected_span_px_range=expected_span_px_range)
    diagnostic = ridge_diagnostic(median, walls, radius=radius)
    if diagnostic["status"] != "diagnostic_supported":
        return None, diagnostic
    corrected = copy.deepcopy(walls)
    height, width = images[0].shape
    for wall, changes in zip(corrected, diagnostic["walls"]):
        for key, shift in zip(("y1", "y2"), changes["endpoint_shift_px"]):
            wall[key] += shift / height
    geometry = wall_line_quad(width, height, corrected)
    if geometry is None or (expected_span_px_range is not None
                            and not expected_span_px_range[0] <= geometry[2] <= expected_span_px_range[1]):
        return None, dict(status="unresolved", reason="recovered_optical_width_outside_declared_range")
    if any(not 0 < line[key] < 1 for line in corrected for key in ("x1", "x2", "y1", "y2")):
        return None, dict(status="unresolved", reason="recovered_line_outside_sensor")
    after = ridge_diagnostic(median, corrected, radius=5)
    return corrected, dict(before=diagnostic, after=after, wall_centering=centering,
                           requires_operator_review=True, calibration="pre-observation temporal median optical ridges",
                           physical_inner_walls_certified=False, operator_wall_acceptance=False)


def prepare_recovery(session: Path, audit: dict, output: Path) -> dict:
    geometry_path = session / "registered_geometry.json"
    if not geometry_path.is_file():
        raise ValueError("a source wall proposal is required; no blind channel discovery")
    if audit["explicitly_excluded_from_model_training"]:
        raise ValueError("operator excluded this source from model training")
    begin = min((r["observation_started_monotonic"] for r in audit["segments"] if
                 isinstance(r.get("observation_started_monotonic"), (int, float))), default=None)
    if begin is None:
        raise ValueError("observation start unknown")
    facts = [r for r in read_ndjson(session / "frame_manifest.ndjson") if r["host_monotonic_s"] < begin
             and r.get("phase") in {"precommand", "storage_pilot"}]
    if len(facts) < 20:
        raise ValueError("twenty pre-observation source frames required")
    selected = [facts[i] for i in np.linspace(0, len(facts) - 1, 20, dtype=int)]
    images, sources = [], []
    for fact in selected:
        source = confined_path(session, fact["image"])
        image, hashed = read_image(source)
        if image is None:
            raise ValueError("missing calibration frame")
        images.append(image)
        sources.append(dict(image=str(source), sha256=hashed, capture_monotonic=fact["host_monotonic_s"]))
    original = read_json(geometry_path)
    corrected, evidence = propose_optical_walls(images, original["walls"])
    if corrected is None:
        raise ValueError("pre-observation optical ridge recovery unresolved")
    stages = [dict(source_run=str(session), label=segment["label"], geometry=dict(walls=corrected,
                   physical_inner_width_certified=False)) for segment in audit["segments"] if "label" in segment]
    output.mkdir(parents=True, exist_ok=False)
    import json
    (output / "stage_geometry.json").write_text(json.dumps(dict(stages=stages), indent=2) + "\n", encoding="utf-8")
    result = dict(schema="offline-preobservation-geometry-recovery-v1", session=str(session),
        original_geometry_sha256=sha256(geometry_path), calibration_sources=sources, evidence=evidence,
        all_calibration_precedes_observation=all(s["capture_monotonic"] < begin for s in sources),
        recovered_walls=corrected, raw_source_changed=False, control_authorized=False)
    (output / "recovery.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
