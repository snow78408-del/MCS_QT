"""Frozen optical-consensus review for candidate-signal research, never control labels."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np

from ...vision.capsule_outline import CapsuleOutlineObserver
from ...vision.completeness import CompletenessVerifier
from ...vision.rectified_roi import rectify_channel_frame
from .models import digest
from .session_corpus import confined_path, read_json, selected_frames, sha256, committed_inputs


@dataclass(frozen=True)
class ReviewPolicy:
    sample_hz: int = 10
    window_s: int = 10
    minimum_valid_fraction: float = .8
    minimum_recording_fraction: float = .9
    minimum_geometry_fraction: float = .9
    agreement_iou: float = .65
    maximum_length_difference_fraction: float = .2
    maximum_saved_gap_s: float = .5

    def __post_init__(self) -> None:
        # The unchanged observer needs twenty preceding frames within three
        # seconds. Five Hz can never warm it up; do not lower that gate.
        if type(self.sample_hz) is not int or not 8 <= self.sample_hz <= 10 or self.window_s != 10:
            raise ValueError("fixed ten-second windows and bounded replay sampling required")
        if not all(math.isfinite(v) and 0 < v <= 1 for v in
                   (self.minimum_valid_fraction, self.minimum_recording_fraction, self.minimum_geometry_fraction,
                    self.agreement_iou, self.maximum_length_difference_fraction, self.maximum_saved_gap_s)):
            raise ValueError("finite bounded candidate review policy required")


def read_image(path: Path) -> tuple[np.ndarray | None, str]:
    data = path.read_bytes()
    import hashlib
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE), hashlib.sha256(data).hexdigest()


def consensus_intervals(first: list, second: list, policy: ReviewPolicy) -> list[dict]:
    accepted = []
    for a, b in first:
        matches = []
        for index, (c, d) in enumerate(second):
            intersection = max(0., min(b, d) - max(a, c))
            union = max(b, d) - min(a, c)
            if intersection / union >= policy.agreement_iou and abs((b - a) - (d - c)) / max(b - a, d - c) <= policy.maximum_length_difference_fraction:
                matches.append(index)
        if len(matches) != 1:
            continue
        index = matches[0]
        c, d = second[index]
        reciprocal = sum(max(0., min(y, d) - max(x, c)) / (max(y, d) - min(x, c)) >= policy.agreement_iou
                         for x, y in first)
        if reciprocal == 1:
            accepted.append(dict(interval=[float(a), float(b)], independent_interval=[float(c), float(d)],
                                 length_px=float(b - a), disagreement_px=float(abs((b - a) - (d - c)))))
    return accepted


def aggregate_windows(rows: list[dict], start: float, end: float, inputs: dict, policy: ReviewPolicy) -> list[dict]:
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        return []
    windows = []
    history = inputs["history"]
    for offset in range(math.floor((end - start) / policy.window_s)):
        left, right = start + offset * 10., start + (offset + 1) * 10.
        group = [r for r in rows if left <= r["capture_monotonic"] < right]
        good = [r for r in group if r["geometry_valid"] and r["mean_length_px"] is not None]
        geom = sum(r["geometry_valid"] for r in group)
        times = [r["capture_monotonic"] for r in group]
        coverage = min(1., len(group) / (10 * policy.sample_hz))
        maximum_gap = max([b - a for a, b in zip(times, times[1:])] + [times[0] - left, right - times[-1]] if times else [10.])
        valid_fraction = len(good) / len(group) if group else 0.
        geometry_fraction = geom / len(group) if group else 0.
        overlaps = any(tx["start"] < right and tx["end"] > left for tx in inputs["interruptions"])
        known = [h for h in history if h["at_s"] <= left]
        reasons = []
        if coverage < policy.minimum_recording_fraction or maximum_gap > policy.maximum_saved_gap_s:
            reasons.append("recording_support_incomplete")
        if geometry_fraction < policy.minimum_geometry_fraction:
            reasons.append("geometry_support_incomplete")
        if valid_fraction < policy.minimum_valid_fraction:
            reasons.append("optical_consensus_incomplete")
        if overlaps:
            reasons.append("pump_transaction_overlaps_window")
        if not known:
            reasons.append("input_setting_unknown")
        if any(row["start"] < right and row["end"] > left for row in inputs.get("excluded_intervals", [])):
            reasons.append("operator_node_quality_exclusion")
        value = float(np.mean([r["mean_length_px"] for r in good])) if good else None
        windows.append(dict(index=offset, start_monotonic=left, end_monotonic=right, end_s=(offset + 1) * 10.,
            flow=known[-1]["flow"] if known else None, mean_length_px=value,
            qualified_candidate_signal=not reasons, reasons=reasons, recording_fraction=coverage,
            maximum_saved_gap_s=maximum_gap, valid_fraction=valid_fraction, geometry_fraction=geometry_fraction,
            sample_frames=len(group), candidate_frames=len(good), available_at_monotonic=right,
            physical_size_validated=False, control_authorized=False))
    return windows


def geometry_for(session: Path, stage_geometry: list[dict], phase: str) -> tuple[list | None, dict]:
    for stage in stage_geometry:
        if Path(stage["source_run"]).resolve() == session.resolve() and stage["label"] == phase:
            return stage["geometry"]["walls"], dict(kind="new_offline_ridge_proposal", physical_inner_width_certified=False)
    path = session / "registered_geometry.json"
    if path.is_file():
        geometry = read_json(path)
        return geometry.get("walls"), dict(kind="archived_registered_wall_proposal", physical_inner_width_certified=False)
    return None, dict(kind="unavailable", physical_inner_width_certified=False)


def review_session(audit: dict, output: Path, assets: dict, policy: ReviewPolicy | None = None) -> dict:
    from tools.precision_vision_lab import ContextPhaseModel, intervals_from_probability, phase_features
    from ...vision.rectified_measurement import wall_offset_risky
    policy = policy or ReviewPolicy()
    cv2.setNumThreads(1)
    session = Path(audit["session"])
    if audit["nonmonotonic_or_duplicate_clocks"] or audit["changed_raw_sizes"]:
        raise ValueError("resolve changed raw sources or invalid capture chronology before review")
    for key in ("phase_model", "completeness_model"):
        if sha256(Path(assets[key])) != assets[key + "_sha256"]:
            raise ValueError("frozen optical research model changed")
    model = ContextPhaseModel.load(Path(assets["phase_model"]))
    verifier = CompletenessVerifier.load(Path(assets["completeness_model"]))
    context_threshold = read_json(Path(assets["phase_freeze"]))["threshold"]
    stages = read_json(Path(assets["corrected_stages"]))["stages"]
    inputs = committed_inputs(session, audit)
    frames = selected_frames(session, policy.sample_hz)
    if not frames:
        raise ValueError("session has no saved frames")
    output.mkdir(parents=True, exist_ok=False)
    observer, last_geometry, rows = CapsuleOutlineObserver(), None, []
    statuses = Counter()
    previews = []
    with (output / "frames.ndjson").open("x", encoding="utf-8") as stream:
        for fact in frames:
            stamp = fact["host_monotonic_s"]
            walls, geo = geometry_for(session, stages, fact["phase"])
            source = confined_path(session, fact["image"])
            record = dict(image=fact["image"], hardware_frame_id=fact["hardware_frame_id"], capture_monotonic=stamp,
                geometry_valid=False, mean_length_px=None, geometry_source=geo, status="missing_source_or_geometry")
            if not source.is_file() or walls is None:
                observer.reset()
            else:
                raw, hashed = read_image(source)
                record["image_sha256"] = hashed
                signature = digest(walls)
                if signature != last_geometry:
                    observer.reset()
                    last_geometry = signature
                strip = rectify_channel_frame(raw, walls)
                if strip is not None and strip.shape[0] >= 8:
                    # Optical ridge stability does not certify true inner walls.
                    # The frozen same-frame dual mechanism only admits shared
                    # moving-body candidates; all labels remain signal proxies.
                    from tools.full_vision_replay import ridge_diagnostic
                    ridge = ridge_diagnostic(raw, walls, radius=5)
                    shifts = ridge.get("translation_endpoint_px", [math.inf, math.inf])
                    widths = ridge.get("width_change_endpoint_px", [math.inf, math.inf])
                    offset_risk = ridge["status"] == "diagnostic_supported" and any(
                        wall_offset_risky(shift, strip.shape[0] - 1.) for shift in shifts)
                    valid_geo = ridge["status"] == "diagnostic_supported" and not offset_risk and max(map(abs, widths)) <= 2.
                    capsule, info = observer.observe(strip, strip.shape[0] - 1., stamp)
                    probability = model.predict(phase_features(strip))
                    context = intervals_from_probability(probability, strip.shape[0], context_threshold)
                    assessment = verifier.assess(strip, context)
                    complete = [r["interval"] for r in assessment if r["status"] == "complete_candidate"]
                    shared = consensus_intervals(complete, capsule, policy)
                    record.update(geometry_valid=valid_geo, ridge=ridge, context=context, verified=complete,
                        capsule=capsule, consensus=shared, observer=info,
                        status="geometry_offset_unresolved" if offset_risk else "consensus" if shared else "phase_unresolved",
                        mean_length_px=float(np.mean([r["length_px"] for r in shared])) if shared and valid_geo else None)
                    if len(previews) < 6 and (not previews or stamp - previews[-1][0] >= 40):
                        previews.append((stamp, strip.copy(), shared))
            statuses[record["status"]] += 1
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            rows.append(record)
    if inputs["initial_observation_start"] is None:
        windows = []
    else:
        windows = aggregate_windows(rows, inputs["initial_observation_start"], frames[-1]["host_monotonic_s"], inputs, policy)
    annotations = audit["annotations"]
    excluded = audit["explicitly_excluded_from_model_training"]
    if excluded:
        for window in windows:
            window["qualified_candidate_signal"] = False
            window["reasons"].append("operator_excluded_from_model_training")
    result = dict(schema="optical-consensus-session-v1", session=str(session), session_key=audit["session_key"],
        source_sha256=audit["source_sha256"], source_manifest_sha256=audit["source_manifest_sha256"],
        policy=asdict(policy), inputs=inputs, windows=windows, frames=len(rows), statuses=dict(statuses),
        candidate_signal_windows=sum(w["qualified_candidate_signal"] for w in windows),
        annotations=annotations, excluded_from_normal_training=excluded,
        normal_training_eligible=False, training_scope="conditional_optical_signal_only",
        measurement_domain="v5_context_capsule_consensus_axial_px", physical_measurement_validated=False,
        raw_capture_acceptance_overridden=False, control_authorized=False,
        frames_sha256=sha256(output / "frames.ndjson"))
    (output / "review.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if previews:
        panels = []
        for stamp, strip, shared in previews:
            display = cv2.cvtColor(strip, cv2.COLOR_GRAY2BGR)
            display = cv2.resize(display, (720, max(40, int(strip.shape[0] * 720 / strip.shape[1]))))
            for row in shared:
                a, b = row["interval"]
                cv2.rectangle(display, (round(a / strip.shape[1] * 720), 0), (round(b / strip.shape[1] * 720), display.shape[0] - 1), (0, 255, 0), 1)
            title = np.full((24, 720, 3), 245, np.uint8)
            cv2.putText(title, f"capture={stamp:.3f}s candidate consensus={len(shared)}; NOT endpoint ground truth", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 0, 0), 1)
            panels.append(np.vstack([title, display]))
        cv2.imwrite(str(output / "review.png"), np.vstack(panels))
    return result
