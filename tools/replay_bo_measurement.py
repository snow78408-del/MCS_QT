"""Read-only raw-image measurement/BO qualification audit; never runs a search on fabricated flows."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.optimization import BayesianOptimizationConfig, OptimizationObservation, SafeBayesianOptimizer
from backend.orchestrator.service import OrchestratorService
from backend.vision.config import DebugConfig, DetectorConfig
from backend.vision.detector import DropletDetector
from backend.vision.plug_geometry import PlugGeometry
from backend.vision.rectified_measurement import detect_rectified_generation_plugs
from backend.vision.rectified_roi import rectify_channel_frame, wall_line_quad
from frontend.vision_tuning_store import VisionTuningSettingsStore


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def match_intervals(predicted, truth) -> dict:
    cost = np.ones((len(truth), len(predicted)))
    for i, (a, b) in enumerate(truth):
        for j, (c, d) in enumerate(predicted):
            cost[i, j] = 1 - max(0., min(b, d) - max(a, c)) / max(1., max(b, d) - min(a, c))
    matched = []
    if cost.size:
        ii, jj = linear_sum_assignment(cost)
        matched = [(int(i), int(j)) for i, j in zip(ii, jj) if cost[i, j] <= .5]
    return dict(tp=len(matched), fp=len(predicted) - len(matched), fn=len(truth) - len(matched),
                length_errors_px=[abs((predicted[j][1] - predicted[j][0]) - (truth[i][1] - truth[i][0]))
                                  for i, j in matched])


def build_period(frames: list[dict], q1: float, q2: float) -> OptimizationObservation:
    diameters = [d for f in frames for d in f["diameters_um_estimate"]]
    raw = sum(f["raw_candidates"] for f in frames)
    mean = float(np.mean(diameters)) if diameters else None
    cv = float(np.std(diameters) / mean * 100) if mean and diameters else None
    # Empty sampled frames mean unavailable measurement, NOT proven no formation.
    valid = len(frames) == 10 and all(f["diameters_um_estimate"] for f in frames)
    return OptimizationObservation(
        candidate_id=1, q1=q1, q2=q2, diameter_um=mean, frequency_hz=None,
        diameter_cv_percent=cv, valid_droplets=len(diameters),
        invalid_fraction=max(0., (raw - len(diameters)) / raw) if raw else 1.,
        measurement_valid=valid, invalid_reason="" if valid else "missing sampled measurement",
    )


def qualify_periods(periods: list[OptimizationObservation], target: float) -> dict:
    cfg = BayesianOptimizationConfig(
        target_diameter_um=target, q1_min=20., q1_max=200., q2_min=5., q2_max=25.,
        measured_response_delay_ms=1., settling_time_ms=1.,
        response_delay_source="offline_fixture_NOT_physical_evidence",
    )
    optimizer = SafeBayesianOptimizer(cfg)
    windows = []
    streak = longest = 0
    for start in range(0, len(periods) - 2, 3):
        chunk = periods[start:start + 3]
        assert len({(p.q1, p.q2) for p in chunk}) == 1
        aggregated = OrchestratorService._aggregate_optimization_window(1, chunk)
        reason = optimizer.target_rejection_reason(aggregated)
        streak = 0 if reason else streak + 1
        longest = max(longest, streak)
        windows.append(dict(start_period=start, reason=reason, observation=asdict(aggregated)))
    return dict(target_um=target, longest_passing_window_streak=longest,
                diagnostic_point_qualification=longest >= cfg.confirmation_count,
                windows=windows, actual_bo_search_executed=False,
                calibrated_control_qualification=False)


def detector_for(config: DetectorConfig, mode: str, height: int) -> DropletDetector:
    cfg = replace(config)
    if mode != "saved_config_diagnostic":
        cfg.generation_phase_mode = "transverse_bounded"
        cfg.generation_phase_support_fraction = .12
        cfg.generation_phase_intensity_scale = 1.
        cfg.generation_phase_polarity = "inverted"
    if mode == "optimized_phase_diagnostic":
        cfg.generation_phase_support_fraction = .16
        cfg.generation_phase_intensity_scale = 3.
    detector = DropletDetector(cfg, DebugConfig())
    detector.declare_pixel_cross_section(height - 1, reason="offline_pixel_diagnostic_no_scale_authority")
    return detector


def measure(strip, detector, mode, source, wall_width) -> dict:
    image = strip
    result, trace = detect_rectified_generation_plugs(image, detector=detector)
    selected = list(trace.get("selected_intervals", []))
    intervals = [(float(a), float(b)) for a, b, *_ in selected]
    quad, width, _ = wall_line_quad(720, 540, source["walls"])
    ratio = float((np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2 / (width - 1))
    ds = []
    for i, (a, b) in enumerate(intervals):
        if i < len(result.diameter_valid) and not result.diameter_valid[i]:
            continue
        geo = PlugGeometry((b - a) * ratio, wall_width, 50 / wall_width, height_px=wall_width, correction=1.)
        ds.append(float(geo.equivalent_diameter_um))
    return dict(intervals=intervals, diameters_um_estimate=ds, raw_candidates=len(intervals),
                physical_scale_validated=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("review", "geometry", "capture-summary", "tuning", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to overwrite an existing audit")
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True)
    payload = read(args.tuning)
    config, _ = VisionTuningSettingsStore(args.tuning)._decode(payload)
    write(args.output / "saved_detector_config.json", asdict(config))
    sources, answers = read(args.review / "merged_sources.json"), read(args.review / "merged_answers.json")
    assert [s["id"] for s in sources] == [a["id"] for a in answers]
    stages = read(args.geometry)["stages"]
    geometry = {int(s["q1"]): s["geometry"] for s in stages}
    modes = ["saved_config_diagnostic", "reviewed_phase_diagnostic", "optimized_phase_diagnostic"]
    before = {str(p): sha(p) for p in [args.tuning, args.geometry, args.capture_summary,
                                     args.review / "merged_sources.json", args.review / "merged_answers.json"]}
    for p in (Path(__file__), Path(__file__).resolve().parents[1] / "backend/optimization/optimizer.py",
              Path(__file__).resolve().parents[1] / "backend/orchestrator/service.py"):
        before[str(p)] = sha(p)
    reviewed = []
    for source, answer in zip(sources, answers):
        path = Path(source["image"])
        assert sha(path) == source["image_sha256"]
        strip = rectify_channel_frame(cv2.imread(str(path), 0), source["walls"])
        for mode in modes:
            detector = detector_for(config, mode, strip.shape[0])
            measurement = measure(strip, detector, mode, source, geometry[int(source["q1"])]["width_sensor_px"])
            truth = [o["interval"] for o in answer["objects"] if o["kind"] == "complete"]
            row = dict(id=source["id"], q1=source["q1"], mode=mode,
                       status=answer["frame_status"], note=answer.get("note", ""), source_sha256=source["image_sha256"],
                       measurement=measurement, truth=truth)
            if answer["frame_status"] != "uncertain":
                row["matching"] = match_intervals(measurement["intervals"], truth)
            reviewed.append(row)
    write(args.output / "reviewed_frames.json", reviewed)
    frame_rows, replay = [], []
    for run in read(args.capture_summary)["selected_completed_runs"]:
        root = Path(run["directory"])
        manifest = root / "frame_manifest.ndjson"
        before[str(manifest)] = sha(manifest)
        manifest_rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
        for stage in run["stages"]:
            q1, q2, label = float(stage["q1"]), float(stage["q2"]), stage["label"]
            by_second = {}
            for row in manifest_rows:
                if row["phase"] == label and 0 <= row["elapsed_s"] < 300:
                    by_second.setdefault(int(row["elapsed_s"]), row)
            source = dict(walls=geometry[int(q1)]["walls"])
            detectors = {}
            samples = {mode: {} for mode in modes}
            for second, row in sorted(by_second.items()):
                path = root / row["image"]
                original = path.read_bytes()
                strip = rectify_channel_frame(cv2.imdecode(np.frombuffer(original, np.uint8), 0), source["walls"])
                for mode in modes:
                    if mode not in detectors:
                        detectors[mode] = detector_for(config, mode, strip.shape[0])
                    measured = measure(strip, detectors[mode], mode, source, geometry[int(q1)]["width_sensor_px"])
                    samples[mode][second] = measured
                    frame_rows.append(dict(q1=q1, q2=q2, second=second, mode=mode,
                        time_s=row["elapsed_s"], source_image=str(path), source_sha256=hashlib.sha256(original).hexdigest(), **measured))
            for mode in modes:
                periods = []
                for start in range(0, 300, 10):
                    fs = [samples[mode][s] for s in range(start, start + 10) if s in samples[mode]]
                    periods.append(build_period(fs, q1, q2))
                replay.append(dict(q1=q1, q2=q2, mode=mode, sampled_frames=len(samples[mode]),
                    evaluations=[qualify_periods(periods, target) for target in [65., 70., 72., 75., 78., 82., 85., 90.]]))
            print(f'{label}: {len(by_second)} original images, both diagnostics replayed', flush=True)
    with (args.output / "sampled_frames.ndjson").open("w", encoding="utf-8") as f:
        for row in frame_rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write(args.output / "temporal_qualification.json", replay)
    summary = []
    for mode in modes:
        labeled = [r for r in reviewed if r["mode"] == mode and "matching" in r]
        errors = [v for r in labeled for v in r["matching"]["length_errors_px"]]
        negatives = [r for r in labeled if r["status"] == "no_complete"]
        summary.append(dict(mode=mode, **{k: sum(r["matching"][k] for r in labeled) for k in ["tp", "fp", "fn"]},
            negative_frames=len(negatives), negative_frames_with_candidates=sum(bool(r["measurement"]["intervals"]) for r in negatives),
            p95_length_error_px=float(np.percentile(errors, 95)) if errors else None,
            diagnostic_passing_points=[dict(q1=r["q1"], target_um=e["target_um"]) for r in replay if r["mode"] == mode
                                       for e in r["evaluations"] if e["diagnostic_point_qualification"]]))
    assert all(sha(Path(p)) == h for p, h in before.items())
    write(args.output / "summary.json", dict(modes=summary, reviewed_unique_images=len(sources),
        uncertain_images=sum(a["frame_status"] == "uncertain" for a in answers),
        temporally_sampled_unique_images=len(frame_rows) // len(modes), hardware_requested=False,
        production_vision_config_modified=False, physical_scale_qualification=False,
        development_labels_not_independent_test=True, actual_bo_search_executed=False,
        immutable_inputs_sha256=before,
        limits="First saved frame per second over each 300s stage, not every raw image. Diagnostic fixed-wall pixel detection via production rectified entry, conditional 50x50 unit estimates only. Ten sampled seconds form a proxy period, not exact deployed capture scheduler. No known truth between sparse reviewed frames; no counterfactual flow updates, no passed clinical/physical scale gate."))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
