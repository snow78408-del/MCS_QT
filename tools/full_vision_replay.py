"""Resumable, frozen, offline replay of every admitted formal frame."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.completeness import CompletenessVerifier
from backend.vision.endpoint_shadow import ShadowEndpointCorrection
from backend.vision.plug_geometry import equivalent_sphere_diameter_px
from backend.vision.rectified_measurement import detect_rectified_generation_plugs
from backend.vision.rectified_roi import rectify_channel_frame, wall_line_quad
from frontend.vision_tuning_store import VisionTuningSettingsStore
from tools.precision_vision_lab import (
    ContextPhaseModel, intervals_from_probability, phase_features, refine_shadow_with_context,
)
from tools.replay_bo_measurement import detector_for


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def time_cells(times, duration: float = 300., maximum_gap: float = .1):
    """Nearest-frame time support, leaving long gaps and unobserved ends missing.

    Samples cover at most half maximum_gap on either side. This prevents one
    detection from filling a recording outage. Adjacent cells never overlap.
    """
    times = np.asarray(times, float)
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or not np.isfinite([duration, maximum_gap]).all()
            or duration <= 0 or maximum_gap <= 0 or times[0] < 0):
        raise ValueError("Invalid frame clock or support limits")
    midpoint = (times[:-1] + times[1:]) / 2
    left = np.maximum(np.r_[0., midpoint], times - maximum_gap/2)
    right = np.minimum(np.r_[midpoint, duration], times + maximum_gap/2)
    return np.clip(left, 0, duration), np.clip(right, 0, duration)


def support_in_window(left, right, start: float, end: float):
    return np.maximum(0., np.minimum(right, end) - np.maximum(left, start))


def distinct_triplet(intervals, diameters, band_um: float = 2.):
    """Three spatially separate candidates in ONE frame; no temporal identity claim."""
    pairs = np.asarray(intervals, float)
    ds = np.asarray(diameters, float)
    if len(pairs) != len(ds) or not np.isfinite(ds).all() or band_um <= 0:
        raise ValueError("Invalid repeat-band input")
    if not len(ds):
        return []
    if pairs.shape != (len(ds), 2) or not np.isfinite(pairs).all() or np.any(pairs[:, 0] >= pairs[:, 1]):
        raise ValueError("Invalid candidate intervals")
    order = np.argsort(pairs[:, 0]); pairs = pairs[order]; ds = ds[order]
    if np.any(pairs[:-1, 1] >= pairs[1:, 0]):
        raise ValueError("Spatial repeat evidence overlaps")
    ordered = np.argsort(ds)
    return [dict(indices=order[ordered[i:i+3]].tolist(),
                 low_um=float(ds[ordered[i]]), high_um=float(ds[ordered[i+2]]))
            for i in range(len(ds)-2) if ds[ordered[i+2]]-ds[ordered[i]] <= band_um]


def ridge_diagnostic(image, walls, radius: int = 8) -> dict:
    """Seeded DARK optical-ridge diagnostic; never a physical inner-wall calibration."""
    h, w = image.shape
    diagnostics = []
    for wall in walls:
        xs = np.arange(round(wall["x1"]*w)+12, round(wall["x2"]*w)-11, 4)
        expected = np.interp(xs, [wall["x1"]*w, wall["x2"]*w], [wall["y1"]*h, wall["y2"]*h])
        ys, contrasts, edges = [], [], []
        for x, y in zip(xs, expected):
            lo, hi = round(y)-radius, round(y)+radius+1
            if lo < 0 or hi > h or x < 2 or x+3 > w:
                return dict(status="unresolved", reason="search_outside_sensor")
            p = image[lo:hi, x-2:x+3].mean(axis=1)
            k = int(np.argmin(p)); offset = 0.
            if 0 < k < len(p)-1:
                curvature = p[k-1] - 2*p[k] + p[k+1]
                if curvature > 0:
                    offset = float(np.clip(.5*(p[k-1]-p[k+1])/curvature, -.5, .5))
            ys.append(lo+k+offset); edges.append(k in (0, len(p)-1))
            contrasts.append(float(np.percentile(p, 75)-p[k]))
        ys = np.asarray(ys); keep = np.asarray(contrasts) >= 5.
        if keep.sum() < .75*len(xs):
            return dict(status="unresolved", reason="insufficient_dark_ridge_contrast")
        for _ in range(4):
            slope, intercept = np.polyfit(xs[keep], ys[keep], 1)
            residual = ys-(slope*xs+intercept)
            keep = (np.abs(residual) <= 2.) & (np.asarray(contrasts) >= 5.)
            if keep.sum() < .75*len(xs):
                return dict(status="unresolved", reason="incoherent_optical_ridge")
        shifts = [(slope*wall[k]*w+intercept)-wall[y]*h for k, y in (("x1", "y1"), ("x2", "y2"))]
        diagnostics.append(dict(endpoint_shift_px=shifts, retained=int(keep.sum()), total=len(xs),
            boundary_fraction=float(np.mean(edges)), residual_p90_px=float(np.percentile(abs(residual[keep]), 90))))
    shifts = np.array([d["endpoint_shift_px"] for d in diagnostics])
    qualified = all(d["boundary_fraction"] <= .05 for d in diagnostics)
    return dict(status="diagnostic_supported" if qualified else "unresolved", walls=diagnostics,
        translation_endpoint_px=shifts.mean(axis=0).tolist(),
        width_change_endpoint_px=(shifts[1]-shifts[0]).tolist(),
        physical_inner_width_certified=False, alignment_changed=False)


def infer_batch(strips, detector, learned, shadow, verifier, threshold: float) -> list[dict]:
    widths = [image.shape[1] for image in strips]
    probability = learned.predict(np.concatenate([phase_features(image) for image in strips]))
    rows = []
    start = 0
    for image, width in zip(strips, widths):
        context = intervals_from_probability(probability[start:start+width], image.shape[0], threshold)
        start += width
        _, trace = detect_rectified_generation_plugs(image, detector=detector)
        rules = [(float(a), float(b)) for a, b, *_ in trace["selected_intervals"]]
        corrected = shadow.predict(image, rules)
        conservative = refine_shadow_with_context(corrected, context, width)
        assessed = verifier.assess(image, context)
        verified = [r["interval"] for r in assessed if r["status"] == "complete_candidate"]
        rows.append(dict(rules=rules, shadow=corrected, conservative=conservative, context=context,
                         verified=verified, completeness=assessed))
    return rows


def summarize(rows: list[dict], scale: float) -> dict:
    times = np.array([r["time_s"] for r in rows])
    left, right = time_cells(times)
    methods = {}
    for method in ("rules", "shadow", "conservative", "context", "verified"):
        diameters = [[equivalent_sphere_diameter_px((b-a)*scale, 50., 50.) for a, b in r[method]] for r in rows]
        present = np.array([bool(d) for d in diameters])
        values, weights = [], []
        for ds, dt in zip(diameters, right-left):
            values.extend(ds); weights.extend([dt/len(ds)]*len(ds) if ds else [])
        stats = dict(frame_candidates=sum(map(len, diameters)), candidate_frames=int(present.sum()),
                     candidate_time_support_s=float((right-left)[present].sum()),
                     time_coverage=float((right-left)[present].sum()/300),
                     independent_droplet_count=None, physical_generated_count=None)
        if values:
            stats["raw_candidate_extrema_um"] = [float(min(values)), float(max(values))]
        if sum(weights) > 0:
            order = np.argsort(values); x = np.asarray(values)[order]; w = np.asarray(weights)[order]
            positive = w > 0; x = x[positive]; w = w[positive]
            w /= w.sum(); mean = float(x@w)
            stats.update(conditional_mean_um=mean,
                conditional_cv_percent=float(np.sqrt(((x-mean)**2)@w)/mean*100),
                conditional_quantiles_um=np.interp([.05, .5, .95], np.cumsum(w), x).tolist())
        triplets = []
        for i, (r, ds) in enumerate(zip(rows, diameters)):
            for triple in distinct_triplet(r[method], ds):
                triplets.append(dict(frame_index=i, time_s=r["time_s"], **triple))
        stats["repeat_low"] = min(triplets, key=lambda t: t["high_um"], default=None)
        stats["repeat_high"] = max(triplets, key=lambda t: t["low_um"], default=None)
        stats["same_frame_repeat_support_frames"] = len({t["frame_index"] for t in triplets})
        windows = []
        for begin in range(0, 300, 10):
            dt = support_in_window(left, right, begin, begin+10)
            windows.append(dict(start_s=begin, candidate_time_s=float(dt[present].sum()),
                                recording_support_s=float(dt.sum())))
        stats["windows_10s"] = windows
        # These are runs of missing detector evidence, not absence of generation.
        gaps = []; current = None
        for i, value in enumerate(present):
            if value or (i and left[i] > right[i-1] + 1e-9):
                if current is not None:
                    gaps.append([float(left[current]), float(right[i-1])]); current = None
            if not value and current is None:
                current = i
        if current is not None:
            gaps.append([float(left[current]), float(right[-1])])
        stats["missing_candidate_runs_ge_1s"] = [g for g in gaps if g[1]-g[0] >= 1.]
        methods[method] = stats
    return dict(frames=len(rows), frames_after_300s=int(np.sum(times > 300.)),
        final_formal_frame_time_s=float(times[-1]), recording_support_s=float((right-left).sum()), methods=methods,
        nominal_axial_um_per_px=scale, physical_scale_certified=False, stable_generation_verified=False,
        mpc_control_range_um=None, distribution="time-weighted candidate appearance, equal bodies within each frame",
        repeat_rule="three nonoverlapping bodies in one frame within total 2um band; not certified independent generated drops")


def run(args) -> None:
    cv2.setNumThreads(1)
    stage_data = read(args.correction / "results_v1/results.json")["stages"]
    registry = args.correction.parent / "seven_flow_capture_completion.json"
    admitted = {(str(Path(r["directory"])), s["label"], int(s["q1"]), int(s["q2"]))
                for r in read(registry)["selected_completed_runs"] for s in r["stages"]
                if r["stop_verified"] and r["hardware_gaps"] == 0}
    assets = [args.model/"phase_context.pt", args.model/"frozen_model.json",
        args.previous/"frozen_endpoint_model.npz", args.previous/"frozen_tuning.json",
        args.verifier/"completeness.npz", args.verifier/"freeze.json", registry,
        args.correction/"results_v1/results.json"]
    root = Path(__file__).resolve().parents[1]
    assets += [Path(__file__), *[root/p for p in (
        "tools/precision_vision_lab.py", "tools/replay_bo_measurement.py",
        "backend/vision/completeness.py", "backend/vision/endpoint_shadow.py",
        "backend/vision/rectified_roi.py", "backend/vision/rectified_measurement.py",
        "backend/vision/detector.py", "backend/vision/plug_geometry.py")]]
    frozen = dict(schema="full-vision-replay-v1", asset_sha256={str(p):sha(p) for p in assets},
        stage_sources=[], batch_size=args.batch_size, hardware_requested=False, control_authorized=False)
    for stage in stage_data:
        q = int(stage["q1"]); cache = args.correction/f"range_repeated_20261106_v1/Q{q}"
        meta = read(cache/"cache_complete.json")
        if ((str(Path(stage["source_run"])), stage["label"], q, int(stage["q2"])) not in admitted
                or str(Path(meta["source_run"])) != str(Path(stage["source_run"]))
                or sha(Path(stage["source_run"])/"frame_manifest.ndjson") != meta["manifest_sha256"]):
            raise ValueError("Source not admitted or source manifest changed")
        frozen["stage_sources"].append(dict(q1=q,
            cache_sha256=sha(cache/"strips.npy"), frames_sha256=sha(cache/"frames.json"), **meta))
    if args.output.exists():
        if not args.resume or read(args.output/"freeze.json") != frozen:
            raise ValueError("Existing replay requires --resume and identical frozen inputs/implementation")
    else:
        args.output.mkdir(parents=True); write(args.output/"freeze.json", frozen)
    phase_freeze = read(args.model/"frozen_model.json"); verifier_freeze = read(args.verifier/"freeze.json")
    if (sha(args.model/"phase_context.pt") != phase_freeze["model_sha256"]
            or sha(args.verifier/"completeness.npz") != verifier_freeze["model_sha256"]):
        raise ValueError("Frozen model checksum mismatch")
    learned = ContextPhaseModel.load(args.model/"phase_context.pt")
    shadow = ShadowEndpointCorrection(args.previous/"frozen_endpoint_model.npz")
    verifier = CompletenessVerifier.load(args.verifier/"completeness.npz")
    config, _ = VisionTuningSettingsStore(args.previous/"frozen_tuning.json")._decode(read(args.previous/"frozen_tuning.json"))
    summaries = []; started = time.monotonic(); total = 0
    for stage, source in zip(stage_data, frozen["stage_sources"]):
        q = int(stage["q1"]); cache = args.correction/f"range_repeated_20261106_v1/Q{q}"
        frames = read(cache/"frames.json"); strips = np.load(cache/"strips.npy", mmap_mode="r", allow_pickle=False)
        if list(strips.shape) != source["shape"] or len(frames) != source["n"] or len(strips) != len(frames):
            raise ValueError("Cache dimensions changed")
        times = np.array([r["elapsed_s"] for r in frames]); time_cells(times)
        if np.max(abs(np.diff(times)-np.diff([r["host_monotonic_s"] for r in frames]))) > 1e-6:
            raise ValueError("Clock provenance changed")
        for frame in frames:
            path = Path(stage["source_run"])/frame["image"]
            if path.stat().st_size != frame["bytes"] or frame["hardware_gap_before_frame"]:
                raise ValueError("Raw source missing/size changed or hardware gap")
        directory = args.output/f"Q{q}"; directory.mkdir(exist_ok=True)
        detector = detector_for(config, "optimized_phase_diagnostic", strips.shape[1])
        rows = []
        for start in range(0, len(frames), args.batch_size):
            end = min(start+args.batch_size, len(frames)); part = directory/f"chunk_{start:06d}.json"
            if part.exists():
                chunk = read(part)
                if chunk["start"] != start or chunk["end"] != end or len(chunk["rows"]) != end-start:
                    raise ValueError("Incomplete replay checkpoint")
            else:
                predicted = infer_batch(strips[start:end], detector, learned, shadow, verifier, phase_freeze["threshold"])
                for i, row in enumerate(predicted, start):
                    row.update(frame_index=i, time_s=float(times[i]), image=frames[i]["image"],
                        hardware_frame_id=frames[i]["hardware_frame_id"], burst=frames[i]["burst"],
                        independent_droplet_count=None, physical_scale_certified=False, control_authorized=False)
                chunk = dict(start=start, end=end, rows=predicted)
                write(part, chunk)
                write(part.with_suffix(".sha.json"), dict(sha256=sha(part)))
            if sha(part) != read(part.with_suffix(".sha.json"))["sha256"]:
                raise ValueError("Replay checkpoint changed")
            rows.extend(chunk["rows"])
            write(args.output/"progress.json", dict(q1=q, stage_frames=end, stage_total=len(frames),
                all_frames=total+end, elapsed_s=time.monotonic()-started))
            if start % (args.batch_size*4) == 0:
                print(f"Q{q}: {end}/{len(frames)}, all {total+end}, elapsed {time.monotonic()-started:.1f}s", flush=True)
        quad, width, _ = wall_line_quad(720, 540, stage["geometry"]["walls"])
        ratio = (np.linalg.norm(quad[1]-quad[0])+np.linalg.norm(quad[2]-quad[3]))/2/(width-1)
        scale = float(50/stage["geometry"]["width_sensor_px"]*ratio)
        summary = summarize(rows, scale)
        summary.update(q1=q, q2=20, chunks={p.name:sha(p) for p in sorted(directory.glob("chunk_*.json")) if not p.name.endswith(".sha.json")})
        # Fixed 5-second grid, nine distinct raw images per local median. Nothing
        # is refitted to improve detection counts or broaden a diameter range.
        geometry = []
        for target in range(0, 300, 5):
            index = int(np.argmin(abs(times-target)))
            selected = sorted(set(int(np.argmin(abs(times-t))) for t in np.linspace(max(0, target-.2), min(299.99, target+.2), 9)))
            originals = []; evidence = []
            for i in selected:
                path = Path(stage["source_run"])/frames[i]["image"]
                raw = cv2.imread(str(path), 0)
                if raw is None or raw.shape != (540, 720):
                    raise ValueError("Unreadable raw reference")
                if not np.array_equal(rectify_channel_frame(raw, stage["geometry"]["walls"]), strips[i]):
                    raise ValueError("Cache differs from fresh raw rectification")
                originals.append(raw); evidence.append(dict(frame_index=i, image=str(path), sha256=sha(path)))
            geometry.append(dict(target_s=target, frame_index=index, time_s=float(times[index]),
                sources=evidence, **ridge_diagnostic(np.median(originals, axis=0), stage["geometry"]["walls"])))
        write(directory/"geometry_drift.json", geometry)
        summary["geometry_diagnostic"] = dict(samples=len(geometry), statuses=dict(Counter(g["status"] for g in geometry)),
            max_absolute_endpoint_shift_px=max((abs(v) for g in geometry if g["status"] == "diagnostic_supported" for w in g["walls"] for v in w["endpoint_shift_px"]), default=None),
            raw_images_freshly_rectified=len({e["frame_index"] for g in geometry for e in g["sources"]}),
            physical_inner_width_certified=False)
        write(directory/"summary.json", summary); summaries.append(summary); total += len(rows)
        print(f"Q{q} COMPLETE: {len(rows)} frames; verified time coverage {summary['methods']['verified']['time_coverage']:.3f}", flush=True)
    write(args.output/"results.json", dict(stages=summaries, frames=total,
        hardware_requested=False, control_authorized=False, physical_scale_certified=False,
        models_retrained=False, note="All formal frames replayed, including empty outputs. Optical-ridge support is not physical calibration; missing candidates do not prove no formation."))
    print(f"COMPLETE {total} frames in {time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("correction", "model", "previous", "verifier", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)
    arguments = parser.parse_args()
    if not 1 <= arguments.batch_size <= 512:
        parser.error("batch-size must be 1..512")
    run(arguments)
