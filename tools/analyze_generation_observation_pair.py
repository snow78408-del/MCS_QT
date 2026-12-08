"""Pair the recorded 50.51/20 generation plugs and observation spheres offline."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

from backend.vision.default_recognition import load_yolo_bundle
from backend.vision.plug_geometry import equivalent_sphere_diameter_px, plug_volume_px3
from backend.vision.rectified_measurement import precheck_wall_centering, verify_reused_walls
from backend.vision.rectified_roi import rectify_channel_frame, wall_line_quad
from tools.measure_observation_free_spheres import measure, steady_samples
from tools.offline_sprint_io import (
    ANALYSIS, DEFAULT_REGISTRY, GENERATION, OBSERVATION, ROOT, ROUTE_PROTOCOL, SCALE_FILE, digest, evenly_spaced,
    grayscale, hashes, manifest_rows, offline_models, png, read, scale, seal, write,
)
from tools.offline_sprint_vision import load_arms, overlay_intervals, route_session

OUTPUT = ANALYSIS / "observation_pair_50p51_20261205"
# Bound to this acquisition. The visible dark seams run through these endpoints.
# Historical comparison only. New blind analyses use tier1_blind_1204_unbiased.
GEN_WALL_ENDPOINTS = (((30, 195), (598, 214)), ((30, 225), (598, 243)))
FIXED_ARTIFACT_PX = (411, 213)
FIXED_ARTIFACT_X_RANGE = (398, 428)
GEN_STARTUP = {  # Historical approximate endcaps, excluded from automatic remeasurement.
    1487: [(72., 144.), (174., 252.), (270., 352.)],
    2501: [(36., 106.), (142., 219.), (235., 318.), (447., 527.)],
}


def generation_walls(shape: tuple[int, int]) -> list[dict[str, float]]:
    h, w = shape
    return [dict(x1=a / w, y1=b / h, x2=c / w, y2=d / h)
            for ((a, b), (c, d)) in GEN_WALL_ENDPOINTS]


def volume_pair(observation_diameter_px: float, length_px: float, span_px: float,
                um_per_px: float, height_um: float, *, measured_width: bool) -> dict[str, float]:
    width_um = span_px * um_per_px if measured_width else 50.
    volume = plug_volume_px3(length_px * um_per_px, height_um, width_um, correction=1.)
    sphere = math.pi / 6 * (observation_diameter_px * um_per_px) ** 3
    return dict(width_um=width_um, depth_um=height_um, generation_volume_pl=volume / 1000.,
                observation_volume_pl=sphere / 1000., correction=sphere / volume,
                uncorrected_equivalent_diameter_um=equivalent_sphere_diameter_px(length_px * um_per_px,
                                                                               height_um, width_um))


def uncertainty(obs_px: np.ndarray, gen_px: np.ndarray, span: float, calibration: tuple[float, float]) -> dict:
    rng = np.random.default_rng(20261205)
    um_per_px, scale_uncertainty = calibration
    center_obs, center_gen = float(np.median(obs_px)), float(np.median(gen_px))
    samples_obs = np.median(rng.choice(obs_px, (2000, len(obs_px))), axis=1)
    samples_gen = np.median(rng.choice(gen_px, (2000, len(gen_px))), axis=1)
    samples_scale = rng.normal(um_per_px, scale_uncertainty, 2000)
    scenarios = {}
    for measured in (False, True):
        estimates = [volume_pair(o, g, span, s, 50., measured_width=measured)["correction"]
                     for o, g, s in zip(samples_obs, samples_gen, samples_scale, strict=True)]
        scenarios["measured_width_x_50" if measured else "nominal_50_x_50"] = dict(
            estimate=volume_pair(center_obs, center_gen, span, um_per_px, 50., measured_width=measured),
            frame_bootstrap_and_shared_scale_95=np.quantile(estimates, [.025, .975]).tolist(),
            depth_sensitivity={
                str(depth): volume_pair(center_obs, center_gen, span, um_per_px, depth,
                                        measured_width=measured)["correction"] for depth in (45., 55.)
            },
        )
    return scenarios


def analyze(output: Path, *, roi: Path | None = None) -> None:
    obs, sources = measure(OBSERVATION, output, roi_override=roi)
    rows = steady_samples(GENERATION)
    paths = [GENERATION / row["image"] for row in rows]
    frames = [grayscale(path) for path in paths]
    h, w = frames[0].shape
    walls = generation_walls((h, w))
    checked = precheck_wall_centering(frames[::3], walls, auto_center=False)
    coarse = verify_reused_walls(np.median(frames, axis=0).astype(np.uint8), walls)
    span = checked["span_px"]
    quad, rw, rh = wall_line_quad(w, h, walls)
    rect = np.array([[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]], np.float32)
    to_raw = cv2.getPerspectiveTransform(rect, quad)
    to_strip = cv2.getPerspectiveTransform(quad, rect)
    mark = np.array([[x, FIXED_ARTIFACT_PX[1]] for x in FIXED_ARTIFACT_X_RANGE], np.float32)
    ignored = [tuple(cv2.perspectiveTransform(mark[None], to_strip)[0, :, 0].tolist())]
    axial_scale = float(np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / (2 * (rw - 1))
    bundle = read(DEFAULT_REGISTRY)
    if digest(Path(bundle["bundle"])) != bundle["sha256"]:
        raise ValueError("Default registry hash mismatch")
    model, model_hashes = load_yolo_bundle(Path(bundle["bundle"]), flow_direction="right_to_left")
    sources.update(hashes([*paths, DEFAULT_REGISTRY, GENERATION / "session_summary.json",
                           OBSERVATION / "session_summary.json", GENERATION / "frame_manifest.ndjson"]))
    sources.update(model_hashes)
    selected = set(evenly_spaced(list(range(len(rows))), 8))
    results = []
    um_per_px, scale_uncertainty = scale()
    for i, (raw, path, row) in enumerate(zip(frames, paths, rows, strict=True)):
        view = rectify_channel_frame(raw, walls)
        result = model.review(view, model.prepare(view, ignored_ranges=ignored))
        intervals = result["intervals"]
        lengths = [(b - a) * axial_scale for a, b in intervals]
        results.append(dict(source=str(path), source_sha256=sources[str(path)], elapsed_s=row["elapsed_s"],
                            status=result["frame_status"], lengths_px=lengths, intervals_rectified_px=intervals,
                            median_length_px=float(np.median(lengths)) if lengths else None))
        if i not in selected:
            continue
        marked = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        cv2.polylines(marked, [np.rint(quad).astype(np.int32)], True, (0, 210, 255), 1, cv2.LINE_AA)
        cv2.drawMarker(marked, FIXED_ARTIFACT_PX, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 16, 2)
        for a, b in intervals:
            pts = np.array([[[a, 0], [b, 0], [b, rh - 1], [a, rh - 1]]], np.float32)
            contour = np.rint(cv2.perspectiveTransform(pts, to_raw)[0]).astype(np.int32)
            cv2.polylines(marked, [contour], True, (0, 235, 0), 1, cv2.LINE_AA)
        png(output / "overlays" / f"overlay_gen_{i:02d}.png", marked)

    with (output / "generation_frames.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    gen_lengths = np.array([row["median_length_px"] for row in results if row["median_length_px"] is not None])
    gen = dict(frames=len(rows), nonempty_frames=len(gen_lengths), precheck=checked, coarse_check=coarse,
               span_px=span, measured_width_um=span * um_per_px, fixed_artifact_px=FIXED_ARTIFACT_PX,
               ignored_rectified_x_px=ignored, model="online_default_mpc_20261115_v15",
               axial_rectified_to_source_scale=axial_scale, wall_basis="analyst diagnostic dark seams",
               candidate_only=not checked["feedback_allowed"])
    correction = None
    if len(gen_lengths) >= 2:
        gen.update(length_px_median=float(np.median(gen_lengths)), length_px_sd=float(gen_lengths.std(ddof=1)),
                   lw_median=float(np.median(gen_lengths) / span))
        correction = uncertainty(np.asarray(obs["frame_medians_um"]) / um_per_px, gen_lengths,
                                 span, (um_per_px, scale_uncertainty))
    payload = dict(single_flow_pilot_only=True, physical_diameter_validated=False, hardware_operations=0,
                   scale_um_per_px=um_per_px, scale_uncertainty_um_per_px=scale_uncertainty, scale_file=str(SCALE_FILE),
                   observation=obs, generation=gen, correction=correction,
                   uncertainty_method="Independent frame-median bootstrap with one shared scale draw per pair. "
                   "Depth sensitivity uses 45 and 55 um. Correlation, wall-selection and phase errors remain unquantified.")
    write(output / "summary.json", payload)
    lines = ["# 50.51/20 单档配对试算", "",
             f"标尺 {um_per_px:.9f} ± {scale_uncertainty:.9f} µm/px。独立物理直径尚未验证。",
             f"观察区 {obs['frames']} 帧，拟合采纳 {obs['accepted']}/{obs['candidates']}，"
             f"中位直径 {obs['diameter_median_um']:.3f} µm，CV {obs['diameter_cv_percent']:.2f}%。",
             f"大滴筛查阈值 {obs['anomaly_threshold_um']:.3f} µm，"
             f"采纳大滴 {obs['large_accepted']}/{obs['accepted']}，候选大滴 "
             f"{obs['large_all_candidates']}/{obs['candidates']}。",
             f"生成区壁线检查 {checked['status']}，跨度 {span:.3f} px（{span * um_per_px:.3f} µm），"
             f"算法有尺寸输出 {len(gen_lengths)}/{len(rows)} 帧。固定挂壁点 {FIXED_ARTIFACT_PX}。",
             "两段背靠背采集，按帧汇总比较。物体级真值、跨档留出和壁线复核仍待验收。"]
    if correction:
        for basis, values in correction.items():
            lines.append(f"- {basis} 试算 c = {values['estimate']['correction']:.4f}，"
                         f"帧波动与共享标尺 95% 区间 {values['frame_bootstrap_and_shared_scale_95']}，"
                         f"深度敏感性 {values['depth_sensitivity']}。")
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    seal(output, code=[Path(__file__), Path(__file__).with_name("measure_observation_free_spheres.py"),
                       Path(__file__).with_name("offline_sprint_io.py"), ROOT / "backend/vision/plug_geometry.py",
                       ROOT / "backend/vision/rectified_measurement.py"], inputs=sources)


def compare_generation(output: Path, pilot: Path) -> None:
    archive = read(pilot / "summary.json")
    old, candidate, head, sources = load_arms()
    rows = steady_samples(GENERATION)
    paths = [GENERATION / row["image"] for row in rows]
    raw = [grayscale(path) for path in paths]
    h, w = raw[0].shape
    walls = archive["generation"]["precheck"]["original_walls"]
    quad, width, height = wall_line_quad(w, h, walls)
    dest = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    transform = cv2.getPerspectiveTransform(quad, dest)
    indexed = {row["sample_slot"]: GENERATION / row["image"] for row in manifest_rows(GENERATION)}
    reference_paths = [indexed[index] for index in GEN_STARTUP]
    evidence = hashes([*reference_paths, *paths])
    if {evidence[str(path)] for path in reference_paths} & {evidence[str(path)] for path in paths}:
        raise ValueError("Analyst startup original overlaps the diagnostic sample")
    references = []
    for index, intervals in GEN_STARTUP.items():
        strip = rectify_channel_frame(grayscale(indexed[index]), walls)
        x = np.asarray(intervals, np.float32)
        mid = np.interp(x, quad[:2, 0], (quad[:2, 1] + quad[[3, 2], 1]) / 2)
        ref = cv2.perspectiveTransform(np.stack((x, mid), axis=-1).astype(np.float32), transform)[:, :, 0].tolist()
        references.append((strip, ref))
        png(output / f"startup_gen_{index}.png", overlay_intervals(strip, dict(candidate_reviews=[], intervals=ref)))
    route = route_session(candidate, head, chip_id=GENERATION.name, view_references=references)
    span = archive["generation"]["span_px"]
    axial_scale = archive["generation"]["axial_rectified_to_source_scale"]
    ignored = archive["generation"]["ignored_rectified_x_px"]
    centers = {"old": [], "route1": []}
    records = []
    plotted = set(evenly_spaced(list(range(len(paths))), 8))
    for index, (raw_frame, path) in enumerate(zip(raw, paths, strict=True)):
        strip = rectify_channel_frame(raw_frame, walls)
        decisions = {"old": old.predict(strip, ignored_ranges=ignored),
                     "route1": route.predict(strip, ignored_ranges=ignored)}
        for name, result in decisions.items():
            axial = [(b - a) * axial_scale for a, b in result["intervals"]]
            if axial:
                centers[name].append(float(np.median(axial)))
        if index in plotted:
            tiles = [overlay_intervals(strip, decisions[arm]) for arm in ("old", "route1")]
            png(output / f"overlay_gen_comparison_{index:02d}.png", np.vstack(tiles))
        records.append(dict(source=str(path), source_sha256=evidence[str(path)], arms=decisions))
    um_per_px, u = scale()
    obs_px = np.asarray(archive["observation"]["frame_medians_um"]) / um_per_px
    stats = {}
    for name, values in centers.items():
        median = float(np.median(values)) if values else None
        stats[name] = dict(total_frames=len(paths), nonempty_frames=len(values), median_length_px=median,
                           median_lw=median / span if median else None,
                           correction=uncertainty(obs_px, np.asarray(values), span, (um_per_px, u))
                           if len(values) >= 2 else None)
    write(output / "summary.json", dict(single_flow_pilot_only=True, physical_diameter_validated=False,
                                        geometry=archive["generation"]["precheck"], arms=stats,
                                        startup_scope="analyst visual startup of separate objects on disjoint frames "
                                                      "with approximate endcaps; geometry clearance pending"))
    write(output / "generation_frames.json", records)
    seal(output, code=[Path(__file__), ROOT / "tools/offline_sprint_vision.py", ROOT / "tools/offline_sprint_io.py",
                       ROOT / "backend/vision/route1_recognition.py", ROOT / "backend/vision/plug_geometry.py"],
         inputs={**evidence, **sources, **hashes([SCALE_FILE, ROUTE_PROTOCOL, pilot / "manifest.json",
                                                 GENERATION / "frame_manifest.ndjson", DEFAULT_REGISTRY])})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi-override", type=Path)
    parser.add_argument("--refinement-run", action="store_true",
                        help="Seal fit refinements in a new subdirectory of the existing pilot")
    parser.add_argument("--compare-generation", action="store_true",
                        help="Compare both recognition chains on the same diagnostic generation wall lines")
    args = parser.parse_args()
    destination = OUTPUT
    if args.compare_generation:
        pilot = OUTPUT / "relief_verified"
        if not (pilot / "manifest.json").is_file():
            raise FileNotFoundError("A sealed observation fit refinement is required")
        destination = OUTPUT / "generation_route1_comparison"
    elif args.refinement_run:
        if not (OUTPUT / "manifest.json").is_file():
            raise FileNotFoundError("A sealed parent pilot is required")
        destination = OUTPUT / "relief_verified"
    destination.mkdir()
    offline_models(destination)
    if args.compare_generation:
        compare_generation(destination, pilot)
    else:
        analyze(destination, roi=args.roi_override)


if __name__ == "__main__":
    main()
