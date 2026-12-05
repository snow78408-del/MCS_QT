"""Estimate conditional exposure travel from frozen generation and free-sphere originals."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from backend.vision.plug_geometry import (
    equivalent_sphere_diameter_px, motion_blur_compensated_plug_length_um, motion_blur_length_um, plug_volume_px3,
)
from backend.vision.rectified_roi import rectify_channel_frame
from backend.vision.default_recognition import load_yolo_bundle
from tools.offline_sprint_io import (
    ANALYSIS, DEFAULT_REGISTRY, GENERATION, ROOT, SCALE_FILE, digest, evenly_spaced, grayscale, hashes,
    offline_models, png, read, scale, seal, write,
)

PAIR = ANALYSIS / "observation_pair_50p51_20261205"
OBS_FIT = PAIR / "relief_verified/summary.json"
GEN_FRAMES = PAIR / "generation_route1_comparison/generation_frames.json"
REPLAY = ANALYSIS / "vision_1204_route1_audit_20261205/frames.json"
OUTPUT = ANALYSIS / "motion_blur_metrology_20261205"
WIDTH_UM = HEIGHT_UM = 50.
PL_PER_UL = 1e6


def candidate_relief_centers(view: np.ndarray, intervals: list[list[float]]) -> list[float | None]:
    """Locate a repeatable optical landmark within each proposed interval."""
    height, width = view.shape
    lower = view[round(.53 * height):round(.84 * height)].mean(axis=0)
    upper = view[round(.16 * height):round(.47 * height)].mean(axis=0)
    signal = gaussian_filter1d(lower - upper, 2.)
    residual = signal - gaussian_filter1d(signal, max(3., height * .65))
    centers = []
    for a, b in intervals:
        lo = max(1, int(np.ceil(a + .18 * (b - a))))
        hi = min(width - 2, int(np.floor(b - .18 * (b - a))))
        peak = lo + int(np.argmax(residual[lo:hi + 1])) if hi > lo else lo
        if not lo < peak < hi or residual[peak] < 1.:
            centers.append(None)
            continue
        left, middle, right = residual[peak - 1:peak + 2]
        curvature = left - 2 * middle + right
        refinement = .5 * (left - right) / curvature if curvature < -1e-6 else 0.
        centers.append(float(peak + np.clip(refinement, -.5, .5)))
    return centers


def verified_intervals(review: dict, width: int) -> tuple[list, list]:
    """Use explicit completed source review and independently confirmed adjacency."""
    if review["review_status"] != "complete" or not str(review.get("reviewer") or "").strip():
        raise ValueError("A completed phase and endpoint review is required")
    objects = review["objects"]
    intervals = []
    previous = 0.
    for obj in objects:
        a, b = map(float, obj["interval_px"])
        if obj["phase"] != "complete_independent_droplet" or not previous < a < b < width - 1:
            raise ValueError("Reviewed intervals must be ordered, separate, complete independent droplets")
        intervals.append([a, b])
        previous = b
    pairs = [tuple(entry) for entry in review["confirmed_adjacent_pairs"]]
    if len(pairs) != len(set(pairs)) or any(
        type(i) is not int or type(j) is not int or not 0 <= i < j < len(intervals) or j != i + 1 for i, j in pairs
    ):
        raise ValueError("Confirmed adjacency must reference distinct neighboring reviewed droplets")
    return intervals, pairs


def film_scenarios(length: float, q_total: float, exposure_s: float, volume_pl: float, slip: float) -> dict:
    scenarios = {}
    for name, factor in (("no_blur", 0.), ("mean_velocity", 1.), ("pitch_continuity", slip)):
        effective = motion_blur_compensated_plug_length_um(length, q_total, WIDTH_UM, HEIGHT_UM, exposure_s, factor)
        volume_uncorrected = plug_volume_px3(effective, HEIGHT_UM, WIDTH_UM) / 1000.
        scenarios[name] = dict(velocity_factor=factor,
                               travel_um=motion_blur_length_um(q_total, WIDTH_UM, HEIGHT_UM, exposure_s, factor),
                               inferred_instantaneous_length_um=effective, film_area_factor=volume_pl / volume_uncorrected,
                               unscaled_plug_volume_pl=volume_uncorrected)
    return scenarios


def range_case(row: dict, exposure_s: float, um_per_px: float, factors: dict, arm: str) -> dict:
    medians = []
    for frame in row["frames"]:
        intervals = frame[arm]["intervals"]
        if intervals:
            medians.append(float(np.median([(b - a) * um_per_px for a, b in intervals])))
    q1, q2 = row["readback"]
    result = dict(q1=q1, q2=q2, expected_frames=len(row["frames"]), submitted_frames=len(medians),
                  geometry_status=row["geometry"]["status"], phase=row["phase"])
    if not medians:
        return dict(result, apparent_length_um=None, diameters_um=None)
    length = float(np.median(medians))
    diameters = {}
    for name, factor in factors.items():
        instant = motion_blur_compensated_plug_length_um(length, q1 + q2, WIDTH_UM, HEIGHT_UM, exposure_s,
                                                         factor["velocity_factor"])
        c = factor["film_area_factor"]
        diameters[name] = equivalent_sphere_diameter_px(instant, HEIGHT_UM, WIDTH_UM, correction=c)
    diameters["uncorrected_apparent"] = equivalent_sphere_diameter_px(length, HEIGHT_UM, WIDTH_UM)
    return dict(result, apparent_length_um=length, diameters_um=diameters)


def source_review_bundle(output: Path) -> None:
    previous = OUTPUT / "summary.json"
    pilot = read(OBS_FIT)
    walls = pilot["generation"]["precheck"]["original_walls"]
    review_images = output / "unmarked_views"
    review_images.mkdir()
    manifest = []
    inputs = hashes([GEN_FRAMES, OBS_FIT, SCALE_FILE])
    for index, row in enumerate(read(GEN_FRAMES)):
        path = Path(row["source"])
        sha = digest(path)
        if sha != row["source_sha256"]:
            raise ValueError(f"Unexpected raw frame hash at {path}")
        inputs[str(path)] = sha
        view = rectify_channel_frame(grayscale(path), walls)
        path_out = review_images / f"phase_{index:02d}.png"
        png(path_out, view)
        manifest.append(dict(source=str(path), source_sha256=sha, rectified_view=str(path_out),
                             rectified_view_sha256=digest(path_out), review_status="pending", reviewer=None,
                             rectified_gray_sha256=sha256(view.tobytes()).hexdigest(),
                             objects=[], confirmed_adjacent_pairs=[], uncertainty_note=None))
    flagged = manifest[26]
    write(output / "independent_phase_review_template.json",
          dict(schema="generation-pitch-phase-review-v1", frames=manifest,
               interval_coordinates="Rectified original grayscale axial x pixels. Provide only visibly independent "
                                    "complete droplets, and explicitly mark neighbor pairs with no unknown object between."))
    if previous.is_file():
        inputs.update(hashes([previous, OUTPUT / "pitch_frames.json", OUTPUT / "manifest.json"]))
    receipt = GENERATION / "session_summary.json"
    metadata = read(receipt)
    q1, q2 = [float(metadata["pump_setpoints_ul_min"][k]) for k in ("q1", "q2")]
    exposure_s = metadata["camera_features_readback"]["ExposureTime"] * 1e-6
    bulk = motion_blur_length_um(q1 + q2, WIDTH_UM, HEIGHT_UM, 1.)
    sensitivity = []
    for tag in (30, 40, 50, 60, 70):
        sensitivity.append(dict(nominal_flow_ul_min=[tag, 20],
                                bulk_travel_um=motion_blur_length_um(tag + 20, WIDTH_UM, HEIGHT_UM, exposure_s)))
    result = dict(hardware_operations=0, single_flow_calibration_only=True, physical_diameter_validated=False,
                  multi_flow_and_exposure_ablation_required=True,
                  disposition="phase_review_required", evaluated_frames=len(manifest),
                  independently_confirmed_pitch_pairs=0, pitch_um=None, slip_factor=None, film_area_factor=None,
                  physical_diameter_span_um=None, bulk_velocity_mm_s=bulk / 1000.,
                  bulk_travel_um=bulk * exposure_s, exposure_us=exposure_s * 1e6, metrology_flow_ul_min=[q1, q2],
                  kinematic_sensitivity=sensitivity, example_phase_review_source=flagged["source"],
                  example_phase_review_sha256=flagged["source_sha256"],
                  withdrawn_prior_metrics=["pitch", "continuity_velocity_mm_s", "slip_factor", "film_area_factor",
                                           "generation_apparent_length_as_true_drop_length", "flow_sensitivity"],
                  source_review="The pitch overlay measures spacing between internal optical landmarks. "
                                "All candidates need separate original-image phase and endpoint review.")
    write(output / "summary.json", result)
    lines = ["# 生成区液滴相位复核", "",
             "示例叠图对应源帧为 generation_02240_hw00036191.png。横线是候选标志之间的轴向节距。",
             "原分析把候选框内的轴向亮暗峰当作滴中心。该证据不能确认上下游油隙和完整两端。",
             "候选节距、滑移、油膜系数及跨流量直径均按模型试算列示，等待独立相位审核。",
             f"同档体积流量和 50×50 µm 截面给出平均流速 {bulk / 1000.:.3f} mm/s。"
             f"平均流速下 80 µs 位移为 {bulk * exposure_s:.3f} µm。",
             "这两个数值来自流量、几何和曝光设置。生成区对象身份、实际滴速和拖影量仍待确认。",
             "已输出 60 张无预测框的原灰度扶正视图与空白逐帧模板。",
             "后续物理解耦需同片 20 µs 与 80 µs 以及 3–4 档独立生成区和观察区配对。"]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    seal(output, code=[Path(__file__), ROOT / "tools/offline_sprint_io.py", ROOT / "backend/vision/plug_geometry.py"],
         inputs={**inputs, **hashes([receipt])})


def candidate_diagnostics(output: Path) -> None:
    pilot = OUTPUT / "summary.json"
    marks = OUTPUT / "pitch_frames.json"
    receipt = OUTPUT / "manifest.json"
    source_review = OUTPUT / "phase_review_required/manifest.json"
    frozen = read(receipt)["outputs"]
    for path in (pilot, marks):
        if digest(path) != frozen[path.name]:
            raise ValueError(f"Frozen diagnostic receipt changed: {path}")
    summary = read(pilot)
    example = read(marks)[26]
    path = Path(example["source"])
    if digest(path) != example["source_sha256"]:
        raise ValueError("Original for displayed frame changed")
    walls = read(OBS_FIT)["generation"]["precheck"]["original_walls"]
    view = rectify_channel_frame(grayscale(path), walls)
    strip = cv2.resize(cv2.cvtColor(view, cv2.COLOR_GRAY2BGR), None, fx=2, fy=3)
    strip = cv2.copyMakeBorder(strip, 31, 28, 0, 0, cv2.BORDER_CONSTANT)
    for (left, right), center in zip(example["intervals_px"], example["landmarks_px"], strict=True):
        cv2.rectangle(strip, (round(2 * left), 34), (round(2 * right), strip.shape[0] - 32), (255, 197, 90), 1)
        cv2.line(strip, (round(2 * center), 31), (round(2 * center), strip.shape[0] - 29), (90, 226, 75), 1)
    for row in example["adjacent_pairs"]:
        a, b = (round(2 * example["landmarks_px"][row[key]]) for key in ("start", "end"))
        color = (0, 220, 245) if row["accepted"] else (70, 95, 245)
        cv2.line(strip, (a, 21), (b, 21), color, 1)
        cv2.putText(strip, f"{row['distance_px']:.1f} px", (a + 4, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
    cv2.putText(strip, "Boxes: endpoint candidates   |   Green: optical landmarks   |   Red: spacing excluded",
                (6, strip.shape[0] - 9), cv2.FONT_HERSHEY_SIMPLEX, .42, (235, 235, 235), 1, cv2.LINE_AA)
    png(output / "pitch_vs_axial_length.png", strip)
    summary.update(disposition="conditional_candidate_pitch_pending_independent_validation",
                   user_clarification="The user clarified that the marked horizontal spans are inter-object spacing. "
                                      "The earlier comment should not be recorded as an operator phase rejection.",
                   supersedes_phase_rejection_interpretation=str(source_review),
                   phase_reference_reviewed_pairs=0, example=example,
                   inference="Slip and film factors are reconstructed under the phase, bulk flow, volume and "
                             "exposure-travel assumptions. Absolute size qualification remains pending.")
    write(output / "summary.json", summary)
    report = [
        "# 候选节距图口径与条件计算", "",
        "用户澄清，所看横线是候选之间的间距。此前的留言不能作为液相拒绝标签。",
        "示例中绿线为每个候选内的光学标志，蓝框为表观轴长候选范围。"
        "黄色 101.2 和 99.7 px 是进入统计的相邻间距，红色 204.6 px 为剔除跨度。",
        f"候选节距统计保留 {summary['pitch']['accepted']}/{summary['pitch']['all_adjacent_slots']} 个跨度，"
        f"中位 {summary['pitch']['median_um']:.3f} µm，独立确认的滴对为 0。",
        f"按守恒和曝光位移模型的估计滑移比为 {summary['slip_factor']:.3f}。"
        "节距、滑移比、瞬时长度、油膜面积系数与跨档直径跨度均是条件试算。",
        "同片 20 µs 与 80 µs、另 3–4 档的观察区配对、独立相位和端点证据仍待补齐。", "",
    ]
    (output / "report.md").write_text("\n".join(report), encoding="utf-8")
    seal(output, code=[Path(__file__), ROOT / "backend/vision/plug_geometry.py"],
         inputs=hashes([pilot, marks, receipt, OBS_FIT, path, source_review]))


def audit_missed_middle_drop(output: Path) -> None:
    """Reproduce the operator-confirmed missed object behind the long span."""
    pilot = read(OBS_FIT)["generation"]
    walls = pilot["precheck"]["original_walls"]
    mask = pilot["ignored_rectified_x_px"]
    previous = OUTPUT / "pitch_frames.json"
    example = read(previous)[26]
    source = Path(example["source"])
    if digest(source) != example["source_sha256"]:
        raise ValueError("The operator-reviewed source has changed")
    archived = read(GEN_FRAMES)
    case = archived[26]
    if case["source_sha256"] != example["source_sha256"]:
        raise ValueError("Figure and recognition audit refer to different originals")
    original = grayscale(source)
    view = rectify_channel_frame(original, walls)
    longer, = [pair for pair in example["adjacent_pairs"] if not pair["accepted"]]
    left, right = [example["landmarks_px"][longer[key]] for key in ("start", "end")]
    excluded, = [row for row in case["arms"]["old"]["candidate_reviews"]
                 if row.get("selection_status") == "explicit_uncertain_or_occluded_region"
                 and ["yolo", "raw"] in row["origins"] and left < np.mean(row["interval"]) < right]
    matched_route1, = [row for row in case["arms"]["route1"]["candidate_reviews"]
                       if row["interval"] == excluded["interval"]]
    center, = candidate_relief_centers(view, [excluded["interval"]])
    values = [(center - left) * pilot["axial_rectified_to_source_scale"],
              (right - center) * pilot["axial_rectified_to_source_scale"]] if center is not None else []
    factor, _ = scale()
    offline_models(output)
    registry = read(DEFAULT_REGISTRY)
    bundle = Path(registry["bundle"])
    if digest(bundle) != registry["sha256"]:
        raise ValueError("Frozen legacy recognition bundle changed")
    model, inputs = load_yolo_bundle(bundle, flow_direction="right_to_left")
    with_mask = model.new_session().predict(view, ignored_ranges=mask)
    shadow = model.new_session().predict(view)
    span = np.asarray(excluded["interval"])
    reappeared = any(np.allclose(span, interval, atol=1e-3, rtol=0.) for interval in shadow["intervals"])
    original_mask_censors = any(np.allclose(span, interval, atol=1e-3, rtol=0.) for interval in with_mask["intervals"])
    blocked_frames = sum(any("explicit_occluded_region" in obj.get("triggers", [])
                             for obj in row["arms"]["route1"]["candidate_reviews"]) for row in archived)
    image = cv2.resize(cv2.cvtColor(view, cv2.COLOR_GRAY2BGR), None, fx=2, fy=3)
    image = cv2.copyMakeBorder(image, 30, 30, 0, 0, cv2.BORDER_CONSTANT)
    a, b = (round(2 * x) for x in excluded["interval"])
    cv2.rectangle(image, (a, 31), (b, image.shape[0] - 31), (20, 202, 245), 1)
    for a, b in mask:
        cv2.line(image, (round(2 * a), image.shape[0] - 26), (round(2 * b), image.shape[0] - 26), (85, 85, 245), 3)
    for x in (left, center, right):
        if x is not None:
            px = round(2 * x)
            cv2.line(image, (px, 26), (px, image.shape[0] - 30), (93, 224, 67), 1)
    if center is not None:
        for a, b, distance in ((left, center, values[0]), (center, right, values[1])):
            cv2.line(image, (round(2 * a), 19), (round(2 * b), 19), (50, 213, 248), 1)
            cv2.putText(image, f"{distance:.1f} px", (round(2 * a) + 5, 14), cv2.FONT_HERSHEY_SIMPLEX,
                        .45, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(image, "Yellow: operator-confirmed omitted droplet   |   Red segment: wall-artifact mask",
                (6, image.shape[0] - 7), cv2.FONT_HERSHEY_SIMPLEX, .4, (235, 235, 235), 1, cv2.LINE_AA)
    png(output / "omitted_droplet_review.png", image)
    write(output / "summary.json", dict(hardware_operations=0, phase_confirmed_by="operator follow-up",
                                        source=str(source), source_sha256=example["source_sha256"],
                                        prior_excluded_distance_px=longer["distance_px"], ignored_strip_x_px=mask,
                                        old_candidate=excluded, route1_candidate=matched_route1,
                                        relit_center_rectified_px=center, local_split_pitch_px=values,
                                        local_split_pitch_um=[x * factor for x in values],
                                        legacy_shadow_restored_candidate=reappeared,
                                        legacy_with_mask_submitted_candidate=original_mask_censors,
                                        mask_held_route1_frames=blocked_frames, archived_frames=len(archived),
                                        recommended_for_global_pitch="Audit masks and annotate all omitted candidates "
                                                                     "before changing the global denominator.",
                                        shadow_with_mask=with_mask, shadow_without_mask=shadow,
                                        physical_diameter_validated=False))
    seal(output, code=[Path(__file__), ROOT / "backend/vision/yolo_recognition.py",
                       ROOT / "backend/vision/endpoint_review_policy.py"], inputs={
        **inputs, **hashes([source, OBS_FIT, SCALE_FILE, previous, GEN_FRAMES, DEFAULT_REGISTRY]),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-review", action="store_true", help="Create a new phase-review package")
    parser.add_argument("--candidate-diagnostics", action="store_true", help="Explain the sealed numerical pilot")
    parser.add_argument("--audit-missed-middle-drop", action="store_true")
    parser.add_argument("--independent-references", type=Path)
    args = parser.parse_args()
    if args.audit_missed_middle_drop:
        output = OUTPUT / "operator_confirmed_204_gap"
        output.mkdir()
        audit_missed_middle_drop(output)
        return
    if args.candidate_diagnostics:
        output = OUTPUT / "candidate_pitch_clarified"
        output.mkdir()
        candidate_diagnostics(output)
        return
    if args.phase_review:
        output = OUTPUT / "phase_review_required" if OUTPUT.exists() else OUTPUT
        output.mkdir()
        source_review_bundle(output)
        return
    output = OUTPUT / "independently_reviewed" if OUTPUT.exists() and args.independent_references else OUTPUT
    output.mkdir()
    overlays = output / "pitch_overlays"
    overlays.mkdir()
    cv2.setNumThreads(1)
    summary = read(OBS_FIT)
    receipt = GENERATION / "session_summary.json"
    settings = read(receipt)
    exposure_us = float(settings["camera_features_readback"]["ExposureTime"])
    if exposure_us != 80.:
        raise ValueError("Capture exposure disagrees with the frozen scenario")
    exposure_s = exposure_us * 1e-6
    q1, q2 = (float(settings["pump_setpoints_ul_min"][key]) for key in ("q1", "q2"))
    q_total = q1 + q2
    um_per_px, scale_u = scale()
    volume_pl = summary["observation"]["volume_median_pl"]
    geometry = summary["generation"]
    walls = geometry["precheck"]["original_walls"]
    axial_factor = geometry["axial_rectified_to_source_scale"]
    raw_rows = read(GEN_FRAMES)
    reviewed = None
    if args.independent_references is not None:
        references = read(args.independent_references)
        if references.get("schema") != "generation-pitch-phase-review-v1":
            raise ValueError("Unexpected phase review schema")
        reviewed = {row["source_sha256"]: row for row in references["frames"]}
        if len(reviewed) != len(raw_rows) or set(reviewed) != {r["source_sha256"] for r in raw_rows}:
            raise ValueError("Review must preserve the complete frozen frame denominator")
    plotted = set(evenly_spaced(list(range(len(raw_rows))), 12))
    frames = []
    pairs = []
    inputs = hashes([OBS_FIT, GEN_FRAMES, REPLAY, receipt, SCALE_FILE,
                     *([args.independent_references] if args.independent_references else []),
                     OBS_FIT.with_name("manifest.json"), GEN_FRAMES.with_name("manifest.json"), REPLAY.with_name("manifest.json")])
    for index, row in enumerate(raw_rows):
        path = Path(row["source"])
        sha = digest(path)
        if sha != row["source_sha256"]:
            raise ValueError(f"Unexpected raw frame hash at {path}")
        inputs[str(path)] = sha
        strip = rectify_channel_frame(grayscale(path), walls)
        if reviewed is not None:
            review = reviewed[sha]
            if review.get("rectified_gray_sha256") != sha256(strip.tobytes()).hexdigest():
                raise ValueError("Reviewed intervals must use the exact original grayscale rectification")
            intervals, adjacent = verified_intervals(review, strip.shape[1])
            centers = [(a + b) / 2. for a, b in intervals]
        else:
            intervals = sorted(row["arms"]["route1"]["intervals"])
            centers = candidate_relief_centers(strip, intervals)
            adjacent = [(i, i + 1) for i in range(len(centers) - 1)]
        frame = dict(source=str(path), source_sha256=sha, intervals_px=intervals, landmarks_px=centers,
                     adjacent_pairs=[dict(start=i, end=j, accepted=False,
                                          distance_px=(centers[j] - centers[i]) * axial_factor
                                          if centers[i] is not None and centers[j] is not None else None)
                                     for i, j in adjacent])
        pairs.extend(p for p in frame["adjacent_pairs"] if p["distance_px"] is not None)
        frames.append(frame)
    distances = np.array([row["distance_px"] for row in pairs])
    if not len(distances):
        raise ValueError("No adjacent relief landmarks")
    midpoint = float(np.median(distances))
    mad = float(np.median(np.abs(distances - midpoint)))
    limit = max(.15 * midpoint, 4.5 * 1.4826 * mad)
    for pair in pairs:
        pair["accepted"] = reviewed is not None or abs(pair["distance_px"] - midpoint) <= limit
    picked = [row["distance_px"] for row in pairs if row["accepted"]]
    if len(picked) < 100:
        raise ValueError(f"Frozen pitch denominator not met: {len(picked)} pairs")
    for index in plotted:
        row = frames[index]
        strip = rectify_channel_frame(grayscale(Path(row["source"])), walls)
        canvas = cv2.resize(cv2.cvtColor(strip, cv2.COLOR_GRAY2BGR), None, fx=2, fy=3)
        for position in row["landmarks_px"]:
            if position is not None:
                x = round(position * 2)
                cv2.line(canvas, (x, 0), (x, len(canvas) - 1), (0, 245, 40), 1)
        for k, pair in enumerate(row["adjacent_pairs"]):
            a, b = [row["landmarks_px"][pair[key]] for key in ("start", "end")]
            if a is None or b is None:
                continue
            ypos = 18 + (k % 2) * 23
            color = (0, 230, 245) if pair["accepted"] else (50, 50, 245)
            cv2.line(canvas, (round(2 * a), ypos), (round(2 * b), ypos), color, 1)
            cv2.putText(canvas, f"{pair['distance_px']:.1f} px", (round(2 * a) + 5, ypos - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, .44, color, 1, cv2.LINE_AA)
        png(overlays / f"pitch_{index:02d}.png", canvas)

    pitch = float(np.median(picked)) * um_per_px
    q25, q75 = np.quantile(picked, [.25, .75]).tolist()
    mean_velocity = motion_blur_length_um(q_total, WIDTH_UM, HEIGHT_UM, 1.)
    freq = q2 * PL_PER_UL / (60. * volume_pl)
    velocity = freq * pitch
    slip = velocity / mean_velocity
    length_px = (float(np.median([(b - a) * axial_factor for row in frames for a, b in row["intervals_px"]]))
                 if reviewed is not None else geometry["length_px_median"])
    apparent = length_px * um_per_px
    scenarios = film_scenarios(apparent, q_total, exposure_s, volume_pl, slip)
    rows = [row for row in read(REPLAY) if not row["air_stage_excluded"]]
    ranges = {}
    for name in ("A", "B"):
        by_flow = [range_case(row, exposure_s, um_per_px, scenarios, "route1") for row in rows if row["chip"] == name]
        by_flow.sort(key=lambda row: row["q1"])
        curve = {}
        for key in ("uncorrected_apparent", *scenarios):
            scored = [(r["q1"], r["diameters_um"][key]) for r in by_flow if r["diameters_um"] is not None]
            x, y = map(np.asarray, zip(*scored, strict=True))
            curve[key] = dict(diameter_span_um=float(np.ptp(y)), endpoint_delta_30_to_70_um=float(y[-1] - y[0]),
                              slope_um_per_ul_min=float(np.polyfit(x, y, 1)[0]), scored_stages=len(x))
        ranges[name] = dict(stages=by_flow, curves=curve)
    result = dict(single_flow_calibration_only=True, multi_flow_and_exposure_ablation_required=True,
                  physical_diameter_validated=False, scale_um_per_px=um_per_px, scale_u_um_per_px=scale_u,
                  phase_reference_reviewed_pairs=len(picked) if reviewed is not None else 0,
                  exposure_us=exposure_us, flow_ul_min=[q1, q2], bulk_velocity_mm_s=mean_velocity / 1000.,
                  free_sphere_volume_pl=volume_pl, apparent_length_um=apparent,
                  pitch=dict(frames=len(frames), all_adjacent_slots=sum(len(r["adjacent_pairs"]) for r in frames),
                             with_two_landmarks=len(pairs), accepted=len(picked), median_px=float(np.median(picked)),
                             median_um=pitch, quartiles_px=[q25, q75], quartiles_um=[q25 * um_per_px, q75 * um_per_px],
                             basis=("independently reviewed complete objects and explicit same-frame adjacency"
                                    if reviewed is not None else "candidate optical landmarks with gap screening")),
                  continuity_frequency_hz=freq, continuity_velocity_mm_s=velocity / 1000., slip_factor=slip,
                  scenarios=scenarios, unverified_candidate_flow_sensitivity=ranges,
                  assumptions=["All dispersed flow enters the observed independent spheres with no losses or mergers.",
                               "Use endcap midpoints for independently reviewed objects or optical landmarks "
                               "for the conditional candidate replay.",
                               "Full exposure travel is added to the apparent length in this sensitivity model.",
                               "A single c and velocity ratio are held across flows and chip groups in each modeled arm."],
                  next_experiment="Same-chip 20 µs versus 80 µs plus three to four additional independent generation "
                                  "and observation flow pairs. Independently measure optical endpoint response and velocity.")
    write(output / "summary.json", result)
    write(output / "pitch_frames.json", frames)
    report = ["# 80 µs 运动拖影和单档体积守恒", "",
              f"节距中位 {pitch:.3f} µm，纳入 {len(picked)}/{len(pairs)} 个双端标志对，原始帧 {len(frames)}。",
              f"由水相体积守恒估计 {freq:.1f} Hz，速度 {velocity / 1000:.1f} mm/s，滑移比 {slip:.3f}。",
              "速度和面积系数是单流量模型试算。末段轴长依赖候选端点和待复核的几何条件。"]
    for name, row in scenarios.items():
        report.append(f"- {name}　曝光位移 {row['travel_um']:.3f} µm，"
                      f"瞬时轴长试算 {row['inferred_instantaneous_length_um']:.3f} µm，"
                      f"面积系数 {row['film_area_factor']:.4f}。")
    report += ["", "两片 30–70/20 的斜率和跨度见 summary.json。独立验证需同片 20 µs 与 80 µs，"
               "另补 3–4 个生成区与观察区配对流量，同时独立测速度和端点曝光响应。"]
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    seal(output, code=[Path(__file__), ROOT / "tools/offline_sprint_io.py", ROOT / "backend/vision/plug_geometry.py",
                       ROOT / "backend/vision/rectified_roi.py"], inputs=inputs)


if __name__ == "__main__":
    main()
