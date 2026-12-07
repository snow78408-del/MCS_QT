"""Generation-zone wall qualification, full-time audit and blinded optical comparisons."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from backend.vision.rectified_measurement import precheck_wall_centering
from backend.vision.rectified_roi import wall_line_quad
from tools.analyze_motion_blur_metrology import candidate_relief_centers
from tools.measure_observation_free_spheres import parallel_inner_walls
from tools.offline_sprint_io import DEFAULT_REGISTRY, digest, evenly_spaced, grayscale, manifest_rows, offline_models, png, read, write
from tools.offline_sprint_vision import overlay_intervals, route_session

WINDOWS = {30: ((60., 180.),), 40: ((60., 180.),), 50: ((60., 180.),),
           60: ((145., 180.),), 70: ((58., 114.), (128., 180.))}
# Source-image coordinates read from the raw previews. Artifact screening also
# checks its measured transverse position against each independently fitted wall.
MARKS = {30: ((385, 258), (256, 204)), 40: ((382, 309), (254, 259)),
         50: ((404, 300), (274, 251)), 60: ((394, 331), (267, 287)),
         70: ((391, 330), (262, 284))}


def _walls(lines, shape):
    h, w = shape
    return [dict(x1=x0 / w, y1=y0 / h, x2=x1 / w, y2=y1 / h)
            for ((x0, y0), (x1, y1)) in lines]


def wall_audit(fit_frames, check_frames, scale):
    scene = np.median(fit_frames, axis=0).astype(np.uint8)
    trials = []
    # These intervals use the straight segment common to all five views.
    # Shrinking the support removes the junction without widening the search.
    for bounds in ((105, 635), (120, 605), (85, 660), (125, 560), (175, 580)):
        upper, lower, _ = parallel_inner_walls(scene, span_hint=31., x_bounds=bounds, span_fraction=.32)
        initial = _walls((upper, lower), scene.shape)
        preliminary = precheck_wall_centering(fit_frames, initial, auto_center=True, expected_span_px_range=(22., 41.))
        effective = preliminary.get("fitted_walls") or preliminary["effective_walls"]
        checked = precheck_wall_centering(check_frames, effective, expected_span_px_range=(22., 41.))
        trials.append(dict(bounds=list(bounds), status=checked["status"], dy_px=checked["dy_px"],
                           reason=checked.get("reason")))
        if checked["status"] == "centered":
            break
    return dict(checked, span_um=checked["span_px"] * scale, fit_trials=trials)


def rectifier(shape, walls):
    h, w = shape
    quad, rw, rh = wall_line_quad(w, h, walls)
    target = np.float32([[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]])
    direct = cv2.getPerspectiveTransform(quad, target)
    reverse = cv2.getPerspectiveTransform(target, quad)
    axial_scale = float((np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / (2 * (rw - 1)))

    def warp(image):
        return cv2.warpPerspective(image, direct, (rw, rh), borderMode=cv2.BORDER_REPLICATE)

    return quad, direct, reverse, warp, axial_scale


def _profile(view):
    h = view.shape[0]
    top = view[round(.18 * h):round(.44 * h)].mean(axis=0)
    bottom = view[round(.56 * h):round(.82 * h)].mean(axis=0)
    relief = gaussian_filter1d(bottom - top, 2.)
    return relief - gaussian_filter1d(relief, max(4., h * .75))


def _objects(view, background, exclude):
    signal = _profile(view) - background
    activity = float(np.quantile(np.abs(signal), .9))
    # The paired top/bottom optical relief varies with the material interface.
    # High excursions are a fast activity proxy, subsequently checked by both models.
    prominence = max(1.5, .03 * float(view.mean()))
    peaks = find_peaks(signal, prominence=prominence, distance=int(view.shape[0] * 1.2))[0]
    valid = [int(x) for x in peaks if 12 <= x < len(signal) - 12 and all(not a <= x <= b for a, b in exclude)]
    return activity, valid


def _runs(windows, flag):
    blocks = []
    for row in windows:
        if row["quiet"] != flag:
            continue
        start, end = row["bounds_s"]
        if blocks and blocks[-1][1] == start:
            blocks[-1][1] = end
        else:
            blocks.append([start, end])
    return blocks


def _full_timeline(capture, rows, warp, ignored):
    reference = [_profile(warp(grayscale(capture / r["image"]))) for r in evenly_spaced(rows, 121)]
    background = np.median(reference, axis=0)
    bins = [[] for _ in range(90)]
    for row in rows:
        raw = grayscale(capture / row["image"])
        strip = warp(raw)
        activity, peaks = _objects(strip, background, ignored)
        bins[min(89, int(row["elapsed_s"] // 2))].append((activity, bool(peaks), float(raw.mean())))
    all_bins = []
    for i in range(90):
        block = np.asarray([sample for bucket in bins[max(0, i - 1):min(i + 1, 90)] for sample in bucket])
        value = float(np.median(block[:, 0])) if len(block) else 0.
        coverage = float(block[:, 1].mean()) if len(block) else 0.
        all_bins.append(dict(bounds_s=[2 * i, 2 * (i + 1)], sliding_frames=len(block),
                             central_bin_frames=len(bins[i]), activity_dn=value, candidate_frame_fraction=coverage,
                             raw_mean_dn=float(np.mean(block[:, 2])) if len(block) else None))
    activity = np.asarray([r["activity_dn"] for r in all_bins])
    cutoff = max(.6, .40 * float(np.quantile(activity, .9)))
    for row in all_bins:
        row["quiet"] = row["activity_dn"] < cutoff and row["candidate_frame_fraction"] < .55
    return all_bins, cutoff


def _stats(samples):
    flat = np.asarray([value for sample in samples for value in sample], dtype=float)
    centers = [float(np.median(values)) for values in samples if values]
    if not len(flat):
        return dict(total_frames=len(samples), nonempty_frames=0, coverage=0., objects=0, median=None)
    counts, edges = np.histogram(flat, bins=np.arange(0., max(250., flat.max() + 6), 5.))
    smoothed = gaussian_filter1d(counts.astype(float), 1.)
    mode_indices = find_peaks(smoothed, prominence=.15 * smoothed.max(), distance=4)[0]
    return dict(total_frames=len(samples), nonempty_frames=len(centers), coverage=len(centers) / len(samples),
                objects=len(flat), median=float(np.median(centers)), pooled_median=float(np.median(flat)),
                mean=float(np.mean(flat)), sd=float(np.std(flat, ddof=1)) if len(flat) > 1 else 0.,
                iqr=np.quantile(flat, [.25, .75]).tolist(), frame_medians=centers,
                histogram=dict(edges=edges.tolist(), counts=counts.tolist()),
                resolved_density_modes=((edges[mode_indices] + edges[mode_indices + 1]) / 2).tolist())


def _complete(intervals, width):
    return [[float(a), float(b)] for a, b in intervals if 2 < a < b < width - 3]


def _pitch(view, reference, default, *, excluded):
    centers = [(a + b) / 2 for a, b in reference]
    local = candidate_relief_centers(view, reference)
    signal = _profile(view)
    possible = find_peaks(np.abs(signal), prominence=max(1.4, .022 * float(view.mean())),
                          distance=10)[0]
    matches = []
    for i, ((a, b), (c, d)) in enumerate(zip(reference, reference[1:])):
        if not b < c or any(b < y and c > x for x, y in excluded):
            continue
        # Cross-check against the second chain and against extra relief in a gap
        # that could contain a missed object. Never count a skip as one pitch.
        if any(not any(abs((s + t) / 2 - center) < 12 for s, t in default)
               for center in centers[i:i + 2]):
            continue
        if any(b + 7 < x < c - 7 for x in possible):
            continue
        matches.append(dict(indices=[i, i + 1], endpoint_midpoint_pitch_px=centers[i + 1] - centers[i],
                            relief_pitch_px=None if None in local[i:i + 2] else local[i + 1] - local[i]))
    return matches


def _reference_frames(capture, rows, warp, old, ignored, sampled, output, q):
    disjoint = [r for r in rows if r["image"] not in sampled]
    references, audit = [], []
    for row in evenly_spaced(disjoint, 50):
        path = capture / row["image"]
        view = warp(grayscale(path))
        prediction = old.predict(view, ignored_ranges=ignored)
        intervals = _complete(prediction["intervals"], view.shape[1])
        selected = [pair for pair in intervals if 1.3 * view.shape[0] < pair[1] - pair[0] < 3.6 * view.shape[0]]
        if len(selected) < 2:
            continue
        selected = selected[:2]
        references.append((view, selected))
        audit.append(dict(image=row["image"], sha256=digest(path), elapsed_s=row["elapsed_s"], intervals=selected))
        if len(references) == 3:
            break
    if len(references) >= 3:
        tiles = [overlay_intervals(view, dict(candidate_reviews=[], intervals=intervals))
                 for view, intervals in references]
        png(output / "overlays" / f"gen_{q}_route1_references.png", np.vstack(tiles))
    return references, audit


def _overlay(raw, quad, reverse, shape, frame, q, output):
    height, _ = shape
    canvas = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    cv2.polylines(canvas, [np.rint(quad).astype(np.int32)], True, (0, 214, 255), 1)
    for mark in MARKS[q]:
        cv2.drawMarker(canvas, mark, (30, 30, 230), cv2.MARKER_TILTED_CROSS, 11, 1)
    for arm, edge, color in (("default", 2, (255, 162, 25)), ("route1", 6, (50, 220, 55))):
        for a, b in frame[arm]["intervals"]:
            box = np.float32([[[a, edge], [b, edge], [b, height - 1 - edge], [a, height - 1 - edge]]])
            points = np.rint(cv2.perspectiveTransform(box, reverse)[0]).astype(np.int32)
            cv2.polylines(canvas, [points], True, color, 1, cv2.LINE_AA)
    png(output / "overlays" / f"gen_{q}_wall_and_fit.png", canvas)
    for link in frame["pitch_pairs"]:
        intervals = frame["route1"]["intervals"]
        centers = [np.mean(intervals[i]) for i in link["indices"]]
        points = np.rint(cv2.perspectiveTransform(np.float32([[[x, height / 2] for x in centers]]), reverse)[0]).astype(int)
        cv2.arrowedLine(canvas, tuple(points[0]), tuple(points[1]), (255, 236, 135), 2, cv2.LINE_AA, tipLength=.07)
        cv2.circle(canvas, tuple(points[0]), 3, (255, 236, 135), -1)
    png(output / "overlays" / f"gen_{q}_pitch.png", canvas)


def analyze_generation(capture: Path, output: Path, q: int, scale: float, old, candidate, head):
    rows = manifest_rows(capture)
    if len(rows) != 3600 or {r["sample_slot"] for r in rows} != set(range(3600)):
        raise ValueError(f"{capture.name}: expected all 3600 time slots")
    late = [r for r in rows if 146 <= r["elapsed_s"] < 179]
    wall_rows = evenly_spaced(late, 50)
    images = [grayscale(capture / r["image"]) for r in wall_rows]
    wall = wall_audit(images[::2], images[1::2], scale)
    walls = wall["effective_walls"]
    quad, direct, reverse, warp, axial = rectifier(images[0].shape, walls)
    strip_shape = warp(images[0]).shape
    mark_xy = cv2.perspectiveTransform(np.float32([MARKS[q]]), direct)[0]
    # Small wall-adjacent dust is recorded and inspected in the overlays. A
    # blanket x mask would remove valid droplets as they pass the whole strip.
    ignored = []
    timeline, activity_cutoff = _full_timeline(capture, rows, warp, ignored)
    spans = WINDOWS[q]
    eligible = [r for r in rows if any(a <= r["elapsed_s"] < b for a, b in spans)]
    indices = {r["image"]: r for r in evenly_spaced(eligible, 66)}
    if q in (30, 40, 50, 70):
        for r in evenly_spaced([r for r in eligible if r["elapsed_s"] >= 145], 36):
            indices[r["image"]] = r
    sampled = sorted(indices.values(), key=lambda r: r["elapsed_s"])
    baseline = old.new_session()
    references, reference_audit = _reference_frames(capture, eligible, warp, baseline, ignored, indices, output, q)
    route = None
    if len(references) == 3:
        route = route_session(candidate, head, chip_id=capture.parent.name, view_references=references)
    evaluation = []
    for r in sampled:
        path = capture / r["image"]
        view = warp(grayscale(path))
        a = baseline.predict(view, ignored_ranges=ignored)
        b = (route.predict(view, ignored_ranges=ignored) if route is not None
             else dict(intervals=[], frame_status="reference_evidence_insufficient"))
        entry = dict(image=r["image"], elapsed_s=r["elapsed_s"], sha256=digest(path),
                     capture_monotonic_s=r["host_monotonic_s"],
                     hardware_frame_id=r["hardware_frame_id"], optical_view_shape=list(view.shape))
        for name, result in (("default", a), ("route1", b)):
            intervals = _complete(result["intervals"], view.shape[1])
            entry[name] = dict(intervals=intervals, lengths_um=[(y - x) * axial * scale for x, y in intervals],
                               status=result["frame_status"], model_calls=result.get("model_calls", {}),
                               candidate_reviews=result.get("candidate_reviews", []))
        entry["pitch_pairs"] = _pitch(view, entry["route1"]["intervals"], entry["default"]["intervals"], excluded=ignored)
        evaluation.append(entry)
    if {r["sha256"] for r in evaluation} & {r["sha256"] for r in reference_audit}:
        raise ValueError("Reference/evaluation hash overlap")
    representative = max(evaluation, key=lambda r: (len(r["pitch_pairs"]), len(r["route1"]["intervals"]),
                                                     len(r["default"]["intervals"])))
    _overlay(grayscale(capture / representative["image"]), quad, reverse, strip_shape, representative, q, output)
    if q == 60:
        times = (45., 110., 134., 160.)
        parts = []
        for t in times:
            r = min(rows, key=lambda row: abs(row["elapsed_s"] - t))
            tile = cv2.cvtColor(grayscale(capture / r["image"]), cv2.COLOR_GRAY2BGR)
            cv2.putText(tile, f"{r['elapsed_s']:.1f} s", (18, 33), cv2.FONT_HERSHEY_SIMPLEX, .7, (230, 230, 230), 1)
            parts.append(tile)
        png(output / "overlays" / "gen_60_empty_and_recovery.png", np.vstack([np.hstack(parts[:2]), np.hstack(parts[2:])]))
    def pitch_values(key):
        return [[link[key] * axial * scale for link in r["pitch_pairs"] if link[key] is not None] for r in evaluation]
    return dict(capture=str(capture), readback=read(capture / "session_summary.json")["pump_readback_ul_min"],
                frames_total=len(rows), steady_windows_s=spans, steady_pool_frames=len(eligible),
                excluded_frames=len(rows) - len(eligible), wall=wall, wall_fit_originals=[r["image"] for r in wall_rows],
                axial_source_px_per_view_px=axial, timeline=timeline, activity_cutoff_dn=activity_cutoff,
                automatic_quiet_intervals_s=_runs(timeline, True), raw_mean_dn=float(np.mean([r["raw_mean_dn"] for r in timeline])),
                static_artifacts=dict(source_xy=MARKS[q], rectified_xy=mark_xy.tolist(), ignored_ranges=ignored,
                                      policy="localized fixed marks are reviewed in overlaid candidate context"),
                route1_reference_frames=reference_audit, reference_limitations=(
                    "disjoint optical references proposed by the frozen default chain, pending independent endpoint review"),
                arms={arm: _stats([r[arm]["lengths_um"] for r in evaluation]) for arm in ("default", "route1")},
                tail_145_to_180={arm: _stats([r[arm]["lengths_um"] for r in evaluation if r["elapsed_s"] >= 145])
                                 for arm in ("default", "route1")},
                pitch=_stats(pitch_values("endpoint_midpoint_pitch_px")),
                pitch_relief=_stats(pitch_values("relief_pitch_px")), overlay_source=representative["image"],
                frames=evaluation)


def model_activity_audit(output: Path):
    """Check the all-frame activity proxy with time-stratified true inference."""
    from backend.vision.default_recognition import load_yolo_bundle

    audit = read(output / "generation_audit.json")["results"]
    offline_models(output)
    bundle = Path(read(DEFAULT_REGISTRY)["bundle"])
    baseline, _ = load_yolo_bundle(bundle, flow_direction="right_to_left")
    result = {}
    for q, data in audit.items():
        capture = Path(data["capture"])
        source = manifest_rows(capture)
        sample = grayscale(capture / source[0]["image"])
        _, _, _, warp, _ = rectifier(sample.shape, data["wall"]["effective_walls"])
        bins = [[] for _ in range(90)]
        for row in source:
            if row["sample_slot"] % 20 in (5, 15):
                view = warp(grayscale(capture / row["image"]))
                prediction = baseline.predict(view)
                intervals = _complete(prediction["intervals"], view.shape[1])
                bins[row["sample_slot"] // 40].append(
                    dict(image=row["image"], t=row["elapsed_s"], candidate_count=len(intervals),
                         intervals=intervals, status=prediction["frame_status"]))
        timeline = []
        for i, rows in enumerate(bins):
            pooled = [row for bucket in bins[max(0, i - 1):i + 1] for row in bucket]
            count = sum(bool(row["candidate_count"]) for row in pooled)
            timeline.append(dict(bounds_s=[2 * i, 2 * (i + 1)], samples=len(pooled), nonempty=count,
                                 candidate_frame_fraction=count / len(pooled), quiet=count == 0, center_bin=rows))
        result[q] = dict(algorithm="frozen default review chain", full_frame_count=len(source),
                         model_frames=sum(map(len, bins)), sliding_bins=timeline,
                         zero_output_intervals_s=_runs(timeline, True))
        print(q, result[q]["zero_output_intervals_s"], flush=True)
        if q == "70":
            _interruption_plate(capture, source, output)
    write(output / "generation_phase_check.json", result)


def _interruption_plate(capture, source, output):
    """Keep the disputed interval and bracketing raw strips visible at native scale."""
    tiles = []
    for t in (15, 35, 52, 55, 110, 115, 118, 120, 122, 125, 128, 145):
        row = min(source, key=lambda r: abs(r["elapsed_s"] - t))
        tile = cv2.cvtColor(grayscale(capture / row["image"])[274:361], cv2.COLOR_GRAY2BGR)
        cv2.putText(tile, f"{row['elapsed_s']:.1f} s", (16, 19), cv2.FONT_HERSHEY_SIMPLEX, .5, (220, 220, 220), 1)
        tiles.append(tile)
    png(output / "overlays" / "gen_70_interruption_check.png",
        np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))


def refresh_dust_audit(output: Path):
    destination = output / "generation_audit.json"
    data = read(destination)
    zoom = []
    for key, row in data["results"].items():
        q = int(key)
        capture = Path(row["capture"])
        representative = next(frame for frame in row["frames"] if frame["image"] == row["overlay_source"])
        raw = grayscale(capture / representative["image"])
        quad, direct, reverse, warp, _ = rectifier(raw.shape, row["wall"]["effective_walls"])
        shape = warp(raw).shape
        mark = cv2.perspectiveTransform(np.float32([MARKS[q]]), direct)[0]
        row["static_artifacts"].update(
            source_xy=MARKS[q], rectified_xy=mark.tolist(), mark_validation="raw crop and texture template check")
        x = mark[0, 0]
        row["static_artifacts"]["center_within_4px_by_model"] = {
            arm: sum(any(abs((l + r) / 2 - x) <= 4 for l, r in frame[arm]["intervals"]) for frame in row["frames"])
            for arm in ("default", "route1")}
        for suffix in ("wall_and_fit", "pitch"):
            (output / "overlays" / f"gen_{q}_{suffix}.png").unlink(missing_ok=True)
        _overlay(raw, quad, reverse, shape, representative, q, output)
        wall = row["wall"]["effective_walls"][0]
        y = round(raw.shape[0] * (wall["y1"] + (wall["y2"] - wall["y1"])
                  * (390 / raw.shape[1] - wall["x1"]) / (wall["x2"] - wall["x1"]))) - 12
        original = grayscale(capture / "pre_start.png")
        crop = cv2.resize(original[y:y + 61, 345:445], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        tile = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        cv2.putText(tile, f"{q}: origin (345,{y})", (9, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (220, 220, 220), 1)
        for tick in (360, 380, 400, 420):
            column = (tick - 345) * 4
            cv2.line(tile, (column, 27), (column, 35), (180, 180, 180), 1)
        zoom.append(tile)
    zoom_path = output / "overlays" / "gen_fixed_dust_source_zoom.png"
    zoom_path.unlink(missing_ok=True)
    png(zoom_path, np.hstack(zoom))
    staging = destination.with_suffix(".tmp")
    write(staging, data)
    staging.replace(destination)
