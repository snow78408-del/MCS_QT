"""Audit intact plugs and attached structures using native rectified optics."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from backend.vision.rectified_measurement import precheck_wall_centering
from backend.vision.special_case_gate import evaluate_special_case_gate
from tools.analyze_chip2_pancake_metrology import CAPTURES, INTERRUPTED, capture
from tools.batch1_metrology_generation import (
    _complete, _full_timeline, _pitch, _runs, _stats, _walls, rectifier,
)
from tools.measure_observation_free_spheres import parallel_inner_walls
from tools.offline_sprint_io import digest, evenly_spaced, grayscale, manifest_rows, offline_models, png, read, write
from tools.offline_sprint_vision import load_arms, route_session

STEADY = {key: (60., 179.) for key in CAPTURES}
STEADY["70_80"] = (0., 180.)


def gain(image, target=123.):
    return np.clip(image.astype(np.float32) * target / max(1., float(image.mean())), 0, 255).astype(np.uint8)


def qualify_walls(images, factor, *, narrow_support=False):
    scene = np.median(images[::2], axis=0).astype(np.uint8)
    if narrow_support:
        bounds = (200, 400)
        upper, lower, _ = parallel_inner_walls(scene, span_hint=30.75, x_bounds=bounds, span_fraction=.035)
        # Restrict the independent verifier to the inner signed edge next to
        # the stronger external dark band, then extend the fitted lines.
        walls = _walls((upper + [0., 2.], lower + [0., 2.]), scene.shape)
        check = precheck_wall_centering(images[1::2], walls, radius=3, max_auto_shift_px=3.,
                                        expected_span_px_range=(29.5, 31.5))
        if check["status"] == "centered":
            extended = []
            for line in check["effective_walls"]:
                slope = (line["y2"]-line["y1"])/(line["x2"]-line["x1"])
                x1, x2 = np.asarray((95, 629)) / scene.shape[1]
                extended.append(dict(x1=x1, y1=line["y1"] + slope * (x1 - line["x1"]),
                                     x2=x2, y2=line["y1"] + slope * (x2 - line["x1"])))
            return dict(check, effective_walls=extended, independently_checked_support_px=bounds,
                        span_um=float(check["span_px"] * factor), trials=[])
    trials = []
    for bounds in ((95, 629), (115, 625), (150, 630), (110, 565), (140, 600)):
        upper, lower, _ = parallel_inner_walls(scene, span_hint=30.75, x_bounds=bounds, span_fraction=.035)
        walls = _walls((upper, lower), scene.shape)
        pre = precheck_wall_centering(images[::2], walls, auto_center=True,
                                     expected_span_px_range=(29.5, 31.5))
        check = precheck_wall_centering(images[1::2], pre.get("fitted_walls") or pre["effective_walls"],
                                        expected_span_px_range=(29.5, 31.5))
        for verdict in (check, precheck_wall_centering(images[1::2], walls, expected_span_px_range=(29.5, 31.5))):
            trials.append(dict(bounds=list(bounds), verdict=verdict["status"], span_px=verdict.get("span_px"),
                               dy_px=verdict.get("dy_px")))
            if verdict["status"] == "centered":
                return dict(verdict, span_um=float(verdict["span_px"] * factor), trials=trials)
    return dict(check, span_um=float(check["span_px"] * factor), trials=trials)


def native_caps(view, pair):
    """Locate relief gradient peaks and interpolate their outer crossings."""
    height, width = view.shape
    profile = view[round(.26 * height):round(.74 * height)].mean(axis=0)
    gradient = gaussian_filter1d(profile, 1.1, order=1)
    relief = np.abs(gradient)
    left, right = pair
    span = max(5, round(.53 * height))
    minimum = max(.24, 2.5 * float(np.median(relief)))
    caps = []
    for endpoint, side in ((left, -1), (right, 1)):
        a, b = max(1, round(endpoint) - span), min(width - 1, round(endpoint) + span + 1)
        if a >= b:
            return None
        x = np.arange(a, b)
        # The imaged strip is predominantly a dark droplet body on oil.
        # Penalize distant extrema to avoid switching to a neighboring fringe.
        peak = int(x[np.argmax(side * gradient[x] * np.exp(-.5 * ((x - endpoint) / (span * .75))**2))])
        if side * gradient[peak] < minimum:
            return None
        cuts = {}
        for threshold in (.1, .5):
            limit = relief[peak] * threshold
            i = peak
            while 1 < i + side < width - 1 and abs(i - peak) < 2 * span and side * gradient[i + side] >= limit:
                i += side
            j = i + side
            if not 0 <= j < width or side * gradient[j] >= limit:
                return None
            cuts[str(threshold)] = float(i + side * (side * gradient[i] - limit) /
                                         (side * gradient[i] - side * gradient[j]))
        caps.append(dict(peak=peak, signed_gradient=float(gradient[peak]), cuts=cuts))
    return dict(caps=caps, envelope_10_px=caps[1]["cuts"]["0.1"] - caps[0]["cuts"]["0.1"],
                fwhm_50_px=caps[1]["cuts"]["0.5"] - caps[0]["cuts"]["0.5"])


def validate_view(view, key, result, guard):
    complete = _complete(result["intervals"], view.shape[1])
    ribbons = guard["unclosed_ribbons"]
    if key == "50_20":
        return [pair for pair in complete if pair[1] < .73 * view.shape[1] and
                not any(min(pair[1], b) > max(pair[0], a) for a, b in ribbons)]
    return complete


def summarize(values):
    records = _stats(values)
    if records.get("frame_medians"):
        rng = np.random.default_rng(1208)
        sample = np.asarray(records["frame_medians"])
        median = np.median(rng.choice(sample, (900, len(sample))), axis=1)
        records["frame_bootstrap_95"] = np.quantile(median, [.025, .975]).tolist()
    return records


def pitch_overlays(output, generation):
    for key, case in generation.items():
        if not case["pitch"]["endpoint_midpoint_pitch_px"]["objects"]:
            continue
        frame = max(case["frames"], key=lambda row: len(row["pitch_pairs"]))
        image = grayscale(capture(key, "generation") / frame["image"])
        _, _, _, warp, _ = rectifier(image.shape, case["walls"]["effective_walls"])
        optical = warp(image)
        view = cv2.cvtColor(cv2.resize(optical, None, fx=1, fy=3), cv2.COLOR_GRAY2BGR)
        y = optical.shape[0]
        for pair in frame["pitch_pairs"]:
            endpoints = [round(float(np.mean(frame["intervals"]["route1"][i]))) for i in pair["indices"]]
            cv2.arrowedLine(view, (endpoints[0], y), (endpoints[1], y), (238, 222, 80), 1, tipLength=.06)
            for x in endpoints:
                cv2.circle(view, (x, y), 2, (249, 241, 148), -1)
        path = output / "overlays" / f"gen_chip2_{key}_pitch_review.png"
        if not path.exists():
            png(path, view)


def audit_one(key, output, factor, baseline_bundle, candidate, head):
    folder = capture(key, "generation")
    rows = manifest_rows(folder)
    if len(rows) != 3600 or {r["sample_slot"] for r in rows} != set(range(3600)):
        raise ValueError(f"Expected all 3600 frames in {folder}")
    late = [r for r in rows if 126 <= r["elapsed_s"] < 178]
    fit = evenly_spaced([r for r in rows if r["elapsed_s"] < 40.], 72) if key == "40_80" else evenly_spaced(late, 42)
    fit_images = [grayscale(folder / r["image"]) for r in fit]
    wall = qualify_walls([gain(image) for image in fit_images], factor, narrow_support=key == "40_80")
    quad, _, inverse, warp, axial_scale = rectifier(fit_images[0].shape, wall["effective_walls"])
    span_unit = factor * axial_scale
    timeline, cutoff = _full_timeline(folder, rows, warp, [])
    samples = evenly_spaced([r for r in rows if STEADY[key][0] <= r["elapsed_s"] < STEADY[key][1]],
                            120 if key == "70_80" else 90)
    excluded = {r["image"] for r in samples}
    baseline = baseline_bundle.new_session()
    reference_views, references = [], []
    pool = [r for r in rows if r["image"] not in excluded and
            (2. <= r["elapsed_s"] < 14. if key == "70_80" else 60. <= r["elapsed_s"] < 179.)]
    for r in evenly_spaced(pool, 65):
        file = folder / r["image"]
        strip = warp(grayscale(file))
        image = gain(strip) if key in ("50_40", "50_20") else strip
        result = baseline.predict(image)
        guard = evaluate_special_case_gate(strip, [])
        intervals = validate_view(strip, key, result, guard)
        selected = [item for item in intervals if 1.25 * strip.shape[0] < item[1] - item[0] < 3.7 * strip.shape[0]]
        if len(selected) < 2:
            continue
        reference_views.append((image, selected[:2]))
        references.append(dict(image=r["image"], sha256=digest(file), elapsed_s=r["elapsed_s"], intervals=selected[:2]))
        if len(references) >= 3:
            break
    route = route_session(candidate, head, chip_id=folder.parent.name + "_" + key,
                          view_references=reference_views) if len(references) == 3 else None
    from tools.offline_sprint_vision import overlay_intervals

    if reference_views:
        png(output / "overlays" / f"gen_chip2_{key}_route1_references.png",
            np.vstack([overlay_intervals(image, dict(candidate_reviews=[], intervals=intervals))
                       for image, intervals in reference_views]))
    evaluated = []
    for r in samples:
        file = folder / r["image"]
        view = warp(grayscale(file))
        prepared = baseline.prepare(view)
        raw = baseline.review(view, prepared)
        native_probability = prepared.get("cnn_water_probability_native")
        guard = evaluate_special_case_gate(view,
                    [{"interval": pair, "yolo_confidence": 1.} for pair in raw["intervals"]],
                    cnn_prob_native=native_probability)
        normalized = gain(view) if key in ("50_40", "50_20") else None
        results = {"default": raw}
        if route is not None:
            results["route1"] = route.predict(view)
        if normalized is not None:
            results["default_gain"] = baseline.predict(normalized)
            if route is not None:
                results["route1_gain"] = route.predict(normalized)
        intervals = {name: validate_view(view, key, result, guard) for name, result in results.items()}
        cap_seed = intervals.get("default_gain") or intervals["default"] or intervals.get("route1", [])
        cap_measurements = [cap for pair in cap_seed if (cap := native_caps(view, pair)) is not None]
        pitch = _pitch(view, intervals.get("route1", []), intervals["default"], excluded=[])
        arm_lengths = {name: [(b - a) * span_unit for a, b in items] for name, items in intervals.items()}
        arm_lengths.update(cap_10=[cap["envelope_10_px"] * span_unit for cap in cap_measurements],
                           cap_50=[cap["fwhm_50_px"] * span_unit for cap in cap_measurements])
        # A ribbon joined to the upstream view boundary vetoes that frame
        # regardless of whether a downstream bulb passed the candidate review.
        upstream = [ribbon for ribbon in guard["unclosed_ribbons"] if ribbon[1] >= .92 * view.shape[1]]
        frame = dict(image=r["image"], elapsed_s=r["elapsed_s"], sha256=digest(file),
                     frame_id=r["hardware_frame_id"], intervals=intervals, lengths_um=arm_lengths,
                     caps=cap_measurements, pitch_pairs=pitch,
                     gate=dict(ribbons=guard["unclosed_ribbons"], upstream_ribbons=upstream,
                               counts=guard["category_counts"], phase_sufficient=bool(guard["frame_phase_evidence"]["sufficient"])),
                     model_calls={name: result.get("model_calls", {}) for name, result in results.items()},
                     statuses={name: result.get("frame_status") for name, result in results.items()})
        evaluated.append(frame)
    arms = {arm: summarize([frame["lengths_um"].get(arm, []) for frame in evaluated])
            for arm in ("default", "route1", "cap_10", "cap_50", "default_gain", "route1_gain")}
    pitch_stats = {name: summarize([[pair[name] * span_unit for pair in frame["pitch_pairs"] if pair[name] is not None]
                                   for frame in evaluated])
                   for name in ("endpoint_midpoint_pitch_px", "relief_pitch_px")}
    chosen = max(evaluated, key=lambda f: (len(f["pitch_pairs"]), len(f["caps"]), len(f["intervals"]["default"])))
    representatives = [("", chosen)] if key != "70_80" else [
        (f"jetting_{t:03d}_", min(evaluated, key=lambda f: abs(f["elapsed_s"] - t))) for t in (5, 45, 90, 130, 170)]
    for title, frame in representatives:
        annotated = cv2.cvtColor(grayscale(folder / frame["image"]), cv2.COLOR_GRAY2BGR)
        raw = grayscale(folder / frame["image"])
        strip = warp(raw)
        png(output / "overlays" / f"gen_chip2_{key}_{title}rectified.png", strip)
        cv2.polylines(annotated, [np.int32(np.rint(quad))], True, (30, 214, 245), 1)
        height = strip.shape[0]
        for arm, depth, color in (("default", 2, (242, 166, 40)), ("route1", 5, (45, 210, 75)),
                                  ("default_gain", 7, (240, 120, 220))):
            for a, b in frame["intervals"].get(arm, []):
                points = np.float32([[[a, depth], [b, depth], [b, height - 1 - depth], [a, height - 1 - depth]]])
                cv2.polylines(annotated, [np.int32(np.rint(cv2.perspectiveTransform(points, inverse)[0]))],
                              True, color, 1)
        for cap in frame["caps"]:
            for item in cap["caps"]:
                x = item["cuts"]["0.5"]
                points = cv2.perspectiveTransform(np.float32([[[x, .30 * height], [x, .70 * height]]]), inverse)[0]
                cv2.line(annotated, tuple(np.int32(points[0])), tuple(np.int32(points[1])), (45, 255, 245), 1)
        for a, b in frame["gate"]["ribbons"]:
            points = cv2.perspectiveTransform(np.float32([[[a, height - 2], [b, height - 2]]]), inverse)[0]
            cv2.line(annotated, tuple(np.int32(points[0])), tuple(np.int32(points[1])), (25, 55, 250), 2)
        cv2.putText(annotated, f"{frame['elapsed_s']:.2f} s", (14, 32), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 1)
        png(output / "overlays" / f"gen_chip2_{key}_{title}walls_and_intervals.png", annotated)
    if {row["sha256"] for row in references} & {row["sha256"] for row in evaluated}:
        raise ValueError("Route 1 optical references overlap with scored input")
    return dict(capture=str(folder), frames_total=len(rows), steady_bounds_s=STEADY[key],
                readback=read(folder / "session_summary.json")["pump_readback_ul_min"], walls=wall,
                wall_fit_frames=[r["image"] for r in fit], axial_source_px_per_view_px=axial_scale,
                timeline=timeline, activity_cutoff_dn=cutoff, quiet_intervals_s=_runs(timeline, True),
                route1_references=references, arms=arms, pitch=pitch_stats, frames=evaluated,
                representative=chosen["image"],
                note="Native endcaps use opposite signed centerline gradient maxima near independently proposed endpoints. "
                     "Exposure gain is a linear diagnostic. A left-only spatial mask excludes the attached 20 us neck.")


def run_generation(output, factor):
    offline_models(output)
    baseline, candidate, head, hashes = load_arms()
    interruption = {str(path.relative_to(INTERRUPTED)): digest(path) for path in INTERRUPTED.rglob("*") if path.is_file()}
    rows = {}
    for key in CAPTURES:
        rows[key] = audit_one(key, output, factor, baseline, candidate, head)
        row = rows[key]
        print(key, row["walls"]["status"], row["walls"]["span_px"],
              {arm: item["median"] for arm, item in row["arms"].items()}, flush=True)
        write(output / f"generation_{key}.json", row)
    write(output / "generation_audit.json", dict(chip2=rows, model_hashes=hashes,
          excluded_interruption=dict(path=str(INTERRUPTED), duration_s=20.2,
                                     reason="Pump status interruption before intended steady recording", files=interruption)))
