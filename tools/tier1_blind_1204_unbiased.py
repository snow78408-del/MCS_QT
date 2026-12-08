"""Remeasure the 12-04 independent chip without historical hand annotations."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from tools.analyze_chip2_pancake_metrology import OUTPUT as CHIP2
from tools.batch1_metrology_calibration import PAIR, _blind_case as _legacy_blind_case
from tools.batch1_metrology_generation import _complete, _full_timeline, _runs, _walls, rectifier
from tools.chip2_pancake_calibration import MODELS, RECOMMENDED_MODEL, _error
from tools.chip2_pancake_generation import gain, native_caps, summarize
from tools.measure_observation_free_spheres import parallel_inner_walls
from tools.offline_sprint_io import (
    DEFAULT_REGISTRY, GENERATION, OBSERVATION, ROOT, SCALE_FILE, digest, evenly_spaced,
    grayscale, manifest_rows, offline_models, png, read, scale, seal, write,
)
from tools.offline_sprint_vision import load_arms, route_session
from backend.vision.rectified_measurement import precheck_wall_centering

ARCHIVE_V3 = "calibrated_metrology_pancake_v3.json"


def independent_walls(images, *, bounds=((95,629),(140,480),(80,620),(140,600),(115,505),(200,545)),
                      span_hint=31., normalize=True):
    """Fit from one half and validate the frozen candidate on the other half."""
    prepared = [gain(img) for img in images] if normalize else images
    fit, check = prepared[::2], prepared[1::2]
    scene = np.median(fit, axis=0).astype(np.uint8)
    trials = []
    for extent in bounds:
        upper, lower, _ = parallel_inner_walls(scene, span_hint=span_hint, x_bounds=extent, span_fraction=.08)
        candidates = []
        for reversed_polarity in (False, True):
            fit_images = [255-img for img in fit] if reversed_polarity else fit
            for radius in (3,4,6):
                for offset in np.arange(-4.,5.):
                    lines = _walls((upper+[0.,offset],lower+[0.,offset]), scene.shape)
                    trial = precheck_wall_centering(fit_images, lines, radius=radius, max_auto_shift_px=3.,
                                                    expected_span_px_range=(.95*span_hint,1.04*span_hint))
                    if trial["status"] == "centered":
                        candidates.append((abs(trial["dy_px"]), abs(offset), radius, reversed_polarity, lines))
        for _, _, radius, reversed_polarity, lines in sorted(candidates, key=lambda item: item[:4]):
            holdout = [255-img for img in check] if reversed_polarity else check
            verified = precheck_wall_centering(holdout, lines, radius=radius, max_auto_shift_px=3.,
                                               expected_span_px_range=(.95*span_hint,1.04*span_hint))
            trials.append(dict(bounds=extent, radius=radius, reverse_polarity=reversed_polarity,
                               status=verified["status"], span_px=verified.get("span_px")))
            if verified["status"] == "centered":
                return dict(verified, trials=trials, checked_support_px=extent)
    raise ValueError(f"12-04 inner walls did not pass independent qualification: {trials}")


def static_artifact_ranges(strips):
    """Require the same sharp axial residual in disjoint temporal medians."""
    halves = [np.asarray(strips[i::2], dtype=np.float32) for i in range(2)]
    scores = []
    for frames in halves:
        background = np.median(frames, axis=0)
        core = background[round(.23*len(background)):round(.77*len(background))]
        residual = core - gaussian_filter1d(core, 10., axis=1)
        scores.append(np.quantile(abs(residual), .75, axis=0))
    strength = np.minimum(*scores)
    med = float(np.median(strength))
    sigma = 1.4826 * float(np.median(abs(strength-med)))
    peaks = find_peaks(strength, height=med+max(5., 5.*sigma), distance=18)[0]
    ignored = [[max(2,int(x)-5),min(len(strength)-2,int(x)+5)] for x in peaks if 12 < x < len(strength)-12]
    return ignored, strength.tolist()


def native_overlay(raw, quad, reverse, strip, intervals, caps, ignored):
    canvas = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    cv2.polylines(canvas, [np.rint(quad).astype(np.int32)], True, (30,224,245), 1)
    h = strip.shape[0]
    def axial_marker(x, color):
        points = cv2.perspectiveTransform(np.float32([[[x,3.],[x,h-4.]]]), reverse).round().astype(int)[0]
        cv2.line(canvas, tuple(points[0]), tuple(points[1]), color, 1, cv2.LINE_AA)
    for a,b in intervals:
        axial_marker(a, (235,177,65))
        axial_marker(b, (235,177,65))
    for cap in caps:
        for edge in cap["caps"]:
            axial_marker(edge["cuts"]["0.5"], (45,231,113))
    for a,b in ignored:
        axial_marker((a+b)/2, (43,73,235))
    return canvas


def run(output, *, source=GENERATION, sample_limit=None):
    folder = output / "blind_1204_unbiased"
    if (folder / "manifest.json").exists():
        raise FileExistsError(folder / "manifest.json")
    folder.mkdir(exist_ok=True)
    (folder / "overlays").mkdir(exist_ok=True)
    offline_models(output)
    factor, uncertainty = scale()
    rows = manifest_rows(source)
    sampled_walls = evenly_spaced([r for r in rows if 90. <= r["elapsed_s"] < 179.], 50)
    wall_frames = [grayscale(source / row["image"]) for row in sampled_walls]
    wall = independent_walls(wall_frames)
    # Extend the independently localized parallel lines across the straight view.
    # Keep the shorter segment that supplied independent optical evidence.
    extension = (.06,.86)
    extended = []
    for line in wall["effective_walls"]:
        slope = (line["y2"]-line["y1"])/(line["x2"]-line["x1"])
        x1,x2 = extension
        extended.append(dict(x1=x1,x2=x2,y1=line["y1"]+(x1-line["x1"])*slope,
                             y2=line["y1"]+(x2-line["x1"])*slope))
    wall["measurement_walls"] = extended
    quad, _, reverse, warp, axial = rectifier(wall_frames[0].shape, extended)
    unit = axial*factor
    ignored, strength = static_artifact_ranges([warp(frame) for frame in wall_frames])
    timeline, threshold = _full_timeline(source, rows, warp, ignored)
    baseline_bundle, candidate, head, model_hashes = load_arms()
    baseline = baseline_bundle.new_session()
    refs, reference_rows = [], []
    for row in evenly_spaced([r for r in rows if 45. <= r["elapsed_s"] < 100.], 120):
        frame = warp(grayscale(source / row["image"]))
        result = baseline.predict(frame, ignored_ranges=ignored)
        options = [pair for pair in _complete(result["intervals"], frame.shape[1])
                   if 1.2*frame.shape[0] < pair[1]-pair[0] < 3.8*frame.shape[0]]
        if options:
            refs.append((frame, options[:2]))
            reference_rows.append(dict(image=row["image"], sha256=digest(source / row["image"]), intervals=options[:2]))
        if sum(len(pairs) for _, pairs in refs) >= 6:
            break
    if len(refs) < 2 or sum(len(pairs) for _, pairs in refs) < 5:
        raise ValueError("Insufficient disjoint Route 1 optical references")
    route = route_session(candidate, head, chip_id="20261204_automatic_wall", view_references=refs)
    eligible = [r for r in rows if 100. <= r["elapsed_s"] < 180.]
    scored = eligible if sample_limit is None else evenly_spaced(eligible, sample_limit)
    results = []
    for idx, row in enumerate(scored):
        path = source / row["image"]
        frame = grayscale(path)
        strip = warp(frame)
        arms = {name:_complete(model.predict(strip, ignored_ranges=ignored)["intervals"], strip.shape[1])
                for name, model in (("default",baseline),("route1",route))}
        caps = [cap for pair in arms["default"] if (cap:=native_caps(strip,pair)) is not None]
        lengths = {name:[(b-a)*unit for a,b in intervals] for name,intervals in arms.items()}
        lengths["cap_50"] = [cap["fwhm_50_px"]*unit for cap in caps]
        results.append(dict(image=row["image"], sha256=digest(path), elapsed_s=row["elapsed_s"],
                            lengths_um=lengths, intervals=arms, caps=caps))
        if idx in set(np.linspace(0,len(scored)-1,8,dtype=int)):
            overlay = native_overlay(frame,quad,reverse,strip,arms["default"],caps,ignored)
            png(folder / "overlays" / f'frame_{row["sample_slot"]:05d}.png',overlay)
        if idx % 200 == 0:
            print("12-04",idx,"/",len(scored),flush=True)
    if {row["sha256"] for row in reference_rows} & {row["sha256"] for row in results}:
        raise ValueError("Route 1 fit and score overlap")
    statistics = {arm: summarize([row["lengths_um"][arm] for row in results]) for arm in ("default","route1","cap_50")}
    observed = read(PAIR/"relief_verified"/"summary.json")["observation"]
    projection = float(observed["diameter_median_um"])
    if abs(projection - 58.405) > .002 or abs(factor-1.6246665)>1e-6:
        raise ValueError("Historical projected reference or optical scale does not match the sealed evidence")
    previous = _legacy_blind_case(factor)
    flow = read(source/"session_summary.json")["pump_setpoints_ul_min"]
    case = dict(flow=[flow["q1"],flow["q2"]], width_um=wall["span_px"]*factor, exposure_us=80.,
                opt=statistics, truth=dict(projected_um=projection, frame_medians_um=observed["frame_medians_um"]),
                group="clean_blind_1204", geometry_status=wall["status"])
    comparisons = read(CHIP2/"metrology_models.json")["geometries"]
    before = dict(case, opt=previous["arms"], width_um=previous["width"], geometry_status=previous["geometry_status"])
    table = {g: {m: dict(before=_error(dict(before,geometry=g),"default",data["models"][m]["parameters"]),
                          after=_error(dict(case,geometry=g),"default",data["models"][m]["parameters"]),
                          after_measured_width=_error(dict(case,geometry=g),"default",data["models"][m]["parameters"],
                                                      width_mode="measured"))
                 for m in MODELS[1:3]} for g,data in comparisons.items()}
    audit = dict(case=case, wall=wall, old=dict(width_px=previous["width"]/factor,width_um=previous["width"],
                                             apparent_um=previous["arms"]["default"]["median"],
                                             wall_status=previous["geometry_status"]),
                 steady_span_s=[100.,180.], frames_scored=len(scored), steady_frames=len(eligible),
                 automatic_quiet_intervals_s=_runs(timeline,True), activity_threshold_dn=threshold,timeline=timeline,
                 exposure_provenance="80 us evaluation condition from the frozen 12-04 blind protocol",
                 observation_source=str(OBSERVATION), projected_reference_um=projection, scale_um_per_px=factor,
                 uncertainty_um_per_px=uncertainty, comparisons=table, static_artifact_ranges_x=ignored,
                 static_score_dn=strength, wall_sources=[r["image"] for r in sampled_walls],
                 references=reference_rows, model_hashes=model_hashes, frames=results)
    write(folder/"remeasurement.json",audit)
    with (folder/"per_frame.csv").open("x",encoding="utf-8",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("original","sha256","elapsed_s","arm","object_index","apparent_um"))
        for row in results:
            for arm, values in row["lengths_um"].items():
                writer.writerows((row["image"],row["sha256"],row["elapsed_s"],arm,i,value)
                                 for i,value in enumerate(values))
    old_archive = CHIP2.with_name(CHIP2.name+"_m2_review")/"calibrated_metrology_pancake_v2.json"
    archive = read(old_archive)
    archive.update(manifest_sha256=None, calibration_revision=3, physical_diameter_validated=False,
                   acceptance_status="pending_architect_review")
    archive["error_summary"]["1204"] = {k:table["G1"][RECOMMENDED_MODEL]["after"][k]
                                        for k in ("signed_um","relative_percent","volume_relative_percent")}
    write(folder/ARCHIVE_V3,archive)
    inputs = {**model_hashes, **{str(p):digest(p) for p in (source/"frame_manifest.ndjson", source/"session_summary.json",
                                                            PAIR/"relief_verified"/"summary.json", SCALE_FILE,
                                                            DEFAULT_REGISTRY, old_archive, CHIP2/"manifest.json")},
              **{str(source/r["image"]):r["sha256"] for r in results+reference_rows}}
    seal(folder,code=[ROOT/"tools/tier1_blind_1204_unbiased.py"],inputs=inputs,linked_archive=folder/ARCHIVE_V3)
    print("12-04 checked width",case["width_um"],"default",statistics["default"]["median"],flush=True)


def load_unbiased_case(path):
    """Load the production blind case only from the independently remeasured package."""
    manifest = read(path.with_name("manifest.json"))
    if manifest["outputs"][path.name] != digest(path):
        raise ValueError("Unbiased 12-04 audit hash mismatch")
    return read(path)["case"]
