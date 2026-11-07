"""Seven-flow evidence map, conditional uncertainty budgets and frozen new review."""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.endpoint_shadow import ShadowEndpointCorrection
from backend.vision.measurement_budget import sensitivity_budget, diameter_bounds
from backend.vision.plug_geometry import equivalent_sphere_diameter_px
from backend.vision.rectified_measurement import detect_rectified_generation_plugs
from backend.vision.rectified_roi import wall_line_quad, rectify_channel_frame
from backend.vision.temporal_support import fuse_temporal_candidates
from frontend.vision_tuning_store import VisionTuningSettingsStore
from tools.endpoint_precision_review import read, write, sha, endpoint_errors
from tools.precision_vision_lab import (ContextPhaseModel, phase_features, intervals_from_probability,
                                        refine_shadow_with_context, aggregate)
from tools.replay_bo_measurement import detector_for, match_intervals
from tools.strip_endpoint_review import validate


def zero_run(values: list[bool]) -> int:
    longest = current = 0
    for value in values:
        current = 0 if value else current + 1
        longest = max(longest, current)
    return longest


def weighted_diameters(rows: list[dict]) -> dict:
    detected = [r for r in rows if r["conditional_diameters_um"]]
    if not detected:
        return dict(mean_um=None, cv_percent=None, observed_extrema_um=None, quantiles_um=None)
    x, weights = [], []
    for r in detected:
        values = r["conditional_diameters_um"]
        x.extend(values); weights.extend([1/len(detected)/len(values)] * len(values))
    order = np.argsort(x); x = np.asarray(x)[order]; w = np.asarray(weights)[order]
    mean = float(x @ w)
    return dict(mean_um=mean, cv_percent=float(np.sqrt(((x-mean)**2)@w)/mean*100),
                observed_extrema_um=[float(x.min()), float(x.max())],
                quantiles_um=np.interp([.05, .5, .95], np.cumsum(w), x).tolist())


def run(a):
    if a.output.exists():
        raise ValueError("Refusing overwrite")
    cv2.setNumThreads(1)
    freeze = read(a.model / "frozen_model.json")
    if sha(a.model / "phase_context.pt") != freeze["model_sha256"]:
        raise ValueError("Frozen visual model changed")
    learned = ContextPhaseModel.load(a.model / "phase_context.pt")
    shadow = ShadowEndpointCorrection(a.previous / "frozen_endpoint_model.npz")
    config, _ = VisionTuningSettingsStore(a.previous / "frozen_tuning.json")._decode(read(a.previous / "frozen_tuning.json"))
    geometry_path = a.correction / "results_v1/results.json"
    stages = read(geometry_path)["stages"]
    completion = a.correction.parent / "seven_flow_capture_completion.json"
    admitted = {(str(Path(r["directory"])), s["label"]) for r in read(completion)["selected_completed_runs"]
                for s in r["stages"] if r["stop_verified"] and r["hardware_gaps"] == 0}
    old_sources = read(a.correction / "range_repeated_20261106_v2/merged_sources.json")
    previous_key = read(a.previous / "key_keep_closed.json")
    seen = defaultdict(list)
    old_hashes = set()
    for source in old_sources + [r["source"] for r in previous_key]:
        seen[int(source["q1"])].append(source["t"])
        old_hashes.add(source["image_sha256"])
    a.output.mkdir(parents=True)
    sample_rows, stage_rows, review_cases, budgets, provenance = [], [], [], [], []
    empirical_error = next(r for r in read(a.model / "results.json")["summary"]
                           if r["method"] == "bounded_context_refinement")["length_p95_px"]
    for stage in stages:
        q1 = int(stage["q1"])
        if (str(Path(stage["source_run"])), stage["label"]) not in admitted:
            raise ValueError("Stage not in completed selected capture registry")
        cache = a.correction / f"range_repeated_20261106_v1/Q{q1}"
        meta = read(cache / "cache_complete.json")
        if sha(Path(stage["source_run"]) / "frame_manifest.ndjson") != meta["manifest_sha256"]:
            raise ValueError("Cached source manifest changed")
        frames = read(cache / "frames.json")
        strips = np.load(cache / "strips.npy", mmap_mode="r", allow_pickle=False)
        if list(strips.shape) != meta["shape"] or len(frames) != meta["n"]:
            raise ValueError("Incomplete strip cache")
        provenance.append(dict(q1=q1, source_run=stage["source_run"],
            manifest_sha256=meta["manifest_sha256"], cache_sha256=sha(cache / "strips.npy")))
        times = np.array([r["elapsed_s"] for r in frames])
        indices = [int(np.argmin(abs(times-t))) for t in range(300)]
        if len(set(indices)) != 300:
            raise ValueError("Insufficient distinct time-balanced samples")
        targets = []
        for target in (65., 125., 225., 295.):
            choices = [i for i in np.argsort(abs(times-target)) if abs(times[i]-target) <= 5
                       and min(abs(times[i]-t) for t in seen[q1]) >= 3]
            if not choices:
                raise ValueError("No disjoint fixed-time review stratum")
            targets.append(int(choices[0]))
        needed = sorted({j for i in indices+targets for j in (i-1, i, i+1) if 0 <= j < len(frames)})
        predictions = {}
        for i in needed:
            image = np.asarray(strips[i])
            probability = learned.predict(phase_features(image))
            predictions[i] = intervals_from_probability(probability, image.shape[0], freeze["threshold"])
        det = detector_for(config, "optimized_phase_diagnostic", strips.shape[1])
        quad, width, _ = wall_line_quad(720, 540, stage["geometry"]["walls"])
        axial_ratio = (np.linalg.norm(quad[1]-quad[0])+np.linalg.norm(quad[2]-quad[3]))/2/(width-1)
        scale = float(50 / stage["geometry"]["width_sensor_px"] * axial_ratio)
        stage_samples = []
        modes_by_index = {}
        for i in sorted(set(indices+targets)):
            image = np.asarray(strips[i])
            _, trace = detect_rectified_generation_plugs(image, detector=det)
            baseline = [(float(x), float(y)) for x, y, *_ in trace["selected_intervals"]]
            old = shadow.predict(image, baseline)
            refined = refine_shadow_with_context(old, predictions[i], image.shape[1])
            fused = fuse_temporal_candidates(refined, predictions[i], predictions.get(i-1, []),
                predictions.get(i+1, []), width=image.shape[1], maximum_forward_shift_px=None)
            modes_by_index[i] = dict(baseline=old, conservative=refined, context=predictions[i],
                                    fused=sorted(refined+fused["temporal_research_additions"]))
            if i in indices:
                ds = [equivalent_sphere_diameter_px((b-a)*scale, 50., 50.) for a, b in refined]
                record = dict(q1=q1, q2=20, sampled_second=indices.index(i), time_s=float(times[i]),
                    conservative_intervals=refined, context_intervals=predictions[i],
                    conditional_diameters_um=ds, temporal_diagnostic=fused,
                    independent_droplet_count=None, physical_scale_certified=False)
                sample_rows.append(record); stage_samples.append(record)
        present = [bool(r["conservative_intervals"]) for r in stage_samples]
        windows = []
        for start in range(0, 300, 10):
            chunk = [r for r in stage_samples if start <= r["sampled_second"] < start+10]
            windows.append(dict(start_s=start, sampled_frames=len(chunk), candidate_frames=sum(bool(r["conservative_intervals"]) for r in chunk),
                                **weighted_diameters(chunk)))
        stage_rows.append(dict(q1=q1, q2=20, sampled_frames=len(stage_samples), candidate_frames=sum(present),
            candidate_frame_coverage=sum(present)/len(present), maximum_consecutive_zero_candidate_samples=zero_run(present),
            **weighted_diameters(stage_samples), windows=windows,
            operator_observed_formation=True, stable_generation_verified=False, mpc_control_range_um=None,
            temporal_identity_qualified=False, observation_domain="conditional 50x50 geometry, sampled candidate frames"))
        for i in targets:
            original = Path(stage["source_run"]) / frames[i]["image"]
            digest = sha(original)
            if digest in old_hashes:
                raise ValueError("Review stratum overlaps old annotation image")
            fresh = rectify_channel_frame(cv2.imread(str(original), 0), stage["geometry"]["walls"])
            if not np.array_equal(fresh, np.asarray(strips[i])):
                raise ValueError("Cached strip does not match fresh source rectification")
            ok, encoded = cv2.imencode(".png", np.asarray(strips[i]))
            if not ok:
                raise ValueError("Review PNG encoding failed")
            review_cases.append(dict(source=dict(q1=q1, q2=20, t=float(times[i]), image=str(original), image_sha256=digest,
                width=strips.shape[2], height=strips.shape[1], walls=stage["geometry"]["walls"],
                predictions=modes_by_index[i]), encoded=encoded.tobytes()))
        # Illustrative error scenarios at observed candidate lengths; these are not
        # inferred tolerances on an actual physical calibration.
        lengths = [b-a for r in stage_samples for a, b in r["conservative_intervals"]]
        for length in ([float(np.median(lengths))] if lengths else []):
            wall = stage["geometry"]["width_sensor_px"]
            wall_scenario = diameter_bounds(length_px=(length, length),
                scale_um_per_px=(scale*wall/(wall+1), scale*wall/(wall-1)),
                height_um=(50., 50.), width_um=(50., 50.))
            budgets.append(dict(q1=q1, length_px=length, nominal_axial_scale_um_per_px=scale,
                optical_wall_span_px=wall, wall_span_error_scenario_px=1.,
                wall_span_only_scenario_range_um=wall_scenario,
                empirical_length_p95_px=empirical_error,
                **sensitivity_budget(length, scale, length_error_px=empirical_error,
                    scale_relative_error=.01, height_error_um=1., width_error_um=1., correction_relative_error=.05)))
        print(f"Q{q1}: 300 time-balanced samples, neighbours, four frozen review strata", flush=True)
    write(a.output / "workpoint_evidence.json", dict(stages=stage_rows, source_provenance=provenance,
        source_completion_sha256=sha(completion), geometry_sha256=sha(geometry_path),
        hardware_requested=False, control_authorized=False, physical_scale_certified=False,
        note="Coverage is sampled detector availability, not droplet generation probability. Zero candidates do not prove absence. No continuous or certified MPC range is inferred."))
    write(a.output / "measurement_budgets.json", dict(scenarios=budgets, physical_accuracy_certified=False,
        assumptions="50x50um; isotropic scale inferred from optical ridge separation; illustrative 1% scale, +/-1um H/W, +/-5% volume factor. Empirical reused-set length P95 is not a confidence bound. These terms may be correlated; enclosure is conditional only."))
    with (a.output / "sampled_frames.ndjson").open("w", encoding="utf-8") as out:
        for row in sample_rows:
            out.write(json.dumps(row, allow_nan=False) + "\n")
    build_review(a.output / "new_review", review_cases, a.model, a.previous)
    print("Evidence, sensitivity budgets and 28 new blank review images saved", flush=True)


def build_review(output, cases, model, previous):
    output.mkdir()
    key, images, rows = [], {}, []
    order = np.random.default_rng(20261108).permutation(len(cases))
    for ordinal, index in enumerate(order, 1):
        name = f"R{ordinal:03d}"
        case = cases[index]; source = case["source"]
        key.append(dict(id=name, source=source))
        rows.append(dict(id=name, width=source["width"], height=source["height"], objects=[],
                         frame_status="pending", review_complete=False, note=""))
        images[name] = "data:image/png;base64,"+base64.b64encode(case["encoded"]).decode("ascii")
    write(output / "key_keep_closed.json", key)
    public = dict(schema="strip-endpoint-review-v1", package_id=sha(output / "key_keep_closed.json"),
        coordinate_system="registered_axial_strip_px", reviewer=None, human_review_complete=False, images=rows)
    write(output / "blank_answers.json", public)
    template = Path(__file__).with_name("strip_endpoint_review.html").read_text(encoding="utf-8")
    (output / "review.html").write_text(template.replace("__PUBLIC_JSON__", json.dumps(public)).replace(
        "__IMAGE_JSON__", json.dumps(images)), encoding="utf-8")
    # Snapshot code so subsequent development cannot silently change the frozen
    # experiment, or make already fixed predictions impossible to score.
    snapshot = output / "frozen_implementation"; snapshot.mkdir()
    root = Path(__file__).resolve().parents[1]
    for p in [Path(__file__), root/"tools/precision_vision_lab.py", root/"backend/vision/temporal_support.py"]:
        shutil.copyfile(p, snapshot / p.name)
    artifacts = [output / "key_keep_closed.json", output / "blank_answers.json", output / "review.html",
                 model / "phase_context.pt", previous / "frozen_endpoint_model.npz", *snapshot.glob("*.py")]
    write(output / "freeze.json", dict(frozen_sha256={str(p):sha(p) for p in artifacts},
        human_review_pending=True, images=len(key), disjoint_from_previous_annotated_images=True,
        planned_time_strata_s=[65,125,225,295], maximum_selection_offset_s=5,
        minimum_distance_from_old_annotation_s=3, predictions_frozen_before_new_answers=True,
        note="Same acquisition already scanned by research; new manual labels remain unknown. Temporal identity unresolved without independently justified motion bounds."))


def score(a):
    if a.output.exists():
        raise ValueError("Refusing overwrite")
    freeze = read(a.package / "freeze.json")
    if not all(sha(Path(p)) == digest for p, digest in freeze["frozen_sha256"].items()):
        raise ValueError("Frozen predictions, model or code snapshot changed")
    answers = read(a.answers)
    if validate(answers, read(a.package / "blank_answers.json"))["status"] != "ready_to_score":
        raise ValueError("Manual review remains incomplete")
    results = []
    for entry, answer in zip(read(a.package / "key_keep_closed.json"), answers["images"]):
        source = entry["source"]
        if sha(Path(source["image"])) != source["image_sha256"]:
            raise ValueError("Original image changed")
        if answer["frame_status"] == "uncertain" or any(o["kind"] != "complete" for o in answer["objects"]):
            continue
        truth = [o["interval"] for o in answer["objects"]]
        for method, predicted in source["predictions"].items():
            results.append(dict(id=entry["id"], q1=source["q1"], method=method, status=answer["frame_status"],
                **match_intervals(predicted, truth), endpoint_errors_px=endpoint_errors(predicted, truth)))
    a.output.mkdir(parents=True)
    write(a.output / "results.json", dict(images=results, summary=[dict(method=m, **aggregate([r for r in results if r["method"] == m]))
        for m in sorted({r["method"] for r in results})], control_authorized=False,
        original_answers_sha256=sha(a.answers), fitted_during_score=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    for name in ("model", "previous", "correction", "output"):
        r.add_argument("--"+name, type=Path, required=True)
    s = sub.add_parser("score")
    for name in ("package", "answers", "output"):
        s.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    (run if args.command == "run" else score)(args)
