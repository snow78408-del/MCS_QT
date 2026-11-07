"""Freeze fresh time-block endpoint review or score it without fitting to answers."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.endpoint_shadow import ShadowEndpointCorrection
from backend.vision.rectified_roi import rectify_channel_frame
from tools.replay_bo_measurement import detector_for, match_intervals
from backend.vision.rectified_measurement import detect_rectified_generation_plugs
from tools.strip_endpoint_review import validate
from frontend.vision_tuning_store import VisionTuningSettingsStore


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def endpoint_errors(predicted, truth):
    cost = np.ones((len(truth), len(predicted)))
    for i, (a, b) in enumerate(truth):
        for j, (c, d) in enumerate(predicted):
            cost[i, j] = 1 - max(0., min(b, d) - max(a, c)) / max(1., max(b, d) - min(a, c))
    errors = []
    if cost.size:
        ii, jj = linear_sum_assignment(cost)
        for i, j in zip(ii, jj):
            if cost[i, j] <= .5:
                errors.extend(abs(float(a) - float(b)) for a, b in zip(predicted[j], truth[i]))
    return errors


def build(args):
    if args.output.exists():
        raise ValueError("Refusing to overwrite review")
    previous = read(args.previous / "merged_sources.json")
    previous_hashes = {s["image_sha256"] for s in previous}
    metadata = read(args.geometry)["stages"]
    config, _ = VisionTuningSettingsStore(args.tuning)._decode(read(args.tuning))
    shadow = ShadowEndpointCorrection(args.model)
    args.output.mkdir(parents=True)
    shutil.copyfile(args.model, args.output / "frozen_endpoint_model.npz")
    shutil.copyfile(args.tuning, args.output / "frozen_tuning.json")
    implementation = Path(__file__).resolve().parents[1]
    paths = [Path(__file__), implementation / "backend/vision/endpoint_shadow.py",
             implementation / "backend/vision/detector.py", implementation / "backend/vision/capsule_profile.py"]
    selected = []
    for stage in metadata:
        root = Path(stage["source_run"])
        rows = [json.loads(line) for line in (root / "frame_manifest.ndjson").read_text(encoding="utf-8").splitlines()]
        candidates = [r for r in rows if r["phase"] == stage["label"]]
        # Time strata were specified before inspecting new image content.
        for target in [45, 105, 205, 285]:
            row = min(candidates, key=lambda r: abs(r["elapsed_s"] - target))
            path = root / row["image"]
            digest = sha(path)
            assert digest not in previous_hashes
            assert all(abs(s["t"] - row["elapsed_s"]) >= 3 for s in previous if s["q1"] == stage["q1"])
            strip = rectify_channel_frame(cv2.imread(str(path), 0), stage["geometry"]["walls"])
            det = detector_for(config, "optimized_phase_diagnostic", strip.shape[0])
            _, trace = detect_rectified_generation_plugs(strip, detector=det)
            baseline = [(a, b) for a, b, *_ in trace["selected_intervals"]]
            corrected = shadow.predict(strip, baseline)
            ok, png = cv2.imencode(".png", strip)
            assert ok
            selected.append((dict(q1=stage["q1"], q2=20, t=row["elapsed_s"], image=str(path),
                image_sha256=digest, walls=stage["geometry"]["walls"], baseline=baseline,
                shadow=corrected, width=strip.shape[1], height=strip.shape[0]), png.tobytes()))
    rng = np.random.default_rng(20261107)
    order = rng.permutation(len(selected))
    key, rows, images = [], [], {}
    for i, index in enumerate(order, 1):
        name = f"N{i:03d}"
        source, encoded = selected[index]
        key.append(dict(id=name, source=source))
        rows.append(dict(id=name, width=source["width"], height=source["height"],
                         objects=[], frame_status="pending", review_complete=False, note=""))
        images[name] = "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")
    write(args.output / "key_keep_closed.json", key)
    package_id = hashlib.sha256(("endpoint-new-block-v1" + sha(args.output / "key_keep_closed.json")).encode()).hexdigest()
    public = dict(schema="strip-endpoint-review-v1", package_id=package_id,
        coordinate_system="registered_axial_strip_px", reviewer=None, human_review_complete=False, images=rows)
    write(args.output / "blank_answers.json", public)
    template_path = implementation / "tools/strip_endpoint_review.html"
    template = template_path.read_text(encoding="utf-8")
    (args.output / "review.html").write_text(template.replace("__PUBLIC_JSON__", json.dumps(public)).replace(
        "__IMAGE_JSON__", json.dumps(images)), encoding="utf-8")
    frozen = {str(p): sha(p) for p in paths}
    for name in ["key_keep_closed.json", "blank_answers.json", "frozen_endpoint_model.npz", "frozen_tuning.json", "review.html"]:
        frozen[str(args.output / name)] = sha(args.output / name)
    write(args.output / "freeze.json", dict(schema="frozen-new-block-review-v1", frozen_sha256=frozen,
        selected_frames=len(key), reviewed_source_overlap=0, time_selection_s=[45, 105, 205, 285],
        labels_used_to_fit=False, human_review_pending=True, control_authorized=False,
        limitations="New manually unlabeled time blocks from same recorded sessions, already scanned in other offline passes. Not new optical conditions or a wholly untouched acquisition. Frozen model developed on prior flow-group CV."))
    print(f"Frozen {len(key)} blank blinded review images; human labels pending", flush=True)


def score(args):
    if args.output.exists():
        raise ValueError("Refusing to overwrite score")
    freeze = read(args.package / "freeze.json")
    if not all(sha(p) == digest for p, digest in freeze["frozen_sha256"].items()):
        raise ValueError("Frozen package or implementation changed; refusing post-hoc acceptance")
    public = read(args.package / "blank_answers.json")
    answers = read(args.answers)
    status = validate(answers, public)
    if status["status"] != "ready_to_score":
        raise ValueError("Human review is incomplete")
    key = read(args.package / "key_keep_closed.json")
    results = []
    for entry, answer in zip(key, answers["images"]):
        source = entry["source"]
        assert sha(source["image"]) == source["image_sha256"]
        if answer["frame_status"] == "uncertain" or any(o["kind"] != "complete" for o in answer["objects"]):
            continue
        truth = [o["interval"] for o in answer["objects"]]
        for mode in ["baseline", "shadow"]:
            metrics = match_intervals(source[mode], truth)
            metrics["endpoint_errors_px"] = endpoint_errors(source[mode], truth)
            results.append(dict(id=entry["id"], mode=mode, **metrics))
    summaries = []
    for mode in ["baseline", "shadow"]:
        matches = [r for r in results if r["mode"] == mode]
        errors = [e for r in matches for e in r["length_errors_px"]]
        ends = [e for r in matches for e in r["endpoint_errors_px"]]
        summaries.append(dict(mode=mode, scored_images=len(matches), **{k: sum(r[k] for r in matches) for k in ["tp", "fp", "fn"]},
            length_mae_px=float(np.mean(errors)) if errors else None,
            length_p95_px=float(np.percentile(errors, 95)) if errors else None,
            endpoint_mae_px=float(np.mean(ends)) if ends else None,
            endpoint_p95_px=float(np.percentile(ends, 95)) if ends else None))
    args.output.mkdir(parents=True)
    shutil.copyfile(args.answers, args.output / "original_answers.json")
    write(args.output / "results.json", dict(summary=summaries, images=results, human_review_scored=True,
        answers_sha256=sha(args.answers), control_authorized=False,
        physical_precision_certified=False, note="Conditional matched-object errors; FP/FN remain separate. No fitting occurs in score."))
    print(json.dumps(summaries), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    for name in ["previous", "geometry", "tuning", "model", "output"]:
        b.add_argument("--" + name, type=Path, required=True)
    s = sub.add_parser("score")
    for name in ["package", "answers", "output"]:
        s.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    (build if args.command == "build" else score)(args)


if __name__ == "__main__":
    main()
