"""Use existing annotated acquisitions and registered dynamics without hardware IO."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.completeness import CompletenessVerifier
from backend.vision.rectified_roi import rectify_channel_frame
from tools.full_vision_replay import read, write, sha
from tools.full_vision_report import annotation_batches
from tools.precision_vision_lab import (ContextPhaseModel, phase_features, train_model,
    intervals_from_probability, aggregate, paired_length_errors)
from tools.endpoint_precision_review import endpoint_errors
from tools.replay_bo_measurement import match_intervals


def run(root: Path, output: Path, holdout_runs: set[str]):
    if output.exists():
        raise ValueError("Refusing overwrite")
    output.mkdir(parents=True)
    cv2.setNumThreads(1)
    correction = root/"flow_scan_20261105_preparation/offline_correction_20261105"
    replay = root/"full_vision_replay_20261107_v3"
    batches = annotation_batches(correction, root)
    key = read(replay/"review/key_keep_closed.json")
    batches.append(("answers7", [dict(id=r["id"], **r["source"]) for r in key],
        read(replay/"answers7_intake_v1/confirmed_answers.json")["images"]))
    merged = {}
    for batch, sources, answers in batches:
        labels = {a["id"]:a for a in answers}
        for source in sources:
            answer = labels[source["id"]]
            if not answer["review_complete"] or answer["frame_status"] in ("pending", "uncertain"):
                continue
            if sha(Path(source["image"])) != source["image_sha256"]:
                raise ValueError("Annotated image changed")
            merged[source["image_sha256"]] = dict(batch=batch, source=source, answer=answer)
    # Entire acquisitions held out, including ALL prior labels from those runs.
    training, evaluation = [], []
    for case in merged.values():
        source = case["source"]; run_name = Path(source["image"]).parent.parent.name
        case.update(id=case["batch"]+"/"+source["id"], run=run_name, q1=source["q1"])
        if run_name in holdout_runs:
            if case["batch"] == "answers7":
                evaluation.append(case)
        else:
            gray = rectify_channel_frame(cv2.imread(source["image"], 0), source["walls"])
            training.append(dict(case, gray=gray, features=phase_features(gray)))
    if not training or not evaluation:
        raise ValueError("Both training and acquisition-held-out evaluation images required")
    train_hashes = {c["source"]["image_sha256"] for c in training}
    assert not train_hashes.intersection(c["source"]["image_sha256"] for c in evaluation)
    write(output/"split.json", dict(training=[dict(id=c["id"], run=c["run"], sha256=c["source"]["image_sha256"]) for c in training],
        evaluation=[dict(id=c["id"], run=c["run"], sha256=c["source"]["image_sha256"]) for c in evaluation],
        thresholds=.3, epochs=140, heldout_runs=sorted(holdout_runs), control_authorized=False,
        note="Retrospective acquisition-group holdout; labels previously inspected. No claim of a new blind benchmark. No tuning against these evaluation results."))
    print(f"Training {len(training)} images; {len(evaluation)} seventh-batch images held out by acquisition", flush=True)
    candidate = train_model(training); candidate.save(output/"phase_context.pt")
    baseline = ContextPhaseModel.load(root/"precision_vision_20261107_v5/phase_context.pt")
    verifier = CompletenessVerifier.load(root/"literature_implementation_20261107_v2/completeness/completeness.npz")
    rows = []
    for case in evaluation:
        source = case["source"]
        gray = rectify_channel_frame(cv2.imread(source["image"], 0), source["walls"])
        truth = [o["interval"] for o in case["answer"]["objects"] if o["kind"] == "complete"]
        for name, model in (("baseline", baseline), ("candidate", candidate)):
            pairs = intervals_from_probability(model.predict(phase_features(gray)), gray.shape[0], .3)
            for suffix, selected in (("context", pairs), ("verified", [r["interval"] for r in verifier.assess(gray, pairs) if r["status"] == "complete_candidate"])):
                rows.append(dict(id=case["id"], q1=case["q1"], method=name+"_"+suffix,
                    truth=truth, intervals=selected, status=case["answer"]["frame_status"],
                    **match_intervals(selected, truth), endpoint_errors_px=endpoint_errors(selected, truth)))
    methods = sorted({r["method"] for r in rows})
    metrics = {m:aggregate([r for r in rows if r["method"] == m]) for m in methods}
    write(output/"vision_results.json", dict(methods=metrics, paired=paired_length_errors(rows), details=rows,
        trained_model_sha256=sha(output/"phase_context.pt"), production_model_changed=False,
        note="Verifier weights unchanged, with prior training overlap in baseline. Candidate phase excludes full holdout acquisitions; this is retrospective research evaluation."))
    print("Vision evaluation", metrics, flush=True)
    audit_path = root/"mpc_historical_validation_20261107_v2/results.json"
    audit = read(audit_path)
    dataset = next(Path(p) for p in audit["source_sha256"] if p.endswith("dataset.json"))
    if sha(dataset) != audit["source_sha256"][str(dataset)]:
        raise ValueError("Historical dataset changed")
    admitted = {r["uid"] for r in audit["source_checks"]}
    inventory = [s for s in read(dataset)["stages"] if s["uid"] in admitted]
    summary = dict(admitted_stages=len(inventory), dates=sorted({s["date"] for s in inventory}),
        flow_pairs=[dict(q1=q1, q2=q2, stages=n) for (q1, q2), n in sorted(Counter((s["q1"], s["q2"]) for s in inventory).items())],
        historical_model_scores=audit["summary"], pair_exclusions=audit["pair_exclusions"],
        dataset_sha256=sha(dataset), audit_sha256=sha(audit_path),
        physical_units="pixels; no cross-acquisition micrometre conversion", new_capture_justified_by_this_audit=False,
        note="Existing response evidence retained; no assumption that a new image model transfers to all historical optical conditions.")
    write(output/"historical_reuse.json", summary)
    write(output/"historical_inventory.json", inventory)
    print(f"Historical reuse: {len(inventory)} admitted stages, {len(summary['flow_pairs'])} flow combinations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--holdout-runs", nargs="+", default=["G1_40_50_remeasure02", "G3_S90_retry02"])
    args = parser.parse_args()
    run(args.root, args.output, set(args.holdout_runs))
