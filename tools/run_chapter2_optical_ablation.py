"""Replay all optical ablations on frozen original-image references."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from backend.vision.default_recognition import _sha, load_yolo_bundle
from backend.vision.dino_gray_review import DinoGrayReviewer
from backend.vision.recognition_scoring import aggregate
from backend.vision.route1_recognition import Route1Optics, Route1RecognitionSession
from tools.benchmark_chapter2_recognition import archive_frame, phase_regions, read, score_frame, write
from tools.benchmark_chapter2_route1_dino import create_cohorts, fallback_gray, fit_bank


FULL = Route1Optics()
ARMS = {
    "previous_route": None,
    "full": FULL,
    "without_yolo": replace(FULL, yolo=False),
    "without_cnn": replace(FULL, cnn=False),
    "without_cnn_supplements": replace(FULL, cnn_supplements=False),
    "without_endpoint_refinement": replace(FULL, refine_endpoints=False),
    "without_dino_hold_gray": replace(FULL, dino=False),
}


def frozen_rows(path, receipt, key):
    if _sha(path) != read(path.with_name(receipt))[key]:
        raise ValueError(f"Reference manifest changed after freezing: {path}")
    return read(path)


def cohorts(args):
    frozen_rows(args.pilot, "reference_freeze.json", "frozen_labels_sha256")
    frozen_rows(args.bootstrap, "bootstrap_reference_freeze.json", "references_sha256")
    extra = frozen_rows(args.extra, "reference_freeze.json", "frozen_labels_sha256")
    by_chip = defaultdict(list)
    for row in extra:
        by_chip[row["chip_group"]].append(row)
    known = read(args.archive / "known.json")
    result = create_cohorts(args.archive, args.pilot, args.bootstrap)
    result.pop("candidate_day_20261105")
    for chip, additional in by_chip.items():
        if chip in result:
            flow, startup, scored = result[chip]
        else:
            flow = additional[0]["flow_direction"]
            startup = [r for r in known if r["chip_group"] == chip and r.get("q1") == 30
                       and r.get("references") and not r.get("partial_positive") and r.get("session")]
            scored = []
        if any(row["flow_direction"] != flow for row in additional):
            raise ValueError(f"Conflicting flow direction in {chip}")
        result[chip] = flow, startup, [*scored, *additional]
    return result, {r["source_sha256"] for r in extra}


def replay(detector, sessions, row):
    gray = archive_frame(row)
    t0 = perf_counter()
    prepared = detector.prepare(gray, ignored_ranges=row["ignored_ranges"])
    prepare_ms = (perf_counter() - t0) * 1000
    outputs = {}
    reviews = {}
    for name, session in sessions.items():
        t0 = perf_counter()
        result = session.review(gray, prepared)
        outputs[name] = result["intervals"]
        reviews[name] = dict(
            candidates=result["candidate_reviews"], calls=result["model_calls"],
            review_ms=(perf_counter() - t0) * 1000,
        )
    trace = reviews["full"]["candidates"]
    pool = [list(d["interval"]) for d in trace]
    labels = score_frame(row, gray.shape[1], pool, None)["labels"]
    fixed = dict(zip(map(tuple, pool), labels, strict=True))
    for candidate, label in zip(trace, labels, strict=True):
        candidate["reference_label"] = label
    if reviews["full"]["calls"]["dino_candidates"] != sum(d["dino_invoked"] for d in trace):
        raise ValueError("DINO trace and inference counts differ")
    if any(d["dino_invoked"] and d["hard_filament_evidence"] for d in trace):
        raise ValueError("A hard filament decision reached the deep reviewer")
    bypass = reviews["without_dino_hold_gray"]["candidates"]
    if pool != [list(d["interval"]) for d in bypass]:
        raise ValueError("DINO arms must share exactly the same proposal pool")
    outputs["without_dino_open_gray"] = [
        list(d["interval"]) for d in bypass
        if d["final_size_feedback_eligible"] or (
            fallback_gray(d) and d["final_status"] != "held_channel_span_out_of_prior"
        )
    ]
    same_pool = {"full", "without_dino_hold_gray", "without_dino_open_gray"}
    scored = {
        name: score_frame(row, gray.shape[1], pairs, None, fixed_labels=fixed if name in same_pool else None)
        for name, pairs in outputs.items()
    }

    # Establish one match using the raw anchor, then compare both endpoints on
    # that same complete droplet even when the final phase gate holds it.
    anchor = [d["anchor_interval"] for d in trace]
    bounded = {tuple(d["anchor_interval"]): list(d["interval"]) for d in trace}
    paired = [
        dict(reference=m["reference"], raw=m["prediction"], refined=bounded[tuple(m["prediction"])])
        for m in score_frame(row, gray.shape[1], anchor, None)["score"]["matches"]
    ]
    return dict(
        id=row["id"], day=row["day"], source=row["source"], source_sha256=row["source_sha256"],
        view_sha256=row["view_sha256"], references=row["references"], phase_regions=phase_regions(row),
        endpoint_uncertainty_px=row.get("endpoint_uncertainty_px"), prepare_ms=prepare_ms,
        partial_positive=row.get("partial_positive", False), arms=scored, reviews=reviews,
        paired_endpoints=paired,
    )


def summarize(rows):
    complete_frames = [row for row in rows if not row["partial_positive"]]
    if not complete_frames:
        return dict(frames=len(rows), scored_frames=0)
    arms = {}
    for name in complete_frames[0]["arms"]:
        scored = [r["arms"][name] for r in complete_frames]
        arms[name] = dict(
            **aggregate([s["score"] for s in scored]),
            submitted_by_label=dict(Counter(label for s in scored for label in s["labels"])),
            contaminated_frames=sum(s["bad"] > 0 for s in scored),
            unknown_feedback_frames=sum(s["unknown"] > 0 for s in scored),
            clean_length_frames=sum(s["clean_length"] for s in scored),
            reference_frames=sum(s["frame_reference"] for s in scored),
        )
    # Approximate phase annotations still contribute to phase scoring. Endcap
    # errors on this subset are shown separately from existing reference labels.
    endpoint_metrics = {}
    for name, approximate in (("original_reference", False), ("approximate_reference", True)):
        pairs = [p for row in complete_frames if bool(row["endpoint_uncertainty_px"]) == approximate
                 for p in row["paired_endpoints"]]
        if not pairs:
            continue
        endpoint_metrics[name] = {}
        for arm in ("raw", "refined"):
            cap_errors = [abs(a - b) for p in pairs for a, b in zip(p[arm], p["reference"], strict=True)]
            span_errors = [100 * abs(np.ptp(p[arm]) / np.ptp(p["reference"]) - 1) for p in pairs]
            endpoint_metrics[name][arm] = dict(
                pairs=len(pairs), cap_mae_px=float(np.mean(cap_errors)), axial_p95_pct=float(np.percentile(span_errors, 95)),
            )
    trace = [d for r in complete_frames for d in r["reviews"]["full"]["candidates"]]
    actual = [d for d in trace if d["dino_invoked"]]
    dino = defaultdict(Counter)
    for candidate in actual:
        counts = dino[candidate["reference_label"]]
        counts["called"] += 1
        counts["accepted"] += int(candidate["final_size_feedback_eligible"])
        counts["clean_without_review"] += int(candidate["category"] == "clean_intact_droplet")
    phase_reference_frames = Counter(
        label for row in complete_frames for label in {phase[2] for phase in row["phase_regions"]}
    )
    return dict(
        frames=len(rows), scored_frames=len(complete_frames), arms=arms, paired_endpoints=endpoint_metrics,
        phase_reference_frames=dict(phase_reference_frames),
        dino_actual_by_label=dict(dino), dino_candidate_calls=len(actual), candidates=len(trace),
        dino_invocation_fraction=len(actual) / len(trace) if trace else None,
        hard_filament_holds=sum(d["hard_filament_evidence"] for d in trace),
        cnn_candidates=sum(d["proposal_source"] == "cnn" for d in trace),
        cnn_complete_submitted=sum(d["proposal_source"] == "cnn" and d["reference_label"] == "complete"
                                   and d["final_size_feedback_eligible"] for d in trace),
        prepare_median_ms=float(np.median([r["prepare_ms"] for r in rows])),
        full_frame_median_ms=float(np.median([
            r["prepare_ms"] + r["reviews"]["full"]["review_ms"] for r in rows
        ])),
    )


def assess(core, core_by_chip, holdout):
    """Report the originally separated stage objectives and worst-chip checks."""
    a = core["arms"]
    full = a["full"]
    previous = a["previous_route"]
    endpoint = core["paired_endpoints"]["original_reference"]
    by_chip = {}
    for chip, group in core_by_chip.items():
        panel = group["arms"]
        e = group["paired_endpoints"]["original_reference"]
        by_chip[chip] = dict(
            paired_endpoints=e["raw"]["pairs"],
            endpoint_p95_before=e["raw"]["axial_p95_pct"],
            endpoint_p95_after=e["refined"]["axial_p95_pct"],
            contamination_full=panel["full"]["contaminated_frames"],
            contamination_before=panel["previous_route"]["contaminated_frames"],
            complete_full=panel["full"]["matched"],
            complete_before=panel["previous_route"]["matched"],
            clean_length_full=panel["full"]["clean_length_frames"],
            clean_length_before=panel["previous_route"]["clean_length_frames"],
        )
    raw_worst = max(c["endpoint_p95_before"] for c in by_chip.values())
    refined_worst = max(c["endpoint_p95_after"] for c in by_chip.values())
    checks = dict(
        yolo=(full["matched"] > a["without_yolo"]["matched"]
              and full["contaminated_frames"] <= a["without_yolo"]["contaminated_frames"]),
        cnn=(full["matched"] > a["without_cnn"]["matched"]
             and full["contaminated_frames"] <= a["without_cnn"]["contaminated_frames"]
             and core["cnn_complete_submitted"] > 0),
        paired_endpoints=(endpoint["refined"]["cap_mae_px"] < endpoint["raw"]["cap_mae_px"]
                          and endpoint["refined"]["axial_p95_pct"] < endpoint["raw"]["axial_p95_pct"]
                          and refined_worst < raw_worst
                          and all(c["endpoint_p95_after"] <= c["endpoint_p95_before"]
                                  for c in by_chip.values())),
        dino=(full["matched"] > a["without_dino_hold_gray"]["matched"]
              and full["contaminated_frames"] < a["without_dino_open_gray"]["contaminated_frames"]
              and sum(holdout["dino_actual_by_label"].get(label, {}).get("accepted", 0)
                      for label in ("roi_truncated", "unbroken_filament", "other_unmatched")) == 0),
        whole_chain=(full["contaminated_frames"] < previous["contaminated_frames"]
                     and full["unknown_feedback_frames"] <= previous["unknown_feedback_frames"]
                     and full["matched"] > previous["matched"]
                     and full["clean_length_frames"] > previous["clean_length_frames"]
                     and all(c["complete_full"] >= c["complete_before"]
                             and c["contamination_full"] <= c["contamination_before"] for c in by_chip.values())),
    )
    return dict(
        all_offline_checks_met=all(checks.values()), checks=checks, core_by_chip=by_chip,
        worst_chip_axial_p95_pct=dict(raw=raw_worst, refined=refined_worst),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "bundle", "pilot", "bootstrap", "extra", "head", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    groups, extra_hashes = cohorts(args)
    model, model_hashes = load_yolo_bundle(args.bundle)
    bundle = read(args.bundle)
    reviewer = DinoGrayReviewer(
        args.head, backbone_sha256=bundle["components"]["dino_backbone"]["sha256"],
        image_size=model.classifier.encoder.image_size, corroborate=True,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    code = [
        "tools/run_chapter2_optical_ablation.py", "tools/benchmark_chapter2_recognition.py",
        "tools/benchmark_chapter2_route1_dino.py", "backend/vision/yolo_recognition.py",
        "backend/vision/route1_recognition.py", "backend/vision/per_chip_anomaly_dino.py",
        "backend/vision/dino_gray_review.py", "backend/vision/special_case_gate.py",
        "backend/vision/endpoint_shadow.py", "backend/vision/reference_endpoints.py",
        "backend/vision/recognition_scoring.py",
    ]
    write(args.output / "protocol.json", dict(
        code_sha256={name: _sha(root / name) for name in code},
        arguments={name: str(path) for name, path in vars(args).items()},
        inputs={str(path): _sha(path) for path in (
            args.pilot, args.bootstrap, args.extra, args.archive / "known.json",
            args.archive / "genuine_new_source/frozen_labels.json",
        )},
        model_hashes=model_hashes, dino_head_sha256=_sha(args.head),
        dino_shared_training_days=reviewer.metadata["training_days"],
        dino_threshold_selection_days=reviewer.metadata["threshold_selection_days"],
        optical_training=bundle.get("training"),
        arms={**{name: asdict(arm) if arm is not None else None for name, arm in ARMS.items()},
              "without_dino_open_gray": "physical blockers only"},
        fixed_pool_control="without_dino_open_gray treats revisable cases as complete",
        startup="per-chip label-reviewed separate source frames",
        forward="YOLO, CNN and endpoint model are computed once; each arm uses only its enabled stage outputs",
        scope="Retrospective optical ablation after implementation debugging; evaluation days are separate "
              "from the recorded shared component fitting, with same-chip startup banks from distinct frames.",
        hardware_operations=0, physical_size_qualification=False,
    ))
    summary = {}
    core = []
    core_by_chip = {}
    extension = []
    all_holdout_days = []
    training_hashes = set(reviewer.metadata["fit_source_sha256"] + reviewer.metadata["select_source_sha256"])
    for chip, (flow, startup, held) in groups.items():
        held_hashes = {r["source_sha256"] for r in held}
        if (len(held_hashes) != len(held) or held_hashes & {r["source_sha256"] for r in startup}
                or held_hashes & training_hashes):
            raise ValueError(f"Duplicate or leaked scoring source in {chip}")
        bank, startup_meta = fit_bank(model, chip, flow, startup)
        if bank is None:
            raise ValueError(f"Insufficient startup references for {chip}")
        detector = model.new_session()
        detector.metadata["flow_direction"] = flow
        sessions = {name: Route1RecognitionSession(detector, bank, reviewer, optics=arm)
                    for name, arm in ARMS.items()}
        records = [replay(detector, sessions, row) for row in held]
        core_rows = [r for r in records if r["source_sha256"] not in extra_hashes]
        core.extend(core_rows)
        if core_rows:
            core_by_chip[chip] = summarize(core_rows)
        extension.extend(r for r in records if r["source_sha256"] in extra_hashes)
        all_holdout_days.extend(r for r in records if r["day"] in ("20261119", "20261127"))
        summary[chip] = summarize(records)
        write(args.output / f"{chip}.json", dict(
            flow_direction=flow, startup=startup_meta, summary=summary[chip], records=records,
        ))
        print(chip, len(records), flush=True)
    core_summary = summarize(core)
    holdout_summary = summarize(all_holdout_days)
    write(args.output / "summary.json", dict(
        frozen_core=core_summary, additional_phase_frames=summarize(extension),
        holdout_days_with_extension=holdout_summary, by_chip=summary,
        evaluation=assess(core_summary, core_by_chip, holdout_summary),
        selection_day="20261126",
    ))


if __name__ == "__main__":
    main()
