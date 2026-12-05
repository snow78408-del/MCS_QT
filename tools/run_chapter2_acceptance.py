"""Freeze the three-chip Chapter 2 optical protocol and replay labeled originals."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np

from backend.vision.ablation_diagnostics import MatchedDropletPair, signed_endpoint_error_summary
from backend.vision.default_recognition import _sha, bundle_sources, load_yolo_bundle
from backend.vision.dino_gray_review import DinoGrayReviewer
from backend.vision.recognition_scoring import aggregate
from backend.vision.route1_endpoint_model import JointEndpointRefiner, MAX_SHIFT_FRACTION
from backend.vision.route1_recognition import Route1Optics, Route1RecognitionSession, route1_proposal_inputs
from backend.vision.endpoint_review_policy import interval_review_status
from backend.vision.endpoint_shadow import bound_endpoint_proposals
from tools.benchmark_chapter2_recognition import (
    archive_frame, endpoint_pairs, read, score_frame, selected_cnn, selected_yolo, write,
)
from tools.benchmark_chapter2_route1_dino import acquisition_sequence, frame_replay, ordered_view_rows, separated_route_replay, summarize
from tools.chapter2_review_metrics import paired_submissions, strict_metrics


STRATA = ("routine", "low_contrast_or_wall_contact", "hard_phase")
CLASSES = ("unbroken_filament", "half_droplet", "occlusion")
FINAL_ARM = "physics_chip_dino_and_trained_head"
ROOT = Path(__file__).resolve().parents[1]


def freeze(args):
    if args.protocol.exists():
        raise FileExistsError(args.protocol)
    baseline, baseline_hashes = bundle_sources(args.baseline)
    candidate, candidate_hashes = bundle_sources(args.candidate)
    for module in ("dino_backbone", "yolo_model", "endpoint_mlp"):
        if baseline["components"][module] != candidate["components"][module]:
            raise ValueError(f"This protocol fixes the {module} weights across the two chains")
    development = [r for manifest in args.development for r in read(manifest)]
    sources = {**baseline_hashes, **candidate_hashes, str(args.dino_head.resolve()): _sha(args.dino_head)}
    used_hashes = {r["source_sha256"] for r in development}
    joint = None
    if args.joint_endpoint:
        report = read(args.joint_endpoint)
        model_path = args.joint_endpoint.with_name("joint_endpoint.npz").resolve()
        if report["upstream_weights"] != candidate_hashes or _sha(model_path) != report["model_sha256"]:
            raise ValueError("The joint endpoints and candidate upstream source hashes must match")
        with np.load(args.dino_head, allow_pickle=False) as arrays:
            head = json.loads(str(arrays["metadata"].item()))
        used_hashes.update(head["fit_source_sha256"])
        used_hashes.update(head["select_source_sha256"])
        used_hashes.update(source for rows in report["source_hashes_by_day"].values() for source in rows)
        sources.update({str(model_path): report["model_sha256"], str(args.joint_endpoint.resolve()): _sha(args.joint_endpoint)})
        joint = dict(path=str(model_path), oil_gap_evidence="dual_endcaps" if args.dual_endcaps else "corroborated")
    dependencies = [
        Path(__file__), ROOT / "tools/benchmark_chapter2_recognition.py",
        ROOT / "tools/benchmark_chapter2_route1_dino.py",
        ROOT / "tools/chapter2_review_metrics.py",
        *(ROOT / "backend/vision" / file for file in (
            "yolo_recognition.py", "dino_gray_review.py", "route1_recognition.py",
            "per_chip_anomaly_dino.py", "special_case_gate.py", "recognition_scoring.py",
            "route1_endpoint_model.py", "endpoint_shadow.py", "endpoint_review_policy.py",
        )),
    ]
    write(args.protocol, dict(
        schema="chapter2-three-chip-acceptance-v2", created_utc=datetime.now(timezone.utc).isoformat(),
        baseline=str(args.baseline.resolve()), candidate=str(args.candidate.resolve()),
        dino_head=str(args.dino_head.resolve()), source_hashes=sources,
        code_hashes={str(path): _sha(path) for path in dependencies},
        development_manifests={str(path): _sha(path) for path in args.development},
        development_source_hashes=sorted(used_hashes), joint_endpoint=joint,
        development_chip_ids=sorted({r["chip_group"] for r in development}),
        required_chip_count=3, min_frames_each_stratum=10, min_paired_endpoints=90,
        min_actual_noncomplete_gray_candidates=60, required_noncomplete_gray_classes=CLASSES,
        optical_length_tolerance=0.10, conditional_diameter_tolerance=0.01,
        per_chip_max_allowed_new_contaminated_frames=0, per_chip_max_allowed_lost_clean_frames=0,
        minimum_valid_worst_chip_p95_improvement=0, hardware_operations=0, physical_validation=False,
        strict_qualification=True, ordered_background=True,
        minimum_routine_per_stratum=10, minimum_pressure_frames=10,
        minimum_actual_pressure_candidates=45, minimum_newly_measured_accuracy=.80,
        score_direction="Treat missing reference-bearing frames as uncovered, preserve full raw observations.",
    ))
    print(f"Frozen optical protocol: {_sha(args.protocol)}")


def check_inputs(protocol, manifest, pilot):
    if protocol.get("schema") not in {"chapter2-three-chip-acceptance-v1", "chapter2-three-chip-acceptance-v2"}:
        raise ValueError("An explicit frozen Chapter 2 acceptance protocol is required")
    for name in ("source_hashes", "code_hashes", "development_manifests"):
        if any(_sha(Path(p)) != h for p, h in protocol[name].items()):
            raise ValueError(f"A frozen {name} entry changed")
    chips = manifest["chips"]
    ids = [row["chip_id"] for row in chips]
    if not ids or not all(ids) or len(ids) != len(set(ids)) or (not pilot and len(ids) != protocol["required_chip_count"]):
        raise ValueError("Three distinct chip identities required for formal evaluation")
    if not pilot and set(ids) & set(protocol["development_chip_ids"]):
        raise ValueError("A chip was previously used for development or diagnostic replay")
    images = []
    for chip in chips:
        flow = chip["flow_direction"]
        if flow not in ("right_to_left", "left_to_right"):
            raise ValueError("Document the raw-image flow direction for every chip")
        if not chip["startup"] or not chip["frames"]:
            raise ValueError("Each chip requires disjoint startup references and scored frames")
        for row in [*chip["startup"], *chip["frames"]]:
            if row["chip_group"] != chip["chip_id"] or row["flow_direction"] != flow:
                raise ValueError("Reference frame belongs to a different chip or view direction")
            images.append(row["source_sha256"])
        if not pilot:
            if (chip["pump_status"] != "verified_post_replacement" or not chip["identity_evidence"]
                    or not chip["geometry_evidence"] or not chip["blind_annotation_evidence"]):
                raise ValueError("Document chip, pump, view and blind raw annotation provenance")
            for row in chip["frames"]:
                if row.get("stratum") not in STRATA or row.get("partial_positive"):
                    raise ValueError("Each scored frame needs a stratum and full scoring scope")
                if "chapter2_phase_regions" not in row:
                    raise ValueError("Preserve each scored frame's reviewed noncomplete regions, including empty ones")
            if protocol["schema"].endswith("v2"):
                check_tracks(chip["frames"], protocol)
            elif any(Counter(r["stratum"] for r in chip["frames"])[name] < protocol["min_frames_each_stratum"]
                     for name in STRATA):
                raise ValueError("Each formal chip needs ten scored frames per stratum")
    if len(images) != len(set(images)):
        raise ValueError("Reference-bank and scored sources must all be distinct")
    if not pilot and set(images) & set(protocol["development_source_hashes"]):
        raise ValueError("Training, selection, or diagnostic source in a formal test")
    return chips


def check_tracks(rows, protocol):
    routine = [r for r in rows if r.get("track") == "routine"]
    pressure = [r for r in rows if r.get("track") == "pressure"]
    if len(routine) + len(pressure) != len(rows):
        raise ValueError("Every scored frame needs a routine or pressure track")
    counts = Counter(r["stratum"] for r in routine)
    if set(counts) != set(STRATA[:2]) or min(counts.values()) < protocol["minimum_routine_per_stratum"]:
        raise ValueError("Each chip needs ten routine and ten low-contrast or wall-contact originals")
    if any(not r.get("operator_exact") for r in routine):
        raise ValueError("Routine frames require operator-blind precise endpoints")
    if len(pressure) < protocol["minimum_pressure_frames"] or any(r["stratum"] != "hard_phase" for r in pressure):
        raise ValueError("Each chip needs at least ten original pressure frames")
    by_capture = {}
    for row in pressure:
        seq = acquisition_sequence(row)
        if seq is None:
            raise ValueError("Pressure frames need recorded capture identity and frame order")
        by_capture.setdefault(seq[0], []).append(seq[1])
    if any(b - a < 2 for ids in by_capture.values() for a, b in zip(sorted(ids), sorted(ids)[1:])):
        raise ValueError("Pressure frames must be nonadjacent")


def endpoints_on_fixed_anchors(model, rows, refiner=None):
    comparisons = {name: [] for name in ("raw", "single", "multi", "installed_mlp")}
    if refiner is not None:
        comparisons["joint_endpoint"] = []
    entry = {"yolo": [], "cnn": []}
    for row in rows:
        image = archive_frame(row)
        prepared = model.prepare(image, ignored_ranges=row["ignored_ranges"])
        anchors = [r["interval"] for r in selected_yolo(prepared, .25)]
        scored = score_frame(row, image.shape[1], anchors, None)["score"]
        entry["yolo"].append(scored)
        entry["cnn"].append(score_frame(
            row, image.shape[1], [r["interval"] for r in selected_cnn(prepared, .30)], None,
        )["score"])
        if refiner is not None and not (row.get("operator_exact") or row.get("endpoint_precision_qualified")):
            continue
        matches = scored["matches"]
        for match in matches:
            variants = endpoint_pairs(match["prediction"], prepared)
            for arm, key in (("raw", "anchor"), ("single", "single"), ("multi", "multi"), ("installed_mlp", "installed_mlp")):
                comparisons[arm].append(MatchedDropletPair(
                    *match["reference"], *variants[key], *match["prediction"],
                ))
        if refiner is not None and matches:
            raw = [m["prediction"] for m in matches]
            priors = [endpoint_pairs(pair, prepared)["installed_mlp"] for pair in raw]
            _, native = route1_proposal_inputs(prepared, model.parameters["variant"], .1)
            proposed, _ = refiner.predict(image, native, raw, priors)
            valid = []
            for anchor, proposed_pair in zip(raw, proposed, strict=True):
                pair = tuple(map(float, proposed_pair))
                in_scope = (pair[0] < pair[1] and interval_review_status(pair, image.shape[1], row["ignored_ranges"])
                            == "reviewable_candidate")
                valid.append(pair if in_scope else anchor)
            bounded = bound_endpoint_proposals(raw, valid, image.shape[1],
                                               max_shift_px=MAX_SHIFT_FRACTION * (image.shape[0] - 1))
            comparisons["joint_endpoint"].extend(
                MatchedDropletPair(*m["reference"], *pair, *m["prediction"])
                for m, pair in zip(matches, bounded, strict=True)
            )
    return ({arm: signed_endpoint_error_summary(pairs) for arm, pairs in comparisons.items()},
            {arm: aggregate(data) for arm, data in entry.items()})


def feedback_guard(candidate, baseline):
    return (
        candidate["strict_clean_frames"] >= baseline["strict_clean_frames"]
        and candidate["measurement_recall"] is not None and baseline["measurement_recall"] is not None
        and candidate["measurement_recall"] >= baseline["measurement_recall"]
        and candidate["zero_reference_submitted_frames"] == 0
        and candidate.get("bad_frames", 0) <= baseline.get("bad_frames", 0)
        and candidate["bad_or_unknown_frames"] <= baseline["bad_or_unknown_frames"]
    )


def qualification(summary, *, strict=False, minimum_new_accuracy=.80):
    groups = list(summary.values())
    feedback = all(r["candidate_total_feedback_guard"] for r in groups)
    pairs = [r["fixed_endpoint_comparison"] for r in groups]
    endpoint_arm = "joint_endpoint" if "joint_endpoint" in pairs[0] else "installed_mlp"
    enough_pairs = all(p["raw"]["count"] for p in pairs)
    clean = "strict_clean_frames" if strict else "clean_length_frames"
    if strict:
        feedback = all(feedback_guard(r["candidate"], r["baseline"]) for r in groups)
        cnn_ok = all(feedback_guard(r["cnn_only_change"], r["cnn_weight_control"]) for r in groups)
    else:
        cnn_ok = all(
            r["cnn_only_change"][clean] >= r["baseline"][clean]
            and r["cnn_only_change"]["contaminated_frames"] <= r["baseline"]["contaminated_frames"]
            and r["cnn_only_change"]["unknown_feedback_frames"] <= r["baseline"]["unknown_feedback_frames"]
            for r in groups
        )
    checks = dict(
        localization=all(r["candidate_entries"]["yolo"]["extra"] <= r["candidate_entries"]["cnn"]["extra"]
                         and r["candidate_entries"]["yolo"]["matched"] >= r["candidate_entries"]["cnn"]["matched"]
                         for r in groups)
        and any(r["candidate_entries"]["yolo"]["matched"] > r["candidate_entries"]["cnn"]["matched"] for r in groups),
        cnn=cnn_ok and sum(r["cnn_only_change"][clean] for r in groups)
        > sum(r.get("cnn_weight_control", r["baseline"])[clean] for r in groups),
        endpoint=bool(enough_pairs and all(
            p[endpoint_arm]["length_rel_p95"] <= p["raw"]["length_rel_p95"] for p in pairs
        ) and max(p[endpoint_arm]["length_rel_p95"] for p in pairs)
        < max(p["raw"]["length_rel_p95"] for p in pairs)),
        dino=all(
            r["dino_fixed_pool"][FINAL_ARM][clean]
            >= r["dino_fixed_pool"]["physics_hold_gray"][clean]
            and r["dino_fixed_pool"][FINAL_ARM]["contaminated_frames"]
            <= r["dino_fixed_pool"]["physics_open_gray"]["contaminated_frames"] for r in groups
        ) and sum(r["dino_fixed_pool"][FINAL_ARM]["contaminated_frames"] for r in groups)
        < sum(r["dino_fixed_pool"]["physics_open_gray"]["contaminated_frames"] for r in groups),
        whole_chain=feedback and sum(r["candidate"][clean] for r in groups)
        > sum(r["baseline"][clean] for r in groups),
    )
    if strict:
        added = [r["newly_measured_exact"] for r in groups]
        total = sum(r["matched"] for r in added)
        checks["newly_measured"] = bool(total and sum(r["within_10pct"] for r in added) / total >= minimum_new_accuracy)
        checks["whole_chain"] = checks["whole_chain"] and (
            sum(r["candidate"]["measurements"]["within_10pct"] for r in groups)
            > sum(r["baseline"]["measurements"]["within_10pct"] for r in groups)
        )
    return checks


def track_metrics(observations, comparisons):
    results = {}
    for track in ("routine", "pressure"):
        by_track = [r for r in observations if r["track"] == track]
        if not by_track:
            continue
        results[track] = {
            arm: strict_metrics((r["arms"][arm], r["exact_reference"]) for r in by_track)
            for arm in comparisons
        }
    return results


def run(args):
    protocol = read(args.protocol)
    chips = check_inputs(protocol, read(args.manifest), args.pilot)
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    baseline, _ = load_yolo_bundle(Path(protocol["baseline"]))
    candidate, _ = load_yolo_bundle(Path(protocol["candidate"]))
    bundle = read(Path(protocol["candidate"]))
    joint = protocol.get("joint_endpoint")
    strict = protocol.get("strict_qualification", False)
    temporal = protocol.get("ordered_background", False)
    components = bundle["components"]
    refiner = JointEndpointRefiner(Path(joint["path"]), yolo_sha256=components["yolo_model"]["sha256"],
                                   cnn_sha256=components["cnn_model"]["sha256"]) if joint else None
    head = DinoGrayReviewer(Path(protocol["dino_head"]),
                            backbone_sha256=components["dino_backbone"]["sha256"],
                            image_size=candidate.classifier.encoder.image_size, corroborate=True)
    candidate_head = DinoGrayReviewer(
        Path(protocol["dino_head"]), backbone_sha256=components["dino_backbone"]["sha256"],
        image_size=candidate.classifier.encoder.image_size, corroborate=True,
        oil_gap_evidence=joint["oil_gap_evidence"], guard_weak_body=True,
    ) if joint else head
    summary = {}
    for chip in chips:
        uid, flow = chip["chip_id"], chip["flow_direction"]
        reviewed = [(archive_frame(row), row["references"]) for row in chip["startup"]]
        results = {}
        frames = ordered_view_rows(chip["frames"]) if temporal else chip["frames"]
        variants = (("baseline", baseline), ("cnn_control", baseline), ("cnn_only", candidate), ("candidate", candidate))
        for name, model in variants:
            detector = model.new_session()
            detector.metadata["flow_direction"] = flow
            if name == "cnn_only":
                detector.parameters["variant"] = baseline.parameters["variant"]
            separated = joint and name != "baseline"
            route1 = Route1RecognitionSession.from_verified_references(
                detector, candidate_head if separated else head, chip_id=uid, frames=reviewed,
                optics=Route1Optics(cnn_endcap_guard=True, adaptive_endcap_evidence=True, temporal_background=temporal,
                                   refine_endpoints=False) if separated else None,
                endpoint_refiner=refiner if separated and name == "candidate" else None,
            )
            if separated:
                rows = [separated_route_replay(route1, row, sequence=acquisition_sequence(row) if temporal else None)
                        for row in frames]
            else:
                rows = [frame_replay(detector, row, route1.bank, flow, route1) for row in frames]
            for observed, reference in zip(rows, frames, strict=True):
                observed["exact_reference"] = bool(reference.get("operator_exact") or reference.get("endpoint_precision_qualified"))
                observed["track"] = reference.get("track", "pressure" if reference.get("stratum") == "hard_phase" else "routine")
            scored = summarize(rows)
            for arm, totals in scored["arms"].items():
                totals.update(strict_metrics((r["arms"][arm], r["exact_reference"]) for r in rows))
                totals["bad_frames"] = sum(bool(r["arms"][arm]["bad"]) for r in rows)
            results[name] = dict(frames=rows, scores=scored)
        endpoint, entries = endpoints_on_fixed_anchors(candidate, chip["frames"], refiner)
        control = results["baseline"]["scores"]["arms"][FINAL_ARM]
        scores = results["candidate"]["scores"]
        improved = scores["arms"]["joint_size_candidate" if joint else FINAL_ARM]
        blocked = Counter({
            label: vals["gray_pool"] for label, vals in scores["gray_candidates_by_label"].items() if label in CLASSES
        })
        final_rows = results["candidate"]["frames"]
        base_rows = results["baseline"]["frames"]
        extra = paired_submissions([
            {"arms": {"baseline": b["arms"][FINAL_ARM], "candidate": c["arms"]["joint_size_candidate" if joint else FINAL_ARM]}}
            for b, c in zip(base_rows, final_rows, strict=True) if c["exact_reference"]
        ], "baseline", "candidate")["new_only"]["candidate"]
        pressure_decisions = [d for r in final_rows if r["track"] == "pressure" for d in r["decisions"]
                              if d["reference_label"] in CLASSES]
        pressure = {}
        for label in CLASSES:
            actual = [d for d in pressure_decisions if d["reference_label"] == label]
            if actual:
                held = sum(not d["final_size_feedback_eligible"] for d in actual)
                pressure[label] = dict(candidates=len(actual), held=held, interception_rate=held / len(actual))
        summary[uid] = dict(
            baseline=control, candidate=improved, cnn_only_change=results["cnn_only"]["scores"]["arms"][FINAL_ARM],
            cnn_weight_control=results["cnn_control"]["scores"]["arms"][FINAL_ARM],
            matched_raw_geometry_control=results["cnn_only"]["scores"]["arms"][FINAL_ARM],
            dino_fixed_pool={
                key: scores["arms"][key] for key in ("physics_hold_gray", "physics_open_gray", FINAL_ARM)
            },
            noncomplete_gray_by_class=blocked, fixed_endpoint_comparison=endpoint, candidate_entries=entries,
            newly_measured_exact=extra, pressure_by_class=pressure,
            track_metrics=track_metrics(final_rows, scores["arms"]),
            candidate_total_feedback_guard=feedback_guard(improved, control) if strict else (
                improved["contaminated_frames"] <= control["contaminated_frames"]
                and improved["unknown_feedback_frames"] <= control["unknown_feedback_frames"]
                and improved["clean_length_frames"] >= control["clean_length_frames"]
            ),
        )
        write(args.output / f"chip_{len(summary):02d}.json", dict(chip_id=uid, arms=results))
    challenge = sum((Counter(r["noncomplete_gray_by_class"]) for r in summary.values()), Counter())
    pairs = sum(r["fixed_endpoint_comparison"]["raw"]["count"] for r in summary.values())
    enough = (pairs >= protocol["min_paired_endpoints"]
              and sum(challenge.values()) >= protocol["min_actual_noncomplete_gray_candidates"]
              and all(challenge[k] for k in CLASSES))
    pressure_total = sum(v["candidates"] for group in summary.values() for v in group["pressure_by_class"].values())
    if protocol["schema"].endswith("v2"):
        enough = pairs >= protocol["min_paired_endpoints"] and pressure_total >= protocol["minimum_actual_pressure_candidates"]
    outcomes = qualification(summary, strict=strict, minimum_new_accuracy=protocol.get("minimum_newly_measured_accuracy", .80))
    status = ("pilot_only" if args.pilot else "insufficient_evidence" if not enough
              else "optical_criteria_met" if all(outcomes.values()) else "optical_criteria_not_met")
    write(args.output / "summary.json", dict(
        status=status, evidence_denominators_met=enough, optical_criteria=outcomes, actual_noncomplete_gray=challenge,
        actual_pressure_candidates=pressure_total,
        baseline_scope="Historical chain for operational feedback; matched raw geometry and CNN-weight controls are separate.",
        paired_reference_endpoints=pairs, all_chips_feedback_guard_met=all(
            r["candidate_total_feedback_guard"] for r in summary.values()
        ), by_chip=summary, protocol_sha256=_sha(args.protocol), manifest_sha256=_sha(args.manifest),
        physical_validation=False, hardware_operations=0,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    commands = {name: sub.add_parser(name) for name in ("freeze", "run")}
    for name in ("baseline", "candidate", "dino-head", "protocol"):
        commands["freeze"].add_argument(f"--{name}", type=Path, required=True)
    commands["freeze"].add_argument("--development", type=Path, action="append", required=True)
    commands["freeze"].add_argument("--joint-endpoint", type=Path, help="Freeze a source-bound optical endpoint experiment")
    commands["freeze"].add_argument("--dual-endcaps", action="store_true", help="Freeze dual-endcap DINO corroboration")
    for name in ("protocol", "manifest", "output"):
        commands["run"].add_argument(f"--{name}", type=Path, required=True)
    commands["run"].add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if getattr(args, "dual_endcaps", False) and not args.joint_endpoint:
        parser.error("--dual-endcaps requires --joint-endpoint")
    {"freeze": freeze, "run": run}[args.command](args)


if __name__ == "__main__":
    main()
