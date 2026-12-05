"""Validate Route 1 repairs through the normal recognition session on archived originals."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import torch

from backend.vision.default_recognition import _sha, load_yolo_bundle
from backend.vision.dino_gray_review import DinoGrayReviewer
from backend.vision.route1_recognition import Route1Optics, Route1RecognitionSession
from backend.vision.route1_endpoint_model import JointEndpointRefiner
from tools.benchmark_chapter2_recognition import archive_frame, read, score_frame, selected_cnn, selected_yolo, write
from tools.benchmark_chapter2_route1_dino import (
    acquisition_sequence, dino_component_intervals, fit_bank, ordered_view_rows, score_fixed_dino_pool,
)
from tools.chapter2_review_metrics import paired_submissions, strict_metrics
from tools.run_chapter2_optical_ablation import cohorts


def summarize(rows):
    out = {}
    for arm in rows[0]["arms"]:
        scored = [(r["arms"][arm], r["exact"]) for r in rows]
        out[arm] = dict(
            detected=sum(x["score"]["matched"] for x, _ in scored),
            references=sum(x["score"]["reference_count"] for x, _ in scored),
            bad_frames=sum(bool(x["bad"]) for x, _ in scored),
            **strict_metrics(scored),
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("core", "expanded", "audit", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--endpoint", type=Path, help="Frozen joint-endpoint report with bundled weights")
    parser.add_argument("--endpoint-holdout", action="store_true", help="Use outer-fold weights on endpoint development days")
    parser.add_argument("--dino-ablation", action="store_true", help="Compare DINO with unchanged proposals and optical gates")
    parser.add_argument("--ordered-background", action="store_true", help="Use recorded previous frames and pair with background off")
    parser.add_argument("--stage-ablation", action="store_true", help="Also turn off YOLO, CNN or the initial endpoint stage individually")
    parser.add_argument("--dual-endcaps", action="store_true", help="Test optical corroboration of two independently supported menisci")
    parser.add_argument("--dino-head-experiment", type=Path, help="Compare a frozen task-head training report")
    parser.add_argument("--include-core", action="store_true", help="Replay the frozen core cohorts separately")
    parser.add_argument("--alternate-yolo", type=Path, help="Frozen candidate YOLO bundle for a weights-only comparison")
    args = parser.parse_args()
    if args.endpoint_holdout and not args.endpoint:
        parser.error("--endpoint-holdout requires --endpoint")
    previous = read(args.core / "protocol.json")
    expanded = read(args.expanded / "protocol.json")
    source_manifest = args.expanded / "frozen_groups.json"
    if _sha(source_manifest) != expanded["frozen_groups_sha256"]:
        raise ValueError("Scoring manifest changed")
    bundle, head = (Path(previous["arguments"][key]) for key in ("bundle", "head"))
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model, hashes = load_yolo_bundle(bundle)
    if hashes != previous["model_hashes"] or _sha(head) != previous["dino_head_sha256"]:
        raise ValueError("Archived optical weights changed")
    if args.dino_head_experiment:
        training = read(args.dino_head_experiment)
        head = args.dino_head_experiment.with_name("dino_gray_head.npz")
        if _sha(head) != training["weight_sha256"] or training["deployment_approved"]:
            raise ValueError("Experimental DINO head differs from the frozen evaluation bundle")
    scopes = ("expanded", "core") if args.include_core else ("expanded",)
    groups = {
        (scope, path.stem.removeprefix(f"{scope}_")): {r["source_sha256"]: r for r in read(path)["records"]}
        for scope in scopes for path in args.audit.glob(f"{scope}_*.json")
    }
    jobs = [dict(group, scope="expanded") for group in read(source_manifest)]
    if args.include_core:
        for path, digest in previous["inputs"].items():
            if _sha(Path(path)) != digest:
                raise ValueError(f"Core reference manifest changed: {path}")
        core, _ = cohorts(SimpleNamespace(**{key: Path(value) for key, value in previous["arguments"].items()}))
        jobs.extend(dict(scope="core", chip=chip, flow=flow, startup=start, scoring=score)
                    for chip, (flow, start, score) in core.items())
    controls = ("previous", "current", "joint_gap_body_and_endcaps")
    reviewer = DinoGrayReviewer(
        head, backbone_sha256=read(bundle)["components"]["dino_backbone"]["sha256"],
        image_size=model.classifier.encoder.image_size, corroborate=True,
        oil_gap_evidence="dual_endcaps" if args.dual_endcaps else "corroborated", guard_weak_body=True,
    )
    endpoint_refiner = None
    held_models = {}
    components = read(bundle)["components"]
    if args.endpoint:
        report = read(args.endpoint)
        if report["upstream_weights"] != hashes:
            raise ValueError("The joint endpoint experiment requires all of its original upstream weights")

        def open_endpoint(filename, expected_hash):
            endpoint_path = args.endpoint.with_name(filename)
            if _sha(endpoint_path) != expected_hash:
                raise ValueError("Joint endpoint weights changed after fitting")
            return JointEndpointRefiner(endpoint_path, yolo_sha256=components["yolo_model"]["sha256"],
                                        cnn_sha256=components["cnn_model"]["sha256"])

        endpoint_refiner = open_endpoint("joint_endpoint.npz", report["model_sha256"])
        if args.endpoint_holdout:
            for day, fold in report["nested_holdout"].items():
                if day in fold["training_days"]:
                    raise ValueError("The scored day is in the declared endpoint fold")
                held_models[day] = open_endpoint(fold["model_file"], fold["model_sha256"])
            if set(held_models) != set(report["source_hashes_by_day"]):
                raise ValueError("An endpoint training day has no outer-held weights")
    alternate = alternate_sources = None
    if args.alternate_yolo:
        comparison = read(args.alternate_yolo)["components"]
        if comparison["cnn_model"] != components["cnn_model"] or comparison["dino_backbone"] != components["dino_backbone"]:
            raise ValueError("The YOLO-only comparison requires identical CNN and DINO weights")
        alternate, alternate_sources = load_yolo_bundle(args.alternate_yolo)
        alternate.mlp = model.mlp
        alternate.parameters.update(model.parameters)
    args.output.mkdir(parents=True, exist_ok=False)
    by_chip = defaultdict(list)
    for group in jobs:
        scope, chip, flow = group["scope"], group["chip"], group["flow"]
        bank, _ = fit_bank(model, chip, flow, group["startup"])
        detector = model.new_session()
        detector.metadata["flow_direction"] = flow
        session = Route1RecognitionSession(
            detector, bank, reviewer,
            optics=Route1Optics(cnn_endcap_guard=True, adaptive_endcap_evidence=True,
                                temporal_background=args.ordered_background),
        )
        without_background = Route1RecognitionSession(
            detector, bank, reviewer, optics=replace(session.optics, temporal_background=False),
        ) if args.ordered_background else None
        alternatives = {
            name: Route1RecognitionSession(detector, bank, reviewer, optics=replace(session.optics, **options))
            for name, options in (
                ("adaptive_no_yolo", {"yolo": False}),
                ("adaptive_no_cnn", {"cnn": False}),
                ("adaptive_no_cnn_supplements", {"cnn_supplements": False}),
                ("adaptive_no_initial_endpoint", {"refine_endpoints": False}),
                ("adaptive_no_cnn_gate_evidence", {"cnn_gate_evidence": False}),
                ("adaptive_legacy_neck_override", {"isolated_neck_override": True}),
            )
        } if args.stage_ablation else {}
        separated = {}
        compare = None
        if alternate is not None:
            different_detector = alternate.new_session()
            different_detector.metadata["flow_direction"] = flow
            compare = Route1RecognitionSession(different_detector, bank, reviewer, optics=session.optics)
        for row in (ordered_view_rows(group["scoring"]) if args.ordered_background else group["scoring"]):
            actual = groups[scope, chip][row["source_sha256"]]
            gray = archive_frame(row)
            prepared = session.prepare(gray, ignored_ranges=row["ignored_ranges"])
            sequence = acquisition_sequence(row) if args.ordered_background else None

            def replay(arm):
                if sequence is None:
                    return arm.review(gray, prepared)
                return arm.review_ordered(gray, prepared, capture_id=sequence[0], frame_number=sequence[1])

            output = replay(session)
            if output["control_authorized"]:
                raise ValueError("Historical optical replay cannot authorize control")
            arms = {arm: actual["arms"][arm] for arm in controls}
            arms["adaptive"] = score_frame(row, gray.shape[1], output["intervals"], None)
            if without_background is not None:
                without = replay(without_background)
                arms["adaptive_no_background"] = score_frame(row, gray.shape[1], without["intervals"], None)
            for name, control in alternatives.items():
                ablated = replay(control)
                arms[name] = score_frame(row, gray.shape[1], ablated["intervals"], None)
            if args.stage_ablation:
                entries = [(f"yolo_entry_{level:.2f}", selected_yolo(prepared, level)) for level in (.75, .25, .10)]
                for name, proposals in [*entries, ("cnn_entry", selected_cnn(prepared, .30))]:
                    arms[name] = score_frame(row, gray.shape[1], [c["interval"] for c in proposals], None)
            if args.dino_ablation:
                fixed = score_fixed_dino_pool(row, gray.shape[1], output["candidate_reviews"])
                arms["adaptive_no_dino"] = fixed["physics_hold_gray"]
                arms["adaptive_open_gray"] = fixed["physics_open_gray"]
                arms["adaptive"] = fixed["physics_chip_dino_and_trained_head"]
                for name, proposals in dino_component_intervals(output["candidate_reviews"], reviewer.thresholds).items():
                    arms[f"dino_{name}"] = score_frame(row, gray.shape[1], proposals, None, prefer_cardinality=True)
            endpoint_trace = None
            endpoint_scope = None
            if endpoint_refiner is not None:
                key = row["day"] if row["day"] in held_models else "all_fit_days"
                if key not in separated:
                    separated[key] = Route1RecognitionSession(
                        detector, bank, reviewer, optics=session.optics,
                        endpoint_refiner=held_models.get(key, endpoint_refiner),
                    )
                endpoint_scope = ("nested_held_day" if key in held_models else
                                  "development_day" if row["day"] in report["source_hashes_by_day"] else "outside_endpoint_fit_days")
                split = replay(separated[key])
                detected_rows = [c for c in split["candidate_reviews"] if "measurement_status" in c]
                geometry_anchors = [c["detection_interval"] for c in detected_rows]
                arms["joint_proposed_geometry"] = score_frame(
                    row, gray.shape[1], [c["proposed_measurement_interval"] for c in detected_rows], None,
                    association_intervals=geometry_anchors,
                )
                arms["joint_raw_geometry"] = score_frame(
                    row, gray.shape[1], geometry_anchors, None, association_intervals=geometry_anchors,
                )
                qualified_anchors = [c["detection_interval"] for c in split["candidate_reviews"]
                                     if c.get("measurement_status") == "qualified_optical_size"]
                arms["joint_measurable"] = score_frame(
                    row, gray.shape[1], split["intervals"], None, association_intervals=qualified_anchors,
                )
                arms["joint_raw_matched_qualification"] = score_frame(
                    row, gray.shape[1], qualified_anchors, None, association_intervals=qualified_anchors,
                )
                if args.dino_ablation:
                    fixed_joint = score_fixed_dino_pool(row, gray.shape[1], split["candidate_reviews"])
                    arms["joint_detected"] = fixed_joint["physics_chip_dino_and_trained_head"]
                    arms["joint_hold_gray"] = fixed_joint["physics_hold_gray"]
                    arms["joint_open_gray"] = fixed_joint["physics_open_gray"]
                else:
                    arms["joint_detected"] = score_frame(row, gray.shape[1], geometry_anchors, None)
                endpoint_trace = split["candidate_reviews"]
            if compare is not None:
                alternate_prepared = compare.prepare(gray, ignored_ranges=row["ignored_ranges"])
                fine = (compare.review(gray, alternate_prepared) if sequence is None else
                        compare.review_ordered(gray, alternate_prepared, capture_id=sequence[0], frame_number=sequence[1]))
                arms["alternate_yolo_only_change"] = score_frame(row, gray.shape[1], fine["intervals"], None)
            by_chip[scope, chip].append(dict(
                id=row["id"], source=row["source"], source_sha256=row["source_sha256"],
                exposure=actual.get("exposure"), exact=actual["exact_reference"], arms=arms,
                trace=output["candidate_reviews"], calls=output["model_calls"], endpoint_trace=endpoint_trace,
                endpoint_scope=endpoint_scope, ordered_acquisition=sequence,
            ))
    by_scope = defaultdict(list)
    summaries = defaultdict(dict)
    for (scope, chip), rows in by_chip.items():
        by_scope[scope].extend(rows)
        scores = summarize(rows)
        if args.dino_ablation:
            counts = [scores[k]["detected"] for k in ("adaptive_no_dino", "adaptive", "adaptive_open_gray")]
            if counts != sorted(counts):
                raise ValueError(f"DINO pool is asymmetric for {chip}")
        summaries[scope][chip] = scores
        filename = f"{scope}_{chip}.json" if scope == "core" else f"{chip}.json"
        write(args.output / filename, dict(summary=scores, rows=rows))
        adaptive = scores["adaptive"]
        print(scope, chip, adaptive["detected"], adaptive["bad_frames"], adaptive["strict_clean_frames"], flush=True)
    records = by_scope["expanded"]
    by_endpoint_scope = defaultdict(list)
    by_exposure = defaultdict(list)
    for row in records:
        by_exposure[row["exposure"]].append(row)
        if row["endpoint_scope"] is not None:
            by_endpoint_scope[row["endpoint_scope"]].append(row)
    traces = [t for r in records for t in r["trace"] if t.get("supplemental_endcap_corroborated")]
    write(args.output / "summary.json", dict(
        pooled=summarize(records), by_chip=summaries["expanded"], frames=len(records),
        scored_view_groups=len(summaries["expanded"]),
        core=dict(pooled=summarize(by_scope["core"]), by_chip=summaries["core"],
                  approximate_geometry_by_chip={
                      chip: {arm: strict_metrics([(r["arms"][arm], False) for r in rows if not r["exact"]], exact_only=False)
                             for arm in rows[0]["arms"]}
                      for (scope, chip), rows in by_chip.items() if scope == "core"
                  }) if by_scope["core"] else None,
        by_exposure={scope: summarize(rows) for scope, rows in by_exposure.items()},
        by_endpoint_scope={scope: summarize(rows) for scope, rows in by_endpoint_scope.items()},
        dino_matched_comparison=paired_submissions(records, "adaptive_no_dino", "adaptive") if args.dino_ablation else None,
        dino_open_comparison=paired_submissions(records, "adaptive_open_gray", "adaptive") if args.dino_ablation else None,
        dino_symmetric_arms=dict(hold_gray_sym="adaptive_no_dino", open_gray_sym="adaptive_open_gray",
                                 full_dino="adaptive") if args.dino_ablation else None,
        dual_endcaps=args.dual_endcaps,
        ablation_scope="Common YOLO/CNN inference is reused; stage controls change which outputs are used, not compute time.",
        common_and_added=paired_submissions(records, "previous", "adaptive"),
        exact_common_and_added=paired_submissions([r for r in records if r["exact"]], "previous", "adaptive"),
        ordered_background=args.ordered_background,
        joint_proposed_geometry_scope="Endpoint geometry diagnostics before the independent qualification gate",
        weak_endcaps_corroborated=len(traces),
        outcomes=Counter(t["final_status"] for t in traces),
        weights=hashes, dino_head_sha256=_sha(head),
        alternate_yolo_bundle_sources=alternate_sources, joint_endpoint_report_sha256=_sha(args.endpoint) if args.endpoint else None,
        source_manifest_sha256=_sha(source_manifest),
        hardware_operations=0, prospective_validation=False,
    ))


if __name__ == "__main__":
    main()
