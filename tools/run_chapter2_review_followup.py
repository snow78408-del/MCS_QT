"""Replay archived originals with fixed staged controls and stricter Chapter 2 scoring."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import copy
from pathlib import Path
import re
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from backend.vision.default_recognition import _sha, load_yolo_bundle
from backend.vision.dino_gray_review import DinoGrayReviewer
from backend.vision.per_chip_anomaly_dino import route1_dino_context, route1_review_frame
from backend.vision.route1_recognition import Route1Optics, route1_proposal_inputs
from backend.vision.special_case_gate import SpecialCaseGateConfig, supplemental_endcap_evidence
from backend.vision.yolo_recognition import overlap
from tools.benchmark_chapter2_recognition import archive_frame, endpoint_pairs, read, score_frame, selected_yolo, write
from tools.benchmark_chapter2_route1_dino import fit_bank
from tools.chapter2_review_metrics import paired_endpoint_report, paired_submissions, strict_metrics
from tools.run_chapter2_optical_ablation import cohorts


BASE = ("previous", "current")
VARIANTS = (
    "physics_hold_gray_keep_edge", "physics_open_gray_keep_edge", "memory_body_neck", "memory_neck",
    "trained_head_only", "memory_and_head_no_override", "current_without_isolated_neck_exception",
    "current_without_edge_review", "joint_gap", "weak_body_guard", "joint_gap_and_weak_body_guard",
)


def optical_reference_exact(row):
    return bool(row.get("operator_exact") or row.get("endpoint_precision_qualified"))


def dino_fixed_pool(record, geometry, reviewer, policies, *, ceiling):
    """Use the same actual features and physical dispositions in every DINO arm."""
    review = record["dino_gray_review"]
    if not record["dino_invoked"] or not review:
        return {name: record["final_size_feedback_eligible"] for name in VARIANTS}
    edge = review["edge_only"]
    local = SimpleNamespace(**record["dino_anomaly"])
    opinion = review["scores"]
    context = review["evidence"]
    connected = opinion["connected"] >= reviewer.thresholds["connected"]
    truncated = opinion["roi_truncated"] >= reviewer.thresholds["roi_truncated"]
    original_keep = record["final_size_feedback_eligible"]
    joint = route1_dino_context(
        record, record, policies["joint_gap"], resolve_conflicts=True, ceiling=ceiling, channel_span=geometry,
    )
    d = dict(
        physics_hold_gray_keep_edge=edge and original_keep,
        physics_open_gray_keep_edge=not edge or original_keep,
        memory_body_neck=not (local.body_anomalous or local.neck_anomalous),
        memory_neck=not local.neck_anomalous,
        trained_head_only=not (truncated or (connected and not edge)),
        memory_and_head_no_override=not reviewer.decide(
            local, opinion, decision=dict(context, clear_upstream_oil_gap=False), edge_only=edge,
        ),
        current_without_isolated_neck_exception=not reviewer.decide(
            local, opinion, decision=dict(context, isolated_neck_disagreement=False), edge_only=edge,
        ),
        current_without_edge_review=edge or original_keep,
        joint_gap=not policies["joint_gap"].decide(local, opinion, decision=joint, edge_only=edge),
        weak_body_guard=not policies["weak_body_guard"].decide(local, opinion, decision=context, edge_only=edge),
        joint_gap_and_weak_body_guard=not policies["joint_gap_and_weak_body_guard"].decide(
            local, opinion, decision=joint, edge_only=edge,
        ),
    )
    return d


def compare_endpoints(prepared, candidates, scored):
    anchors = {tuple(c["anchor_interval"]): c for c in candidates if c["proposal_source"] == "yolo"}
    raw_scored = score_frame(scored, prepared["native_shape"][1], list(anchors), None)
    result = []
    for m in raw_scored["score"]["matches"]:
        raw = m["prediction"]
        variants = endpoint_pairs(list(raw), prepared)
        result.append(dict(reference=m["reference"], raw=raw, local_mlp=variants["installed_mlp"],
                           cnn_multi=variants["multi"], fusion=anchors[tuple(raw)]["interval"]))
    return result


def _replay_one(gray, prepared, row, model, bank, reviewer, policies, gate):
    old, native = route1_proposal_inputs(prepared, model.parameters["variant"], .1)
    new, _ = route1_proposal_inputs(prepared, model.parameters["variant"], .1, optics=Route1Optics(), gray=gray)
    old_with_sources = [dict(c, proposal_source="yolo", anchor_interval=c["interval"]) for c in old]
    no_cnn_evidence = [
        {k: v for k, v in c.items() if k not in ("cnn_agreement", "cnn_body_probability")} for c in new
    ]

    def evaluate(pool, probability, span, conflict, *, ribbon=None):
        return route1_review_frame(
            gray, pool, cnn_prob_native=probability, ignored_ranges=row["ignored_ranges"],
            gate_config=gate, dino_bank=bank, dino_encoder=model.classifier.encoder,
            dino_gray_reviewer=reviewer, resolve_conflicting_evidence=conflict,
            resolve_ribbon_conflict=ribbon, expected_span_px_range=span,
        )

    calls = {
        "previous": evaluate(old, native, (18., 42.), False),
        "previous_span_only": evaluate(old, native, (20., 38.), False),
        "previous_conflicts_only": evaluate(old_with_sources, native, (18., 42.), True),
        "current_hard_ribbon": evaluate(new, native, (20., 38.), True, ribbon=False),
        "current_without_cnn_evidence": evaluate(no_cnn_evidence, None, (20., 38.), True),
        "current": evaluate(new, native, (20., 38.), True),
    }
    pools = {name: a["size_feedback_eligible_intervals"] for name, a in calls.items()}
    trace = calls["current"]["records"]
    full_candidates = [list(c["interval"]) for c in trace]
    labels = score_frame(row, gray.shape[1], full_candidates, None)["labels"]
    fixed = dict(zip(map(tuple, full_candidates), labels, strict=True))
    cnn_intervals = [c["interval"] for c in new if c["proposal_source"] == "cnn"]
    endcaps = dict(zip(map(tuple, cnn_intervals), supplemental_endcap_evidence(gray, cnn_intervals), strict=True))
    for cand, record in zip(new, trace, strict=True):
        record.update(proposal_source=cand["proposal_source"], anchor_interval=cand["anchor_interval"],
                      reference_label=fixed[tuple(record["interval"])])
        record["fixed_pool_arms"] = dino_fixed_pool(
            record, gray.shape[0] - 1, reviewer, policies, ceiling=gate.soft_filament_cnn_gap_ceiling,
        )
        cap_evidence = endcaps.get(tuple(record["interval"]))
        record["supplemental_endcaps"] = cap_evidence
        cap_supported = cap_evidence is None or cap_evidence["supported"]
        record["fixed_pool_arms"].update(
            cnn_endcaps=cap_supported and record["final_size_feedback_eligible"],
            joint_gap_body_and_endcaps=cap_supported and record["fixed_pool_arms"]["joint_gap_and_weak_body_guard"],
        )
    fixed_arms = (*VARIANTS, "cnn_endcaps", "joint_gap_body_and_endcaps")
    pools.update({name: [list(c["interval"]) for c in trace if c["fixed_pool_arms"][name]] for name in fixed_arms})
    for conf in (.10, .25, .75):
        pools[f"yolo_proposals_{conf:.2f}"] = [c["interval"] for c in selected_yolo(prepared, conf)]
    pools["cnn_supplement_proposals"] = [c["anchor_interval"] for c in new if c["proposal_source"] == "cnn"]
    results = {
        name: score_frame(row, gray.shape[1], pairs, None, fixed_labels=fixed if name in fixed_arms else None)
        for name, pairs in pools.items()
    }
    return dict(
        id=row["id"], day=row["day"], source_sha256=row["source_sha256"], source=row["source"],
        exact_reference=optical_reference_exact(row), arms=results, candidates=trace,
        endpoint_pairs=compare_endpoints(prepared, new, row),
        span_holds={name: not a["channel_span_within_prior"] for name, a in calls.items()},
    )


def summarize(rows):
    records = [r for r in rows if r["labeled"]]
    if not records:
        return {}
    result = {}
    for name in records[0]["arms"]:
        scored = [(row["arms"][name], row["exact_reference"]) for row in records]
        result[name] = dict(
            frames=len(scored), matched=sum(s["score"]["matched"] for s, _ in scored),
            references=sum(s["score"]["reference_count"] for s, _ in scored),
            contaminated_frames=sum(bool(s["bad"]) for s, _ in scored),
            unknown_frames=sum(bool(s["unknown"]) for s, _ in scored),
            **strict_metrics(scored),
        )
    return dict(arms=result, old_to_current=paired_submissions(records, *BASE),
                exact_old_to_current=paired_submissions([r for r in records if r["exact_reference"]], *BASE))


def change_without_cnn_supplements(before):
    new = before["arms"]["without_cnn_supplements"]["score"]["matches"]
    old = {tuple(m["reference"]) for m in before["arms"]["previous_route"]["score"]["matches"]}
    trace = {tuple(c["interval"]): c for c in before["reviews"]["without_cnn_supplements"]["candidates"]}
    return [
        dict(match=m, candidate=trace[tuple(m["prediction"])])
        for m in new if tuple(m["reference"]) not in old
    ]


def capture_meta(group):
    def frame_ids(rows):
        return sorted(int(m[1]) for r in rows if (m := re.search(r"_hw(\d+)", Path(r["source"]).stem)))

    startup, scoring = group["startup"], group["scoring"]
    ids = frame_ids(scoring)
    left_ids = frame_ids(startup)
    return dict(
        capture=group["capture"], reference_quality_counts=dict(Counter(r["reference_kind"] for r in scoring)),
        q1_startup=sorted({r["q1"] for r in startup if r.get("q1") is not None}),
        q1_scoring=sorted({r["q1"] for r in scoring if r.get("q1") is not None}),
        adjacent_scoring_gaps_hw_frames=np.diff(ids).tolist(),
        startup_hardware_ids=left_ids, scoring_hardware_ids=ids,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("core", "expanded", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    core_protocol = read(args.core / "protocol.json")
    expanded_protocol = read(args.expanded / "protocol.json")
    core_args = SimpleNamespace(**{k: Path(v) for k, v in core_protocol["arguments"].items()})
    expanded_groups = read(args.expanded / "frozen_groups.json")
    if _sha(args.expanded / "frozen_groups.json") != expanded_protocol["frozen_groups_sha256"]:
        raise ValueError("Expanded reference manifest changed")
    for path, digest in core_protocol["inputs"].items():
        if _sha(Path(path)) != digest:
            raise ValueError(f"Core reference manifest changed: {path}")
    core_groups, extras = cohorts(core_args)
    jobs = [
        dict(scope="core", chip=chip, flow=flow, startup=start, scoring=score,
             capture=str(Path(score[0]["source"]).parent.parent))
        for chip, (flow, start, score) in core_groups.items()
    ] + [dict(g, scope="expanded") for g in expanded_groups]
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model, hashes = load_yolo_bundle(core_args.bundle)
    if hashes != core_protocol["model_hashes"] or _sha(core_args.head) != core_protocol["dino_head_sha256"]:
        raise ValueError("Frozen weights changed")
    bundle = read(core_args.bundle)
    reviewer = DinoGrayReviewer(core_args.head, backbone_sha256=bundle["components"]["dino_backbone"]["sha256"],
                                image_size=model.classifier.encoder.image_size, corroborate=True)
    policies = {key: copy(reviewer) for key in ("joint_gap", "weak_body_guard", "joint_gap_and_weak_body_guard")}
    policies["joint_gap"].oil_gap_evidence = policies["joint_gap_and_weak_body_guard"].oil_gap_evidence = "corroborated"
    policies["weak_body_guard"].guard_weak_body = policies["joint_gap_and_weak_body_guard"].guard_weak_body = True
    banks = []
    grouped = defaultdict(list)
    reference_replays = {
        (scope, file.stem): {r["source_sha256"]: r for r in read(file)["records"]}
        for scope, src in (("core", args.core), ("expanded", args.expanded))
        for file in src.glob("*.json") if file.stem.startswith(("private_chip", "new_chip", "candidate_day"))
    }
    for group in jobs:
        bank, _ = fit_bank(model, group["chip"], group["flow"], group["startup"])
        if bank is None:
            raise ValueError("The archived startup bank was unavailable")
        gate = SpecialCaseGateConfig(flow_direction=group["flow"], primary_yolo_confidence=model.parameters["confidence"])
        idx = group["scope"], group["chip"]
        for row in group["scoring"]:
            gray = archive_frame(row)
            prepared = model.prepare(gray, ignored_ranges=row["ignored_ranges"])
            rec = _replay_one(gray, prepared, row, model, bank, reviewer, policies, gate)
            before = reference_replays[idx][row["source_sha256"]]
            for a, b in (("previous", "previous_route"), ("current", "full")):
                if rec["arms"][a]["proposals"] != before["arms"][b]["proposals"]:
                    raise ValueError(f"Archived control diverged on {row['id']}: {a}")
            rec.update(capture=group["capture"], exposure=before.get("exposure"),
                       labeled=not row.get("partial_positive", False), core_original=row["source_sha256"] not in extras,
                       rescued_without_cnn_supplements=change_without_cnn_supplements(before))
            grouped[idx].append(rec)
        banks.append(dict(chip=group["chip"], scope=group["scope"], **capture_meta(group)))
        print(*idx, len(group["scoring"]), flush=True)
    all_records = defaultdict(list)
    for (scope, chip), rows in grouped.items():
        all_records[scope].extend(rows)
        write(args.output / f"{scope}_{chip}.json", dict(summary=summarize(rows), records=rows))
    scoped = dict(
        core_29=[r for r in all_records["core"] if r["core_original"]],
        core_and_1119_difficult=[r for r in all_records["core"] if r["day"] in ("20261119", "20261127")],
        expanded=all_records["expanded"],
        expanded_no_recorded_development_overlap=[r for r in all_records["expanded"]
                                                  if r["exposure"] == "no_known_task_development_day_overlap"],
        nov5=grouped["expanded", "candidate_day_20261105"],
    )
    scopes = {}
    for name, rows in scoped.items():
        by_capture = defaultdict(list)
        for r in rows:
            if r["exact_reference"]:
                by_capture[str(Path(r["source"]).parent.parent)].extend(r["endpoint_pairs"])
        scopes[name] = dict(
            **summarize(rows), endpoint_breakdown=paired_endpoint_report({k:v for k,v in by_capture.items() if v}),
            span_holds=dict(Counter(key for r in rows for key, held in r["span_holds"].items() if held)),
        )
    write(args.output / "summary.json", dict(
        scopes=scopes, capture_meta=banks, previous_route_variant=model.parameters["variant"],
        component_lineage=expanded_protocol["lineage"], controlled_paths_match_frozen_baselines=True,
        evidence_hashes={
            str(f): _sha(f) for f in (
                args.core / "protocol.json", args.expanded / "protocol.json", args.expanded / "frozen_groups.json",
                Path(__file__), Path("tools/chapter2_review_metrics.py"),
                Path("backend/vision/dino_gray_review.py"), Path("backend/vision/per_chip_anomaly_dino.py"),
                Path("backend/vision/special_case_gate.py"), Path("backend/vision/route1_recognition.py"),
            )
        },
        hardware_operations=0, formal_three_chip_acceptance=False, input_type="archived_originals",
    ))


if __name__ == "__main__":
    main()
