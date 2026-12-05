"""Isolate the contribution of the existing chip-local DINO in Route 1."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
from time import perf_counter

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from backend.vision.default_recognition import _sha, load_yolo_bundle
from backend.vision.per_chip_anomaly_dino import (
    PerChipAnomalyDinoBank,
    route1_review_frame,
)
from backend.vision.recognition_scoring import aggregate
from backend.vision.route1_recognition import route1_proposal_inputs
from backend.vision.special_case_gate import SpecialCaseGateConfig
from tools.benchmark_chapter2_recognition import (
    archive_frame,
    conditional_diameter,
    phase_regions,
    read,
    score_frame,
    write,
)


YOLO_CONFIDENCE_FLOOR = 0.10
CHIP_1119 = "private_chip_20261119_01"


def acquisition_sequence(row):
    """Read the recorded hardware order within a single archived view."""
    source = Path(row["source"])
    frame = re.search(r"_hw(\d+)", source.stem)
    return (str(source.parent), int(frame[1])) if frame else None


def ordered_view_rows(rows):
    return sorted(rows, key=lambda row: acquisition_sequence(row) or (str(Path(row["source"]).parent), -1))


def proposal_input(model, row, gray):
    prepared = model.prepare(gray, ignored_ranges=row["ignored_ranges"])
    return route1_proposal_inputs(prepared, model.parameters["variant"], YOLO_CONFIDENCE_FLOOR)


def fallback_gray(decision):
    """Which cases would require an explicit decision without the DINO bank."""
    return decision["category"] == "gray_zone_disputed" or (
        decision["category"] == "unbroken_filament" and not decision["hard_filament_evidence"]
    )


def fixed_dino_pool(decisions):
    """Make both controls from the exact candidates the enabled reviewer saw."""
    hold, opened, reviewed = [], [], []
    for row in decisions:
        pair = row.get("detection_interval", row["interval"])
        accepted = row["final_size_feedback_eligible"] or "measurement_status" in row
        revisable = row.get("dino_revisable_gray", row["dino_invoked"])
        if accepted:
            reviewed.append(pair)
        if accepted and not revisable:
            hold.append(pair)
        if accepted or revisable:
            opened.append(pair)
    return dict(physics_hold_gray=hold, physics_open_gray=opened,
                physics_chip_dino_and_trained_head=reviewed)


def score_fixed_dino_pool(row, width, decisions, optical_measurement=None):
    arms = {name: score_frame(row, width, intervals, optical_measurement, prefer_cardinality=True)
            for name, intervals in fixed_dino_pool(decisions).items()}
    counts = [arms[k]["score"]["matched"] for k in (
        "physics_hold_gray", "physics_chip_dino_and_trained_head", "physics_open_gray",
    )]
    if counts != sorted(counts):
        raise ValueError("Fixed-pool matching must preserve hold ⊆ reviewed ⊆ open")
    return arms


def dino_component_intervals(decisions, thresholds):
    """Replay frozen opinions and local distances on the revisable candidate pool."""
    cases = dict(physical_only=[], local_body_neck=[], local_neck_only=[], frozen_head_only=[],
                 local_and_head_no_override=[], final_joint=[])
    for row in decisions:
        pair = row.get("detection_interval", row["interval"])
        accepted = row["final_size_feedback_eligible"] or "measurement_status" in row
        if not row["dino_revisable_gray"]:
            if accepted:
                for values in cases.values():
                    values.append(pair)
            continue
        local = row["dino_anomaly"]
        opinion = row["dino_gray_review"]["scores"]
        head_clear = all(opinion[key] < thresholds[key] for key in ("connected", "roi_truncated"))
        weak_caps = not row.get("supplemental_endcaps", {"supported": True})["supported"]
        phase = row.get("supplemental_endcap_phase") or {}
        caps = row.get("supplemental_endcaps")
        physical = not weak_caps or (
            caps is not None and min(caps["left_snr"], caps["right_snr"]) >= .70
            and phase.get("body_water_probability", 0) >= .85 and phase.get("upstream_water_probability", 1) <= .25
            and phase.get("downstream_water_probability", 1) < .50
        )
        neck_clear = not local["neck_anomalous"]
        local_clear = neck_clear and not local["body_anomalous"]
        choices = (physical, physical and local_clear, physical and neck_clear, physical and head_clear,
                   physical and local_clear and head_clear, accepted)
        for key, keep in zip(cases, choices, strict=True):
            if keep:
                cases[key].append(pair)
    return cases


def fit_bank(model, chip, flow_direction, startup):
    """Use raw-reviewed complete reference droplets and keep their frames out of scoring."""
    samples = []
    sources = []
    auto_verified = 0
    for row in startup:
        gray = archive_frame(row)
        candidates, native = proposal_input(model, row, gray)
        gate = route1_review_frame(
            gray, candidates, cnn_prob_native=native, ignored_ranges=row["ignored_ranges"],
            gate_config=SpecialCaseGateConfig(flow_direction=flow_direction),
        )
        confirmed = score_frame(row, gray.shape[1], [
            list(c["interval"]) for c in gate["records"] if c["bootstrap_eligible"]
        ], None)["score"]["matched"]
        auto_verified += confirmed
        for interval in row["references"][:8 - len(samples)]:
            samples.append((gray, interval))
            sources.append(dict(source_sha256=row["source_sha256"], id=row["id"], interval=interval,
                                q1=row.get("q1"), elapsed_s=row.get("t", row.get("target_s"))))
        if len(samples) == 8:
            break
    if len(samples) < 5:
        return None, dict(samples=sources, auto_eligible_also_matched=auto_verified, fitted=False)
    bank = PerChipAnomalyDinoBank(chip_id=chip, flow_direction=flow_direction)
    meta = bank.fit_from_clean_samples(model.classifier.encoder, samples, source_label="raw_reviewed_startup")
    return bank, dict(samples=sources, auto_eligible_also_matched=auto_verified, fitted=True, **meta)


def frame_replay(model, row, bank, flow_direction, route1_model=None):
    gray = archive_frame(row)
    prepared = (route1_model or model).prepare(gray, ignored_ranges=row["ignored_ranges"])
    candidates, native = route1_proposal_inputs(prepared, model.parameters["variant"], YOLO_CONFIDENCE_FLOOR)
    args = dict(cnn_prob_native=native, ignored_ranges=row["ignored_ranges"],
                gate_config=SpecialCaseGateConfig(flow_direction=flow_direction))
    off = route1_review_frame(gray, candidates, **args)
    started = perf_counter()
    on = route1_review_frame(gray, candidates, dino_bank=bank, dino_encoder=model.classifier.encoder, **args)
    dino_path_ms = (perf_counter() - started) * 1000
    assert on["dino_wakeup_count"] == sum(r["dino_invoked"] for r in on["records"])
    assert not any(r["dino_invoked"] and r["hard_filament_evidence"] for r in on["records"])
    optical_measurement = conditional_diameter(row, gray)
    intervals = [list(c["interval"]) for c in candidates]
    labels = score_frame(row, gray.shape[1], intervals, optical_measurement)["labels"]
    label_by_pair = dict(zip(map(tuple, intervals), labels, strict=True))
    open_intervals = [
        list(c["interval"]) for c in off["records"]
        if off["channel_span_within_prior"] and (c["final_size_feedback_eligible"] or fallback_gray(c))
    ]
    choices = {
        "physics_hold_gray": off["size_feedback_eligible_intervals"],
        "physics_open_gray": open_intervals,
        "physics_and_chip_dino": on["size_feedback_eligible_intervals"],
    }
    learned = None
    if route1_model is not None:
        learned = route1_model.review(gray, prepared)["route1_trace"]
        choices.update(fixed_dino_pool(learned["records"]))
    arms = {
        name: score_frame(row, gray.shape[1], pairs, optical_measurement, fixed_labels=label_by_pair)
        for name, pairs in choices.items()
    }
    if learned is not None:
        arms.update(score_fixed_dino_pool(row, gray.shape[1], learned["records"], optical_measurement))
    return dict(
        id=row["id"], source_sha256=row["source_sha256"], source=row["source"], q1=row.get("q1"),
        references=row["references"], partial_positive=row.get("partial_positive", False),
        phase_regions=phase_regions(row), candidate_count=len(candidates), arms=arms,
        decisions=[dict(c, reference_label=label_by_pair[tuple(c["interval"])]) for c in on["records"]],
        **({"trained_decisions": learned["records"], "trained_calls": learned["dino_wakeup_count"]}
           if learned is not None else {}),
        dino_calls=on["dino_wakeup_count"], route1_dino_path_ms=dino_path_ms,
    )


def separated_route_replay(route1, row, *, sequence=None):
    """Score the same normal-entry proposals before and after DINO arbitration."""
    gray = archive_frame(row)
    prepared = route1.prepare(gray, ignored_ranges=row["ignored_ranges"])
    reviewed = (route1.review(gray, prepared) if sequence is None else
                route1.review_ordered(gray, prepared, capture_id=sequence[0], frame_number=sequence[1]))
    decisions = reviewed["candidate_reviews"]
    optical_measurement = conditional_diameter(row, gray)
    pairs = [r["interval"] for r in decisions]
    labels = score_frame(row, gray.shape[1], pairs, optical_measurement)["labels"]
    scored = score_fixed_dino_pool(row, gray.shape[1], decisions, optical_measurement)
    if route1.endpoint_refiner is not None:
        scored["joint_size_candidate"] = score_frame(
            row, gray.shape[1], reviewed["intervals"], optical_measurement,
            association_intervals=[r["detection_interval"] for r in decisions
                                   if r.get("measurement_status") == "qualified_optical_size"],
        )
    return dict(
        id=row["id"], source_sha256=row["source_sha256"], source=row["source"],
        partial_positive=row.get("partial_positive", False), candidate_count=len(decisions),
        arms=scored,
        decisions=[dict(r, reference_label=label) for r, label in zip(decisions, labels, strict=True)],
        dino_calls=reviewed["model_calls"]["dino_candidates"], detected_intervals=reviewed["detected_intervals"],
        pending=reviewed["size_pending_intervals"], actual_gray_only=True,
    )


def summarize(records):
    counted = [r for r in records if not r["partial_positive"]]
    arms = {}
    for name in records[0]["arms"]:
        x = [r["arms"][name] for r in counted]
        submitted = Counter(label for r in x for label in r["labels"])
        arms[name] = dict(
            **aggregate([r["score"] for r in x]),
            submitted_by_label=dict(submitted),
            contaminated_frames=sum(r["bad"] > 0 for r in x),
            unknown_feedback_frames=sum(r["unknown"] > 0 for r in x),
            clean_length_frames=sum(r["clean_length"] for r in x),
            reference_frames=sum(r["frame_reference"] for r in x),
            clean_conditional_diameter_frames=sum(r["clean_diameter"] for r in x),
            conditional_diameter_reference_frames=sum(r["conditional_reference_um"] is not None for r in x),
        )
    eligible = [c for r in records for c in r["decisions"]
                if c["dino_invoked"] or (not r.get("actual_gray_only", False) and fallback_gray(c))]
    used = [c for c in eligible if c["dino_invoked"]]
    compared = defaultdict(Counter)
    for c in eligible:
        counts = compared[c["reference_label"]]
        counts["gray_pool"] += 1
        counts["actual_dino_calls"] += int(c["dino_invoked"])
        counts["accepted_with_dino"] += int(c["final_size_feedback_eligible"])
    return dict(
        frames=len(records), arms=arms, gray_candidates_by_label=dict(compared),
        actual_dino_calls=sum(r["dino_calls"] for r in records),
        output_candidate_count=sum(r["candidate_count"] for r in records),
        actual_dino_accepted=sum(c["final_size_feedback_eligible"] for c in used),
        gray_candidates_available=len(eligible),
    )


def direct_challenge(model, by_hash, bank, challenge):
    """Measure both DINO views on the labeled crops, independent of proposal recall."""
    if bank is None:
        raise ValueError("A source-disjoint clean reference bank is required for the crop challenge")
    grouped = defaultdict(list)
    for reference in challenge:
        grouped[reference["source_sha256"]].append(reference)
    cases = []
    for source_hash, refs in grouped.items():
        gray = archive_frame(by_hash[source_hash])
        scores = bank.score_candidates(model.classifier.encoder, gray, [r["pair"] for r in refs])
        for r, s in zip(refs, scores, strict=True):
            cases.append(dict(id=r["id"], source_sha256=source_hash, reference=r["reference"], **s.to_dict()))
    is_filament = [c["reference"] == "connected_reference_crop" for c in cases]
    return dict(
        frames=len(grouped), complete=len(cases) - sum(is_filament), connected=sum(is_filament),
        complete_held=sum(c["is_anomalous"] for c, fil in zip(cases, is_filament, strict=True) if not fil),
        connected_held=sum(c["is_anomalous"] for c, fil in zip(cases, is_filament, strict=True) if fil),
        auc={k: float(roc_auc_score(is_filament, [c[k] for c in cases]))
             for k in ("body_distance", "neck_distance", "combined_distance")},
        cases=cases,
    )


def create_cohorts(archive, pilot_path, bootstrap_path):
    known = read(archive / "known.json")
    pilot = read(pilot_path)
    fresh = read(archive / "genuine_new_source/frozen_labels.json")
    bootstrap = read(bootstrap_path)
    result = {}
    for chip in sorted({r["chip_group"] for r in pilot}):
        rows = [r for r in pilot if r["chip_group"] == chip]
        result[chip] = (
            "left_to_right", [r for r in rows if r["q1"] == 30], [r for r in rows if r["q1"] != 30],
        )
    recent = [r for r in known if r["chip_group"] == CHIP_1119]
    bank_rows = [r for r in recent if r.get("q1") == 40]
    result[CHIP_1119] = (
        "right_to_left", [*bank_rows, *bootstrap],
        [r for r in [*recent, *fresh] if r["chip_group"] == CHIP_1119 and r.get("q1") != 40],
    )
    same_run = [
        r for r in known if r["day"] == "20261105" and r.get("operator_exact") and r.get("q2") == 20
        and Path(r["source"]).parent.parent.name == "G1_40_50_remeasure02"
    ]
    startup = sorted([r for r in same_run if r["q1"] == 40 and 195 <= r["target_s"] <= 235],
                     key=lambda r: r["target_s"])
    test = [r for r in same_run if r["q1"] == 50 or (r["q1"] == 40 and r["target_s"] > 235)]
    result["candidate_day_20261105"] = ("left_to_right", startup, test)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--bootstrap", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if _sha(args.pilot) != read(args.pilot.with_name("reference_freeze.json"))["frozen_labels_sha256"]:
        raise ValueError("Pilot labels changed after freezing")
    if _sha(args.bootstrap) != read(args.bootstrap.with_name("bootstrap_reference_freeze.json"))["references_sha256"]:
        raise ValueError("11/19 clean bootstrap labels changed after freezing")
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model, hashes = load_yolo_bundle(args.bundle)
    challenge = args.archive / "disputed_dino_actual_candidates_20261127/connected_challenge.json"
    write(args.output / "protocol.json", dict(
        model_hashes=hashes, code_sha256=_sha(Path(__file__)),
        route_code_sha256=_sha(Path(__file__).resolve().parents[1] / "backend/vision/per_chip_anomaly_dino.py"),
        input_hashes={str(p): _sha(p) for p in (
            args.pilot, args.bootstrap, challenge, args.archive / "known.json",
            args.archive / "genuine_new_source/frozen_labels.json",
        )},
        policy=dict(yolo_candidate_floor=YOLO_CONFIDENCE_FLOOR, clean_yolo_confidence=0.75,
                    bank_min=5, bank_goal=8, no_threshold_tuning_on_scored_frames=True),
        use_scope="retrospective replay with explicit human-reviewed startup samples",
        production_authorized=False, hardware_operations=0,
    ))
    out = {}
    for chip, (flow, startup, test) in create_cohorts(args.archive, args.pilot, args.bootstrap).items():
        if {r["source_sha256"] for r in startup} & {r["source_sha256"] for r in test}:
            raise ValueError(f"Bank and scoring frame overlap for {chip}")
        bank, metadata = fit_bank(model, chip, flow, startup)
        records = [frame_replay(model, r, bank, flow) for r in test]
        result = dict(bank=metadata, flow_direction=flow, summary=summarize(records), frames=records)
        if chip == CHIP_1119:
            result["fixed_crop_challenge"] = direct_challenge(
                model, {r["source_sha256"]: r for r in test}, bank, read(challenge)["records"]
            )
        write(args.output / f"{chip}.json", result)
        out[chip] = {k: v for k, v in result.items() if k != "frames"}
        print(chip, len(records), "bank", len(metadata["samples"]), "calls",
              result["summary"]["actual_dino_calls"], flush=True)
    write(args.output / "summary.json", out)


if __name__ == "__main__":
    main()
