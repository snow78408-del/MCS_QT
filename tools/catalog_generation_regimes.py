"""Catalog reviewed temporal regimes and replay original negative-phase examples."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import cv2
import numpy as np

from backend.vision.kymograph_guard import KymographGuardConfig, KymographTemporalGuard
from backend.vision.per_chip_anomaly_dino import encode_route1_views, route1_review_frame
from backend.vision.rectified_roi import rectify_channel_frame, wall_line_quad
from backend.vision.route1_recognition import Route1Optics, route1_proposal_inputs
from backend.vision.special_case_gate import SpecialCaseGateConfig
from tools.audit_route1_1204 import startup
from tools.offline_sprint_io import (
    ANALYSIS, CHIP_A, DEFAULT_REGISTRY, EXPERIMENTS, ROOT, ROUTE_PROTOCOL, SCALE_FILE, digest, evenly_spaced,
    grayscale, hashes, manifest_rows, offline_models, png, read, seal, write,
)
from tools.offline_sprint_vision import archived_stages, load_arms, overlay_intervals, route_session

OUTPUT = ANALYSIS / "regime_catalog_and_stress_20261205"
NOV2 = EXPERIMENTS / "flow_scan_20261102_preparation"
NOV5 = EXPERIMENTS / "flow_scan_20261105_preparation"
NOV12 = EXPERIMENTS / "unknown_chip_20261112_1794465269865741400"
NOV19 = EXPERIMENTS / "private_chip_20261119_01/post_refill_mpc_check"
USER_LABELS = ANALYSIS / "water_topology_20261118_v1/user_review_01/user_semantic_annotations.json"
R_REVIEW = EXPERIMENTS / "offline_completion_20261107_v2/vision_v2"
R_KEY = R_REVIEW / "new_review/key_keep_closed.json"
R_ANSWERS = R_REVIEW / "new_review_scored_answers6_v1/original_answers.json"
CATEGORIES = ("low_phi_filament", "continuous_filament", "stable_dripping", "dripping_seen_stability_unresolved",
              "deep_jetting", "high_phi_instability", "air_bubble", "negative_no_complete", "unresolved", "filament_mixed")
STRATA = {2: "pure_filament", 3: "pure_filament", 7: "pure_filament", 14: "pure_filament", 15: "pure_filament",
          6: "deep_jetting", 12: "deep_jetting", 17: "deep_jetting"}
JET_REGIONS = {6: (412., 719.), 12: (310., 719.), 17: (0., 495.)}


def chip_identity(path: Path) -> tuple[str, str]:
    session = path.relative_to(EXPERIMENTS).parts[0]
    date = re.search(r"20\d{6}", session).group()
    if session.startswith("regime_B"):
        return "candidate_chip_20261008_daygroup", "Frozen sprint October 8 post-pump scans and batch readback"
    if session.startswith("flow_scan"):
        return f"candidate_chip_{date}_daygroup", "AGENTS.md user-confirmed post-pump historical day group"
    if date == "20261113":
        return "candidate_chip_20261113_01", "AGENTS.md confirms post-pump; two same-day scans grouped provisionally"
    if date == "20261110":
        return "candidate_chip_20261110_daygroup", "AGENTS.md confirms November 10 post-pump and distinct from November 9"
    return session, "Frozen post-pump intake or AGENTS.md confirmed experimental day"


def record(path: Path, flow: tuple | list | None, *, label: str, receipt: Path, walls=None,
           negative_region_px=None, stress=None, archive_digest=None, flow_direction=None, **details) -> dict:
    chip, pump = chip_identity(path)
    sha = digest(path)
    if archive_digest and archive_digest != sha:
        raise ValueError(f"Original hash differs for {path}")
    q1, q2 = flow if flow else (None, None)
    return dict(chip_group=chip, source=str(path), source_sha256=sha, flow_readback_ul_min=[q1, q2] if flow else None,
                phi=q1 / q2 if flow else None, qtot_ul_min=q1 + q2 if flow else None, post_pump_evidence=pump,
                source_evidence=str(receipt), source_evidence_sha256=digest(receipt), label=label,
                measurement_walls=walls, negative_region_raw_x_px=negative_region_px, stress_class=stress,
                flow_direction=flow_direction or ("left_to_right" if path.is_relative_to(NOV5) else "right_to_left"),
                **details)


def archived_flow(capture: Path, phase: str) -> tuple[float, float] | None:
    receipt = capture / "session_summary.json"
    if not receipt.is_file():
        return None
    session = read(receipt)
    stage = next((row for row in session.get("segments", []) if row["label"] == phase), None)
    if stage and stage.get("actual_q1") is not None and stage.get("actual_q2") is not None:
        return stage["actual_q1"], stage["actual_q2"]
    for row in session.get("commands", []):
        if not isinstance(row, dict):
            continue
        if row.get("phase") == phase and isinstance(row.get("actual"), dict):
            return row["actual"]["q1_ul_min"], row["actual"]["q2_ul_min"]
    if stage is not None and stage["q1_ul_min"] == 90. and stage["q2_ul_min"] == 20.:
        channels = (session.get("baseline") or {}).get("channels") or {}
        if channels.get("q1") == 90.09009009009007 and channels.get("q2") == 20.:
            return channels["q1"], channels["q2"]
    return None


def archived_original(path: Path) -> tuple[Path, dict | None]:
    capture = next(parent for parent in path.parents if (parent / "frame_manifest.ndjson").is_file())
    candidates = manifest_rows(capture)
    if path.parent.name == "frames":
        return capture, next((row for row in candidates if Path(row["image"]).name == path.name), None)
    hw = int(path.stem.partition("_hw_")[2])
    return capture, next((row for row in candidates if row.get("hardware_frame_id") == hw), None)


def inventory() -> tuple[list[dict], list[dict], dict[str, str]]:
    rows = []
    missing = []
    inputs = {}
    october = EXPERIMENTS / "regime_scan_20261008/scan_summary.json"
    summary = read(october)
    for item in summary["records"]:
        entry = summary["batches"][item["batch"] - 1]
        capture = EXPERIMENTS / entry["session_id"]
        receipt = capture / "samples.ndjson"
        samples = [json.loads(line) for line in receipt.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        segment = [row for row in samples if item["observation_started_monotonic"] <= row["host_monotonic_timestamp"]
                   <= item["observation_finished_monotonic"]]
        for row in evenly_spaced(segment, 2):
            rows.append(record(capture / row["image"],
                               (item["q1_parameter_estimate_ul_min"], item["q2_parameter_estimate_ul_min"]),
                               label="unresolved", receipt=october, stage=item["scan_id"],
                               label_scope="archived optical/regime review pending"))
        inputs[str(receipt)] = digest(receipt)

    patterns = ((NOV2, ("G[123]*run*", "G3*retry*")), (NOV5, ("G3_*", "S100*")),
                (NOV12, ("group*_live*",)),
                (EXPERIMENTS / "new_chip_20261113_online_60_70_80", ("Q*",)),
                (EXPERIMENTS / "new_chip_20261113_online_90", ("Q*",)))
    for root, names in patterns:
        folders = sorted({p for name in names for p in root.glob(name) if p.is_dir()
                          and (p / "frame_manifest.ndjson").is_file()})
        for folder in folders:
            receipt = folder / "session_summary.json"
            source = folder / "frame_manifest.ndjson"
            frames = manifest_rows(folder)
            if not receipt.is_file() or not read(receipt).get("segments"):
                missing.append(dict(capture=str(folder), status="no_verified_scored_stage",
                                    raw_frames=len(frames), source_sha256=digest(source)))
                continue
            grouped = defaultdict(list)
            geometry_path = folder / "registered_geometry.json"
            walls = read(geometry_path)["walls"] if geometry_path.is_file() else None
            for row in frames:
                grouped[row["phase"]].append(row)
            for stage in read(receipt)["segments"]:
                phase = stage["label"]
                samples = grouped[phase]
                if not samples:
                    missing.append(dict(capture=str(folder), stage=phase, status="no_originals_in_manifest"))
                    continue
                for row in evenly_spaced(samples[len(samples) // 2:], 2):
                    rows.append(record(folder / row["image"], archived_flow(folder, phase),
                                       label="unresolved", receipt=receipt, walls=walls, stage=phase,
                                       label_scope="representative original; no independent phase label assigned"))
            inputs[str(source)] = digest(source)

    semantic = read(USER_LABELS)
    wall_manifest = Path(semantic["manifest_path"])
    if digest(wall_manifest) != semantic["manifest_sha256"]:
        raise ValueError("Semantic review manifest changed")
    wall_rows = {row["case_id"]: row for row in read(wall_manifest)["entries"]}
    for review in semantic["records"]:
        idx = review["ordinal_1_based"]
        source = Path(review["source"])
        capture, original = archived_original(source)
        flow = archived_flow(capture, original["phase"]) if original else None
        group = STRATA.get(idx)
        if group == "deep_jetting":
            label = "deep_jetting"
        elif group == "pure_filament":
            label = "low_phi_filament" if flow and flow[0] / flow[1] <= 2 else "continuous_filament"
        else:
            label = "dripping_seen_stability_unresolved" if review["reported_complete_droplet"] else "filament_mixed"
        rows.append(record(source, flow, label=label, receipt=USER_LABELS,
                           walls=wall_rows[review["case_id"]]["measurement_walls"], stress=group,
                           negative_region_px=JET_REGIONS.get(idx, (0., 719.) if group == "pure_filament" else None),
                           archive_digest=review["source_sha256"], ordinal=idx, stage=original["phase"] if original else None,
                           label_scope=review["frame_description"], stability_verified=False,
                           user_reported_complete=review["reported_complete_droplet"]))
    inputs[str(wall_manifest)] = digest(wall_manifest)

    r_sources = {row["id"]: row["source"] for row in read(R_KEY)}
    r_human = {row["id"]: row for row in read(R_ANSWERS)["images"]}
    for rid in ("R023", "R004", "R027"):
        original = r_sources[rid]
        if r_human[rid]["frame_status"] != "no_complete":
            raise ValueError("Frozen November 5 hard negative status has changed")
        path = Path(original["image"])
        capture, index = archived_original(path)
        flow = archived_flow(capture, index["phase"])
        command_receipt = capture / "commands.ndjson"
        inputs[str(command_receipt)] = digest(command_receipt)
        rows.append(record(path, flow, label="negative_no_complete", receipt=R_ANSWERS,
                           walls=original["walls"], archive_digest=original["image_sha256"],
                           negative_region_px=(0., 719.), stress="R023_90" if rid == "R023" else "S100_reviewed",
                           review_id=rid, requested_flow_ul_min=[original["q1"], original["q2"]],
                           label_scope="human verified no complete object in the strip"))
    inputs[str(R_KEY)] = digest(R_KEY)

    refill = read(NOV19 / "observations.json")
    walls = read(NOV19 / "registration.json")["walls"]
    for row in (refill["frames"][0], refill["frames"][6], refill["frames"][15]):
        # These three originals visibly contain a separate downstream drop as well.
        rows.append(record(Path(row["path"]), refill["flows"], label="filament_mixed", receipt=NOV19 / "observations.json",
                           walls=walls, archive_digest=row["sha256"], negative_region_px=(500., 719.),
                           stress="post_refill_1119", label_scope="original visually reviewed; upstream connected, downstream drop"))
    inputs.update(hashes([NOV19 / "registration.json"]))

    for stage in archived_stages(CHIP_A):
        air = stage.phase == "target_0"
        path = CHIP_A / "air_phase_review_30_original.json" if air else CHIP_A / "private_survey_review.json"
        if air:
            exact = read(path)
            if digest(Path(exact["source"])) != exact["raw_sha256"]:
                raise ValueError("Air reference original changed")
        source_rows = evenly_spaced(stage.tail, 30 if air else 2)
        sequence = {r["sample_slot"]: stage.frame_path(r) for r in stage.tail}
        for row in source_rows:
            slot = row["sample_slot"]
            warmup = ([str(sequence[i]) for i in range(slot - 7, slot)]
                      if air and all(i in sequence for i in range(slot - 7, slot)) else [])
            label = "air_bubble" if air else ("dripping_seen_stability_unresolved" if stage.q1_label == 40 else "stable_dripping")
            rows.append(record(stage.frame_path(row), stage.readback,
                               label=label, receipt=path,
                               walls=stage.walls, stress="air_1204" if air else None,
                               negative_region_px=(0., 719.) if air else None,
                               stage=stage.phase, sample_slot=slot, warmup_sources=warmup,
                               label_scope="operator-confirmed stage; per-frame boundaries not graded" if air
                               else "archived independent droplet observations; stability governed by source review"))
    inputs[str(USER_LABELS)] = digest(USER_LABELS)
    return rows, missing, inputs


def regions_in_view(row: dict, shape: tuple[int, int]) -> list[float] | None:
    region = row["negative_region_raw_x_px"]
    if region is None:
        return None
    h, w = shape
    quad, width, height = wall_line_quad(w, h, row["measurement_walls"])
    dest = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    transform = cv2.getPerspectiveTransform(quad, dest)
    values = np.asarray(region)
    midline = np.interp(values, quad[[0, 1], 0], (quad[:2, 1] + quad[[3, 2], 1]) / 2)
    result = cv2.perspectiveTransform(np.float32([list(zip(values, midline, strict=True))]), transform)[0, :, 0]
    return np.clip(result, 0, width - 1).tolist()


def false_submission(intervals: list, negative: list | None) -> bool | None:
    if negative is None:
        return None
    lo, hi = negative
    return any(max(0., min(b, hi) - max(a, lo)) >= .5 * (b - a) for a, b in intervals)


def cold_diagnostic(view, candidate, head, flow_direction: str, temporal: KymographTemporalGuard) -> dict:
    config = SpecialCaseGateConfig(flow_direction=flow_direction,
                                   primary_yolo_confidence=candidate.parameters["confidence"])
    prepared = candidate.prepare(view)
    proposals, cnn = route1_proposal_inputs(prepared, candidate.parameters["variant"], .1,
                                           optics=Route1Optics(cnn_endcap_guard=True), gray=view)
    kymo = temporal.update(view, [proposal["interval"] for proposal in proposals], cnn_prob_native=cnn)
    stationary = {tuple(interval) for interval in kymo["rejected_stationary_intervals"]}
    proposals = [proposal for proposal in proposals if tuple(proposal["interval"]) not in stationary]
    trace = route1_review_frame(view, proposals, cnn_prob_native=cnn, gate_config=config,
                                resolve_conflicting_evidence=True, verify_cnn_endcaps=True,
                                adaptive_endcap_evidence=True)
    triggered = [record for record in trace["records"] if record["invoke_deep_reviewer"]
                 and not record.get("hard_filament_evidence")]
    if triggered:
        intervals = [record["interval"] for record in triggered]
        body, neck = encode_route1_views(candidate.classifier.encoder, view, intervals, flow_direction=flow_direction)
        opinions = head.predict(body, neck, view.shape, intervals)
        for record, opinion in zip(triggered, opinions, strict=True):
            record["trained_head_shadow"] = opinion
            record["trained_head_shadow_negative"] = any(opinion[k] >= head.thresholds[k] for k in opinion)
    return dict(intervals=trace["size_feedback_eligible_intervals"], candidate_reviews=trace["records"],
                temporal_guard=kymo, bank_mode="unavailable; trained head scored in shadow with conservative gray hold",
                hard_gate_candidates=sum(
                    rec.get("hard_filament_evidence", False)
                    or (not rec["invoke_deep_reviewer"] and not rec["final_size_feedback_eligible"])
                    for rec in trace["records"]),
                dino_held_candidates=0, dino_shadow_negative_candidates=sum(
                    rec.get("trained_head_shadow_negative", False) for rec in triggered))


def profile_features(gray: np.ndarray, interval: list[float]) -> dict:
    lo, hi = map(round, interval)
    patch = gray[:, lo:hi + 1].astype(float)
    h, w = patch.shape
    edge = max(1, round(w * .15))
    rim = np.concatenate((patch[:, :edge].ravel(), patch[:, -edge:].ravel()))
    center = patch[h // 4:3 * h // 4, w // 4:3 * w // 4]
    q10, q50, q90 = np.quantile(patch, [.1, .5, .9])
    median = float(np.median(center))
    return dict(boundary_dark_band_dn=median - float(np.quantile(rim, .1)),
                center_transmission_ratio=median / max(float(q50), 1.),
                q10=float(q10), q50=float(q50), q90=float(q90))


def stress_test(rows: list[dict], output: Path) -> tuple[list[dict], dict[str, str], dict]:
    old, candidate, head, inputs = load_arms()
    air_stages = archived_stages(CHIP_A)
    refs, refs_hashes = startup(next(s for s in air_stages if s.q1_label == 50), output)
    air_session = route_session(candidate, head, chip_id=CHIP_A.name, view_references=refs)
    inputs.update(refs_hashes)
    stress_rows = [row for row in rows if row["stress_class"]]
    tests = []
    features = defaultdict(list)
    for row in [*stress_rows, *(r for r in rows if r["label"] == "stable_dripping"
                               and r["chip_group"] == CHIP_A.name)]:
        path = Path(row["source"])
        raw = grayscale(path)
        view = rectify_channel_frame(raw, row["measurement_walls"])
        negative = regions_in_view(row, raw.shape)
        old.metadata["flow_direction"] = row["flow_direction"]
        left = old.predict(view)
        for interval in left["intervals"]:
            if row["stress_class"] == "air_1204" or not row["stress_class"]:
                features["air" if row["stress_class"] else "droplet_stage"].append(profile_features(view, interval))
        if not row["stress_class"]:
            continue
        if row["stress_class"] == "air_1204":
            route = air_session.new_session()
            start = row["sample_slot"] - len(row["warmup_sources"])
            for offset, source in enumerate([*row["warmup_sources"], str(path)]):
                source = Path(source)
                strip = rectify_channel_frame(grayscale(source), row["measurement_walls"])
                prepared = route.prepare_ordered(strip, capture_id="air_1204", frame_number=start + offset)
                right = route.review(strip, prepared)
                inputs[str(source)] = digest(source)
            opinions = right["candidate_reviews"]
            right.update(bank_mode="same_chip_analyst_reviewed", dino_held_candidates=sum(
                d["dino_invoked"] and not d["final_size_feedback_eligible"] for d in opinions),
                hard_gate_candidates=sum(d.get("hard_filament_evidence", False)
                                         or (not d["invoke_deep_reviewer"] and not d["final_size_feedback_eligible"])
                                         for d in opinions))
        else:
            detector = candidate.new_session()
            detector.metadata["flow_direction"] = row["flow_direction"]
            guard = KymographTemporalGuard(KymographGuardConfig(flow_direction=row["flow_direction"]))
            right = cold_diagnostic(view, detector, head, row["flow_direction"], guard)
        tests.append(dict(case=row, negative_region_view_px=negative, old=left, route1=right, outcomes={
            "old": false_submission(left["intervals"], negative),
            "route1": false_submission(right["intervals"], negative),
        }))
    results = {}
    for category in sorted({r["case"]["stress_class"] for r in tests}):
        group = [row for row in tests if row["case"]["stress_class"] == category]
        results[category] = dict(
            frames=len(group), archive_negative_scored_frames=sum(r["outcomes"]["old"] is not None for r in group),
            old_false_submission_frames=sum(r["outcomes"]["old"] is True for r in group),
            route1_false_submission_frames=sum(r["outcomes"]["route1"] is True for r in group),
            route1_physical_gate_candidates=sum(r["route1"]["hard_gate_candidates"] for r in group),
            route1_dino_held_candidates=sum(r["route1"]["dino_held_candidates"] for r in group),
            route1_shadow_dino_negative_candidates=sum(r["route1"].get("dino_shadow_negative_candidates", 0) for r in group),
            full_route1_frames=sum(r["route1"]["bank_mode"] == "same_chip_analyst_reviewed" for r in group))
    optical = {key: dict(count=len(examples),
                         medians={metric: float(np.median([r[metric] for r in examples])) for metric in examples[0]})
               for key, examples in features.items() if examples}
    return tests, inputs, dict(strata=results, optical_feature_summary=optical,
                               optical_scope="Old-chain proposed intervals within archive-confirmed air and "
                                             "independent-droplet stages; candidate-conditioned descriptive features.")


def contact_sheet(rows: list[dict], output: Path) -> None:
    reps = []
    for label in CATEGORIES:
        group = [row for row in rows if row["label"] == label]
        reps.extend(evenly_spaced(group, 8))
    tiles = []
    for row in reps:
        image = cv2.cvtColor(cv2.resize(grayscale(Path(row["source"])), (360, 270)), cv2.COLOR_GRAY2BGR)
        tile = cv2.copyMakeBorder(image, 28, 0, 0, 0, cv2.BORDER_CONSTANT)
        flow = row["flow_readback_ul_min"]
        name = f"{row['label']}  {flow[0]:.2f}/{flow[1]:.2f}" if flow else f"{row['label']}  readback unknown"
        cv2.putText(tile, name, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    tiles.extend(np.zeros_like(tiles[0]) for _ in range((-len(tiles)) % 4))
    png(output / "regime_contact_sheet.png", np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))


def replay_same_view_references(output: Path) -> None:
    """Use human endpoint archives when the exact viewed capture has enough clean references."""
    _, candidate, head, sources = load_arms()
    names = {row["id"]: row["source"] for row in read(R_KEY)}
    annotations = {row["id"]: row for row in read(R_ANSWERS)["images"]}
    catalog = read(OUTPUT / "regime_catalog.json")["records"]
    plans = [(next(r for r in catalog if r.get("review_id") == "R023"), ("R006", "R026")),
             (next(r for r in catalog if r.get("ordinal") == 17), ("R002", "R015", "R018"))]
    results = []
    for row, ids in plans:
        original = Path(row["source"])
        capture, target = archived_original(original)
        if target is None:
            raise ValueError("A timestamped original is required for Kymograph")
        originals = [Path(names[key]["image"]) for key in ids]
        if any(path.parent.parent != capture or path == original for path in originals):
            raise ValueError("Same acquisition and distinct reference images required")
        refs = []
        for key, path in zip(ids, originals, strict=True):
            if digest(path) != names[key]["image_sha256"]:
                raise ValueError(f"Reference hash changed for {key}")
            intervals = [entry["interval"] for entry in annotations[key]["objects"] if entry["kind"] == "complete"]
            view = rectify_channel_frame(grayscale(path), names[key]["walls"])
            refs.append((view, intervals))
        session = route_session(candidate, head, chip_id=row["chip_group"], view_references=refs,
                                flow_direction=row["flow_direction"])
        ordered = [entry for entry in manifest_rows(capture) if entry["phase"] == target["phase"]]
        index = next(i for i, entry in enumerate(ordered) if entry["image"] == target["image"])
        context = ordered[max(0, index - 7):index + 1]
        run = []
        for slot, entry in enumerate(context):
            path = capture / entry["image"]
            raw = grayscale(path)
            view = rectify_channel_frame(raw, row["measurement_walls"])
            prepared = session.prepare_ordered(view, capture_id=capture.name, frame_number=slot)
            result = session.review(view, prepared)
            run.append(dict(source=str(path), source_sha256=digest(path), result=result,
                            elapsed_s=entry["elapsed_s"], hardware_frame_id=entry["hardware_frame_id"]))
        if len(run) != 8 or run[-1]["source"] != str(original):
            raise ValueError("Contiguous context or exact stress source unavailable")
        region = regions_in_view(row, raw.shape)
        image = overlay_intervals(view, result)
        png(output / f"overlay_{row.get('review_id') or row['ordinal']}.png", image)
        results.append(dict(case=row, references=ids, negative_region_view_px=region, sequence=run,
                            false_submission=false_submission(result["intervals"], region),
                            hard_gate_candidates=sum(
                                rec.get("hard_filament_evidence", False) for rec in result["candidate_reviews"]),
                            dino_held_candidates=sum(rec["dino_invoked"] and not rec["final_size_feedback_eligible"]
                                                     for rec in result["candidate_reviews"])))
        sources.update(hashes(originals))
        sources.update({entry["source"]: entry["source_sha256"] for entry in run})
    s100 = annotations["R017"]
    write(output / "summary.json", dict(
        paired_cases=results, s100_observed_complete_example=dict(source=names["R017"]["image"],
                                                                  archived_annotation=s100["objects"]),
        scope="Same-capture original human-endpoint startup; phase frame scores remain regional.",
    ))
    seal(output, code=[Path(__file__), ROOT / "tools/offline_sprint_vision.py",
                       ROOT / "backend/vision/route1_recognition.py", ROOT / "backend/vision/kymograph_guard.py"],
         inputs={**sources, **hashes([R_KEY, R_ANSWERS, USER_LABELS, OUTPUT / "manifest.json", ROUTE_PROTOCOL])})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--same-view-references", action="store_true",
                        help="Run complete Route 1 on stress cases with matching archived endpoint labels")
    args = parser.parse_args()
    if args.same_view_references:
        if not (OUTPUT / "manifest.json").is_file():
            raise FileNotFoundError("A sealed primary stress catalog is required")
        output = OUTPUT / "same_view_references"
        output.mkdir()
        offline_models(output)
        replay_same_view_references(output)
        return
    OUTPUT.mkdir()
    offline_models(OUTPUT)
    rows, exclusions, inputs = inventory()
    contact_sheet(rows, OUTPUT)
    write(OUTPUT / "regime_catalog.json", dict(records=rows, absent_or_excluded=exclusions,
                                               hardware_operations=0, physical_diameter_validated=False))
    tests, models, metrics = stress_test(rows, OUTPUT)
    write(OUTPUT / "stress_frames.json", tests)
    write(OUTPUT / "stress_summary.json", metrics)
    counts = Counter(row["label"] for row in rows)
    report = ["# 生成区流态台账与拒识压力测试", "", f"归档代表原图 {len(rows)} 条，未准入或无阶段原图 {len(exclusions)} 条。"]
    report.extend(f"- {label}　{counts[label]}" for label in CATEGORIES)
    report += ["", "相图仍缺低油水比侧的重复上下行阈值、高油水比侧的人工确认连续失稳点、"
               "不同 Q2 下的二维网格和跨补液复测。稳定成滴的片内窗口与单帧可见独立滴分别查阅来源。",
               "", "负样本按画面内已审区域计污染。深度射流与补液后长丝允许共帧有独立滴。"
               "缺本片启动参考的例子用拓扑守卫与训练头影子评分，完整路线一分母单独列出。",
               "", "空气特征按候选统计。后续可在同曝光和不同芯片的空气与液滴盲标中独立验证暗边和透射特征。"]
    for label, row in metrics["strata"].items():
        report.append(f"- {label}　旧链 {row['old_false_submission_frames']}/{row['frames']}，"
                      f"路线一诊断 {row['route1_false_submission_frames']}/{row['frames']}，"
                      f"完整路线一 {row['full_route1_frames']}/{row['frames']}。")
    with (OUTPUT / "regime_summary.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(report) + "\n")
    references = {row["source_evidence"]: row["source_evidence_sha256"] for row in rows}
    sources = {row["source"]: row["source_sha256"] for row in rows}
    seal(OUTPUT, code=[Path(__file__), ROOT / "tools/offline_sprint_io.py", ROOT / "tools/offline_sprint_vision.py",
                       ROOT / "tools/audit_route1_1204.py", ROOT / "backend/vision/route1_recognition.py",
                       ROOT / "backend/vision/per_chip_anomaly_dino.py", ROOT / "backend/vision/kymograph_guard.py"],
         inputs={**inputs, **models, **references, **sources, **hashes([DEFAULT_REGISTRY, ROUTE_PROTOCOL, SCALE_FILE])})


if __name__ == "__main__":
    main()
