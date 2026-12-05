"""Replay the exact archived selection and audit the December 4 optical evidence."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from backend.vision.config import default_config
from backend.vision.default_recognition import load_yolo_bundle
from backend.vision.online_observer import OnlineDropletObserver
from backend.vision.rectified_roi import wall_line_quad
from backend.vision.yolo_recognition import axial_yolo_input, overlap
from tools.benchmark_chapter2_recognition import archive_frame
from tools.benchmark_chapter2_route1_dino import create_cohorts
from tools.offline_sprint_io import (
    ANALYSIS, CHIP_A, CHIP_B, DEFAULT_REGISTRY, ROOT, ROUTE_PROTOCOL, SCALE_FILE, digest, evenly_spaced,
    grayscale, hashes, offline_models, png, read, scale, seal, write,
)
from tools.offline_sprint_vision import archived_stages, load_arms, overlay_intervals, route_session

OUTPUT = ANALYSIS / "vision_1204_route1_audit_20261205"
MODES = ("percentile_1_99", "isotropic_percentile_1_99")
STARTUP = {
    CHIP_A: (("target_1_sw00146179_hw00146433.png", ((284, 349), (459, 532))),
             ("target_1_sw00149405_hw00149659.png", ((200, 278), (351, 426), (497, 572)))),
    CHIP_B: (("target_1_sw00146172_hw00146435.png", ((166, 256), (310, 397), (466, 553))),
             ("target_1_sw00149398_hw00149661.png", ((166, 256), (310, 397), (461, 546)))),
}


def source_hash_values(obj, key: str = "") -> set[str]:
    if isinstance(obj, dict):
        return set().union(*(source_hash_values(v, k if "source" not in key else key) for k, v in obj.items()))
    if isinstance(obj, list):
        return set().union(*(source_hash_values(v, key) for v in obj))
    if isinstance(obj, str) and "sha256" in key and len(obj) == 64 and all(c in "abcdef0123456789" for c in obj):
        return {obj}
    return set()


def hash_audit(output: Path, head) -> tuple[dict, dict[str, str]]:
    frozen = read(ROUTE_PROTOCOL)
    archive = ANALYSIS / "online_default_mpc_20261115_v15"
    explicit = [
        *(Path(path) for path in frozen["development_manifests"]),
        Path(frozen["baseline"]), Path(frozen["candidate"]),
        archive / "endpoint_mlp/shared/frozen_source/inputs/9013a96182ba_rows.json",
        archive / "endpoint_mlp/shared/frozen_source/inputs/2ee6eb9147c8_split.json",
        ANALYSIS / "chapter2_optics_training_20261202_v2/splits.json",
        ANALYSIS / "chapter2_optics_training_20261202_v2/bundle.json",
        ANALYSIS / "chapter2_dino_refinement_20261202/training.json",
    ]
    inputs = hashes([path for path in explicit if path.is_file()])
    if any(inputs.get(path) != sha for path, sha in frozen["development_manifests"].items()):
        raise ValueError("A frozen development manifest changed")
    development = set(frozen["development_source_hashes"]) | source_hash_values(head.metadata)
    receipt_counts = {}
    for path in explicit:
        if path.is_file():
            hashes_in_receipt = source_hash_values(read(path))
            development.update(hashes_in_receipt)
            receipt_counts[str(path)] = len(hashes_in_receipt)
        else:
            receipt_counts[str(path)] = None
    rows = {}
    for chip in (CHIP_A, CHIP_B):
        paths = sorted(chip.rglob("*.png"))
        # Include every explicit capture raw and any duplicated review originals.
        with ThreadPoolExecutor(max_workers=4) as workers:
            computed = dict(zip(map(str, paths), workers.map(digest, paths), strict=True))
        overlap_hashes = sorted(set(computed.values()) & development)
        write(output / f"source_hashes_{'A' if chip == CHIP_A else 'B'}.json", computed)
        rows[chip.name] = dict(files=len(computed), distinct_hashes=len(set(computed.values())),
                               intersections=overlap_hashes)
    audit = dict(chips=rows, development_hash_count=len(development), development_receipt_counts=receipt_counts,
                 zero_intersection_documented_sources=all(not row["intersections"] for row in rows.values()),
                 scope="Frozen component training/selection receipts and historical protocol. Upstream generic "
                       "pretraining imagery has no local image-level archive.")
    write(output / "leakage_audit.json", audit)
    return audit, inputs


def startup(stage, output: Path) -> tuple[list, dict[str, str]]:
    references = []
    source_files = []
    for filename, intervals in STARTUP[stage.chip]:
        path = stage.capture / "frames" / filename
        raw = grayscale(path)
        view = stage.rectify(raw)
        quad, w, h = wall_line_quad(*raw.shape[::-1], stage.walls)
        target = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        transform = cv2.getPerspectiveTransform(quad, target)
        x = np.float32(intervals)
        y = np.interp(x, quad[[0, 1], 0], (quad[:2, 1] + quad[[3, 2], 1]) / 2)
        converted = cv2.perspectiveTransform(np.stack((x, y), axis=-1).astype(np.float32), transform)[:, :, 0].tolist()
        references.append((view, converted))
        source_files.append(path)
        canvas = overlay_intervals(view, dict(candidate_reviews=[], intervals=converted))
        png(output / f"startup_{'A' if stage.chip == CHIP_A else 'B'}_{len(references)}.png", canvas)
    return references, hashes(source_files)


def legacy_reason(result: dict, config: dict) -> str:
    if result["intervals"]:
        return "submitted"
    raw = [row for row in result["candidate_reviews"] if ["yolo", config["variant"]] in row["origins"]]
    cnn = [row for row in result["candidate_reviews"]
           if ["cnn", config["variant"]] in row["origins"] and config["cnn_threshold"] in row["cnn_thresholds"]]
    supportive = [row for row in cnn if row["cnn_body_probability"] >= .7]
    if any(row["selection_status"] == "cnn_extent_not_corroborated" for row in supportive):
        return "cnn_extent_not_corroborated"
    if any(row["phase_score"] is not None and row["phase_score"] >= config["addition_threshold"]
           and row["extent_score"] is not None and row["extent_score"] < config["addition_threshold"]
           for row in supportive):
        return "legacy_dino_extent"
    if any(row["phase_score"] is not None and row["phase_score"] < config["addition_threshold"]
           for row in supportive):
        return "legacy_dino_phase"
    if raw and max(row["yolo_confidence"] for row in raw) < config["confidence"]:
        return "yolo_below_primary_and_cnn_not_supported"
    if not raw and not supportive:
        return "no_supported_proposal"
    return "selection_or_review_unresolved"


def blind_templates(chip_name: str, stages: list, output: Path, geometries: dict) -> None:
    sources = []
    for stage in stages:
        if stage.chip == CHIP_A and stage.phase == "target_0":
            continue
        for index, row in enumerate(stage.selected):
            path = stage.frame_path(row)
            view = stage.rectify(grayscale(path))
            contrast = float(np.percentile(view, 90) - np.percentile(view, 10))
            sources.append((stage, index, row, contrast))
    chosen = set()
    manifest = []
    for stratum, pool in (
        ("hard_phase", [r for r in sources if r[0].q1_label in (30, 40)]),
        ("low_contrast_or_wall_contact", sorted(sources, key=lambda r: r[-1])),
        ("routine", [r for r in sources if r[0].q1_label >= 50]),
    ):
        candidates = [r for r in pool if r[0].frame_path(r[2]) not in chosen]
        picked = candidates[:10] if stratum.startswith("low") else evenly_spaced(candidates, 10)
        for stage, _, row, _ in picked:
            path = stage.frame_path(row)
            chosen.add(path)
            label = f"{chip_name}_{len(manifest):02d}"
            view_path = output / f"{label}.npy"
            view = stage.rectify(grayscale(path))
            with view_path.open("xb") as stream:
                np.save(stream, view, allow_pickle=False)
            manifest.append(dict(id=label, source=str(path), source_sha256=digest(path), chip_group=stage.chip.name,
                                 flow_direction="right_to_left", view_path=str(view_path),
                                 view_sha256=sha256(view.tobytes()).hexdigest(),
                                 shape=list(view.shape), stratum=stratum,
                                 geometry_status=geometries[(stage.phase, stage.capture)]["status"],
                                 references=[], ignored_ranges=[], scoring_excluded_ranges=[],
                                 chapter2_phase_regions=[], reference_kind="pending_blind_annotation",
                                 raw_phase=None, roi_truncation=None, reviewer=None))
    write(output / f"blind_{chip_name}.json", dict(chip_id=stages[0].chip.name, frames=manifest,
                                                  startup=[], stratum_status="proposed from flow and image contrast",
                                                  pump_status="post_swap", blind_annotation_evidence=None))


def stage_replay(stages: list, old, candidate, head, output: Path) -> tuple[list, dict[str, str]]:
    results = []
    inputs = {}
    blind = output / "blind"
    blind.mkdir()
    for chip in (CHIP_A, CHIP_B):
        name = "A" if chip == CHIP_A else "B"
        chip_stages = [s for s in stages if s.chip == chip]
        references, sources = startup(next(s for s in chip_stages if s.q1_label == 50), output)
        inputs.update(sources)
        route = route_session(candidate, head, chip_id=chip.name, view_references=references)
        baseline = old.new_session()
        geometries = {}
        for stage in chip_stages:
            geometry = stage.precheck()
            geometries[(stage.phase, stage.capture)] = geometry
            stage_sources = hashes([stage.geometry_path, stage.capture / "session_summary.json",
                                    stage.capture / "frame_manifest.ndjson"])
            inputs.update(stage_sources)
            frames = []
            air = chip == CHIP_A and stage.phase == "target_0"
            session = route.new_session()
            for index, row in enumerate(stage.selected):
                path = stage.frame_path(row)
                source_hash = digest(path)
                if source_hash in sources:
                    raise ValueError("Startup original overlaps selection")
                inputs[str(path)] = source_hash
                view = stage.rectify(grayscale(path))
                left = baseline.predict(view)
                right = session.predict(view)
                if index in (0, 14, 29):
                    top, bottom = [overlay_intervals(view, value) for value in (left, right)]
                    canvas = cv2.resize(np.vstack((top, np.zeros((8, view.shape[1], 3), np.uint8), bottom)),
                                        None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
                    png(output / f"overlay_compare_{name}_{stage.phase}_{index:02d}.png", canvas)
                frames.append(dict(source=str(path), source_sha256=source_hash, elapsed_s=row["elapsed_s"],
                                   legacy_reason=legacy_reason(left, baseline.parameters),
                                   old=left, route1=right,
                                   feedback_allowed=geometry["feedback_allowed"] and not air,
                                   endpoint_truth=None))
            results.append(dict(chip=name, phase=stage.phase, readback=stage.readback, q1_label=stage.q1_label,
                                capture=str(stage.capture), geometry=geometry, air_stage_excluded=air,
                                frames=frames,
                                old_submissions=sum(bool(r["old"]["intervals"]) for r in frames),
                                candidate_submissions=sum(bool(r["route1"]["intervals"]) for r in frames),
                                old_reason_counts=dict(Counter(r["legacy_reason"] for r in frames))))
            print(name, stage.phase, results[-1]["old_submissions"], results[-1]["candidate_submissions"], flush=True)
        blind_templates(name, chip_stages, blind, geometries)
        stage = next(s for s in chip_stages if s.q1_label == 50)
        raw = grayscale(stage.frame_path(stage.selected[0]))
        view = stage.rectify(raw)
        batch = route.new_session()
        samples = [stage.rectify(grayscale(stage.frame_path(row))) for row in stage.selected[:2]]
        report = batch.review_many(samples, [batch.prepare(img) for img in samples])
        detector = default_config().detector
        observer = OnlineDropletObserver(directory=output / f"observer_{name}", detector_config=detector,
                                         walls=stage.walls, scale=scale()[0], reference=raw,
                                         reference_patch=[120, 24, 100, 90], reviewed_model=route)
        write(output / f"interface_{name}.json", dict(single_frame=route.predict(view)["model_calls"],
                                                     batch_count=len(report), observer_mode=observer.review_mode,
                                                     startup_hashes=sources,
                                                     startup_scope="analyst visual initialization, approximate endpoints "
                                                                   "and independent of selection; no geometry clearance"))
    return results, inputs


def matched_shrink(arms: dict) -> list[dict]:
    lookup = {(row["source_sha256"], tuple(m["reference"])): m
              for row in arms[MODES[0]] for m in row["score"]["matches"]}
    rows = []
    for row in arms[MODES[1]]:
        for match in row["score"]["matches"]:
            reference_length = float(np.diff(match["reference"])[0])
            new = float(np.diff(match["prediction"])[0])
            if new / reference_length >= .9:
                continue
            past = lookup.get((row["source_sha256"], tuple(match["reference"])))
            old = float(np.diff(past["prediction"])[0]) if past else None
            rows.append(dict(id=row["id"], source=row["source"], source_sha256=row["source_sha256"],
                             span_px=row["span_px"], reference=match["reference"],
                             old=past["prediction"] if past else None, isotropic=match["prediction"],
                             length_ratio=new / reference_length,
                             old_length_ratio=old / reference_length if old is not None else None,
                             isotropic_over_old_length_ratio=new / old if old is not None else None))
    return rows


def scaling_audit(old) -> tuple[dict, dict[str, str]]:
    source = ANALYSIS / "yolo_scaling_20261205/frames.json"
    archive = ANALYSIS / "droplet_all_history_joint_20261127"
    pilot = ANALYSIS / "chapter2_raw_review_20261202/frozen_labels.json"
    bootstrap = ANALYSIS / "chapter2_dino_neck_20261202/bootstrap_frozen_labels.json"
    extra = ANALYSIS / "chapter2_ablation_extra_originals_20261202/frozen_labels.json"
    nov10 = ANALYSIS / "chapter2_expanded_chip_inputs_20261202/nov10_frozen_labels.json"
    labels = {(chip, row["source_sha256"]): dict(row, flow_direction=flow)
              for chip, (flow, _, rows) in create_cohorts(archive, pilot, bootstrap).items() for row in rows}
    labels.update({(row["chip_group"], row["source_sha256"]): row for row in [*read(extra), *read(nov10)]})
    all_rows = [dict(row, chip=chip) for chip, arms in read(source).items() for row in matched_shrink(arms)]
    pools = {}
    sessions = [old.new_session(), old.new_session()]
    inputs = hashes([source, pilot, bootstrap, extra, nov10, archive / "known.json"])
    for row in all_rows:
        key = row["chip"], row["source_sha256"]
        label = labels[key]
        if key not in pools:
            view = archive_frame(label)
            inputs[str(Path(label["view_path"]))] = digest(Path(label["view_path"]))
            exposures = []
            for mode, session in zip(MODES, sessions, strict=True):
                session.parameters["preprocess_mode"] = mode
                session.metadata["flow_direction"] = label["flow_direction"]
                prep = session.prepare(view, ignored_ranges=label["ignored_ranges"])
                out = session.review(view, prep)
                _, transform = axial_yolo_input(view, preprocess_mode=mode, return_transform=True)
                errors = [abs(transform.inverse_x(transform.forward_x(float(x))) - x) for x in np.linspace(0, view.shape[1] - 1, 257)]
                if max(errors) >= 1e-4:
                    raise ValueError("Axial mapping round-trip exceeds frozen limit")
                exposures.append((out, max(errors)))
            pools[key] = exposures
        details = []
        for field, (review, error) in zip(("old", "isotropic"), pools[key], strict=True):
            endpoint = row[field]
            accepted = endpoint is not None and any(
                np.allclose(p, endpoint, atol=1e-3, rtol=0) for p in review["intervals"])
            chosen = [p for p in review["candidate_reviews"] if endpoint is not None
                      and np.allclose(p["interval"], endpoint, atol=1e-3, rtol=0)]
            raw = [p for p in review["candidate_reviews"] if ["yolo", "raw"] in p["origins"]
                   and overlap(p["interval"], row["reference"]) >= .25]
            raw.sort(key=lambda p: -overlap(p["interval"], row["reference"]))
            details.append(dict(reproduced=accepted, roundtrip_error_px=error,
                                submitted_origins=chosen[0]["origins"] if chosen else [],
                                submitted_selection_status=chosen[0]["selection_status"] if chosen else None,
                                replay_submissions=review["intervals"],
                                nearest_raw_yolo=raw[0]["interval"] if raw else None,
                                raw_yolo_confidence=raw[0]["yolo_confidence"] if raw else None))
        a, b = details
        raw_yolo = b["reproduced"] and b["submitted_selection_status"] in ("selected_yolo_primary", "selected_yolo_rescue")
        stage = "raw_yolo" if raw_yolo else "cnn_addition" if b["reproduced"] else "unreproduced"
        row.update(stage=stage,
                   old_trace=a, isotropic_trace=b)
    bins = defaultdict(list)
    for row in all_rows:
        span = row["span_px"]
        key = "<28" if span < 28 else "28–31" if span <= 31 else ">31"
        bins[key].append(row)
    return dict(count=len(all_rows), rows=all_rows,
                criterion="Isotropic matched prediction shorter than 90% of human-reference interval. "
                          "Paired old prediction absence is retained.",
                old_paired_matches=sum(row["old"] is not None for row in all_rows),
                additional_over_10_percent_shrink_vs_old=sum(
                    row["isotropic_over_old_length_ratio"] is not None
                    and row["isotropic_over_old_length_ratio"] < .9 for row in all_rows),
                stage_counts=Counter(row["stage"] for row in all_rows),
                buckets={key: dict(cases=len(items), stage_counts=Counter(r["stage"] for r in items),
                                   median_axial_length_ratio=float(np.median([r["length_ratio"] for r in items])))
                         for key, items in bins.items()},
                recommendation="Keep the established preprocessing for unvalidated widths. Validate proposals and "
                               "endpoints on width-held-out original images before considering an isotropic switch."), inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scaling-only", action="store_true",
                        help="Seal the corrected diagnostic in a new subdirectory of a completed audit")
    args = parser.parse_args()
    if args.scaling_only:
        if not (OUTPUT / "manifest.json").is_file():
            raise FileNotFoundError("A sealed parent audit is required")
        destination = OUTPUT / "scaling_verified"
        destination.mkdir()
        offline_models(destination)
        registry = read(DEFAULT_REGISTRY)
        old, models = load_yolo_bundle(Path(registry["bundle"]))
        if models[str(Path(registry["bundle"]))] != registry["sha256"]:
            raise ValueError("Default recognition bundle changed")
        diagnostics, sources = scaling_audit(old)
        if diagnostics["count"] != 33:
            raise ValueError(f"Expected the frozen 33 cases, found {diagnostics['count']}")
        write(destination / "scaling_attribution.json", diagnostics)
        seal(destination, code=[Path(__file__), ROOT / "tools/offline_sprint_io.py",
                                ROOT / "backend/vision/yolo_recognition.py",
                                ROOT / "backend/vision/recognition_preprocess.py"],
             inputs={**sources, **models, **hashes([OUTPUT / "manifest.json", DEFAULT_REGISTRY])})
        return
    OUTPUT.mkdir()
    offline_models(OUTPUT)
    registry_before = digest(DEFAULT_REGISTRY)
    old, candidate, head, components = load_arms()
    with ThreadPoolExecutor(max_workers=1) as worker:
        audit = worker.submit(hash_audit, OUTPUT, head)
        stages = [stage for chip in (CHIP_A, CHIP_B) for stage in archived_stages(chip)]
        results, inputs = stage_replay(stages, old, candidate, head, OUTPUT)
        diagnostics, extra = scaling_audit(old)
        leak_audit, receipts = audit.result()
    write(OUTPUT / "scaling_attribution.json", diagnostics)
    write(OUTPUT / "frames.json", results)
    registry_after = digest(DEFAULT_REGISTRY)
    if registry_after != registry_before:
        raise ValueError("Default registry hash changed")
    short = [{k: v for k, v in row.items() if k != "frames"} | {"denominator": len(row["frames"]),
             "control_eligible_frames": sum(bool(r["feedback_allowed"] and r["route1"]["intervals"]) for r in row["frames"])}
             for row in results]
    summary = dict(physical_diameter_validated=False, blind_labels_pending=True, leakage=leak_audit,
                   coverage=short, scaling_shrink_count=diagnostics["count"], registry_sha256=registry_after,
                   recognition_component_sha256=components)
    write(OUTPUT / "summary.json", summary)
    report = ["# 12 月 4 日双片视觉复核", "", "| 芯片 | 流量（Q1） | 壁线 | 旧链提交 | 路线一提交 |",
              "|---|---:|---|---:|---:|"]
    for row in short:
        report.append(f"| {row['chip']} | {row['q1_label']} | {row['geometry']['status']} | "
                      f"{row['old_submissions']}/{row['denominator']} | {row['candidate_submissions']}/{row['denominator']} |")
    report.extend(("", "提交统计来自实际推理。壁线门禁下的合格覆盖单独登记。盲标尚未填写。",
                   f"等比缩放缩水事件 {diagnostics['count']} 个。逐候选追踪见 scaling_attribution.json。"))
    with (OUTPUT / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(report) + "\n")
    seal(OUTPUT, code=[Path(__file__), ROOT / "tools/offline_sprint_vision.py", ROOT / "tools/offline_sprint_io.py",
                       ROOT / "backend/vision/route1_recognition.py", ROOT / "backend/vision/yolo_recognition.py",
                       ROOT / "backend/vision/per_chip_anomaly_dino.py", ROOT / "backend/vision/special_case_gate.py"],
         inputs={**components, **inputs, **extra, **receipts, **hashes([ROUTE_PROTOCOL, SCALE_FILE, DEFAULT_REGISTRY])})


if __name__ == "__main__":
    main()
