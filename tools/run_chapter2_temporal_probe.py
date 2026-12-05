"""Compare stationary-artifact checks using archived sparse and consecutive frames."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
import re

import cv2
import numpy as np
import torch

from backend.vision.default_recognition import _sha, load_yolo_bundle
from backend.vision.dino_gray_review import DinoGrayReviewer
from backend.vision.kymograph_guard import KymographGuardConfig, KymographTemporalGuard
from backend.vision.per_chip_anomaly_dino import TemporalBackgroundEstimator, route1_review_frame
from backend.vision.review_coordinates import bounded_channel_view
from backend.vision.route1_endpoint_model import JointEndpointRefiner
from backend.vision.route1_recognition import Route1Optics, Route1RecognitionSession, route1_proposal_inputs
from backend.vision.special_case_gate import SpecialCaseGateConfig
from tools.benchmark_chapter2_recognition import archive_frame, read, score_frame, write
from tools.benchmark_chapter2_route1_dino import fit_bank


CAPTURES = {"S100_run01": (27971, (447, 496)), "G3_S90_retry02": (8789, (440, 490))}


def frame_number(path):
    match = re.search(r"_hw(\d+)", path.stem)
    return int(match[1]) if match else None


def rectified(path, walls):
    source = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if source is None:
        raise ValueError(f"Unreadable source: {path}")
    return bounded_channel_view(source, walls)[0]


def touches(interval, zone):
    return min(interval[1], zone[1]) > max(interval[0], zone[0])


def replay_sequence(sequence, *, model, bank, reviewer, repaired, protected, flow, walls, endpoint=None):
    config = SpecialCaseGateConfig(flow_direction=flow)
    temporal = TemporalBackgroundEstimator()
    kymograph = KymographTemporalGuard(KymographGuardConfig(flow_direction=flow))
    normal = {}
    if endpoint is not None:
        optics = Route1Optics(cnn_endcap_guard=True, adaptive_endcap_evidence=True)
        dual = DinoGrayReviewer(endpoint["head"], backbone_sha256=endpoint["backbone"],
                                image_size=model.classifier.encoder.image_size, corroborate=True,
                                oil_gap_evidence="dual_endcaps", guard_weak_body=True)
        normal = {
            name: Route1RecognitionSession(model, bank, dual, optics=replace(optics, temporal_background=enabled),
                                           endpoint_refiner=endpoint["refiner"])
            for name, enabled in (("joint_without_background", False), ("joint_with_background", True))
        }
    previous = None
    results = []
    for idx, path, row in sequence:
        if previous != idx - 1:
            kymograph.reset()
        gray = archive_frame(row) if row else rectified(path, walls)
        excluded = row["ignored_ranges"] if row else []
        prepared = model.prepare(gray, ignored_ranges=excluded)
        options, native = route1_proposal_inputs(
            prepared, model.parameters["variant"], .1, optics=Route1Optics(), gray=gray,
        )

        def evaluate(picks, ignored, background=None, *, dino=reviewer, endcaps=False):
            return route1_review_frame(
                gray, picks, cnn_prob_native=native, gate_config=config, ignored_ranges=ignored,
                dino_bank=bank, dino_encoder=model.classifier.encoder, dino_gray_reviewer=dino,
                resolve_conflicting_evidence=True, expected_span_px_range=(20., 38.),
                foreground_background_gray=background,
                verify_cnn_endcaps=endcaps,
            )

        traces = kymograph.update(gray, [r["interval"] for r in options], cnn_prob_native=native)
        stationary = set(map(tuple, traces["rejected_stationary_intervals"]))
        arms = {
            "single_frame": evaluate(options, excluded),
            "median_foreground_residual": evaluate(options, excluded, temporal.background),
            "consecutive_kymograph": evaluate([r for r in options if tuple(r["interval"]) not in stationary], excluded),
            "fixed_mask": evaluate(options, [*excluded, protected]),
            "combined_dino_repair": evaluate(options, excluded, dino=repaired),
            "combined_dino_and_residual": evaluate(options, excluded, temporal.background, dino=repaired),
            "combined_dino_residual_and_endcaps": evaluate(
                options, excluded, temporal.background, dino=repaired, endcaps=True,
            ),
        }
        for name, session in normal.items():
            observed = session.review_ordered(gray, prepared, capture_id=str(path.parent), frame_number=idx)
            arms[name] = observed["route1_trace"]
        evaluated = {}
        for name, result in arms.items():
            pairs = result["size_feedback_eligible_intervals"]
            value = dict(
                submitted=len(pairs), submissions_touching_obstruction=sum(touches(p, protected) for p in pairs),
                foreground_holds=sum(r["final_status"] == "held_insufficient_transient_foreground"
                                     for r in result["records"]),
                intervals=pairs,
            )
            detected = result.get("detected_intervals", pairs)
            value["detected_intervals"] = detected
            value["detection_candidates_touching_obstruction"] = sum(touches(p, protected) for p in detected)
            if row:
                anchors = [r["detection_interval"] for r in result["records"]
                           if r.get("measurement_status") == "qualified_optical_size"] if name in normal else None
                scored = score_frame(row, gray.shape[1], pairs, None, association_intervals=anchors)
                detection_geometry = [r["detection_interval"] for r in result["records"]
                                      if r.get("measurement_status") in {"qualified_optical_size", "size_pending"}]
                detected_scored = score_frame(row, gray.shape[1], detection_geometry if name in normal else detected, None)
                value.update(matched=scored["score"]["matched"], bad=scored["bad"],
                             detected_labeled_touching_obstruction=sum(
                                 touches(m["reference"], protected) for m in detected_scored["score"]["matches"]
                             ),
                             matched_touching_obstruction=sum(
                                 touches(m["reference"], protected) for m in scored["score"]["matches"]
                             ))
            evaluated[name] = value
        results.append(dict(
            hardware_frame_id=idx, source=str(path), source_sha256=_sha(path), archive_id=row["id"] if row else None,
            predecessor_gap=idx-previous if previous is not None else None, background_prior_frames=temporal.frame_count,
            background_ready=temporal.is_ready, kymograph_depth=traces["buffer_depth"], arms=evaluated,
        ))
        previous = idx
        temporal.update(gray)
    return results


def summarize(rows):
    scores = {}
    for arm in rows[0]["arms"]:
        entries = [r["arms"][arm] for r in rows]
        labeled = [e for e in entries if "matched" in e]
        scores[arm] = dict(
            frames=len(entries), labeled_frames=len(labeled),
            obstruction_zone_submissions=sum(e["submissions_touching_obstruction"] for e in entries),
            foreground_holds=sum(e["foreground_holds"] for e in entries),
            matched_labeled=sum(e["matched"] for e in labeled),
            contaminated_labeled_frames=sum(bool(e["bad"]) for e in labeled),
            matched_labeled_touching_obstruction=sum(e["matched_touching_obstruction"] for e in labeled),
            detected_labeled_touching_obstruction=sum(e["detected_labeled_touching_obstruction"] for e in labeled),
        )
    return dict(
        arms=scores, foreground_ready=sum(r["background_ready"] for r in rows),
        ordered_frame_gaps=dict(Counter(str(r["predecessor_gap"]) for r in rows)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("core", "expanded", "output"):
        p.add_argument(f"--{key}", required=True, type=Path)
    p.add_argument("--endpoint", type=Path, help="Add paired ordered sessions with the frozen joint endpoint model")
    args = p.parse_args()
    protocol = read(args.core / "protocol.json")
    source = Path(protocol["arguments"]["bundle"])
    head = Path(protocol["arguments"]["head"])
    frozen = args.expanded / "frozen_groups.json"
    if _sha(frozen) != read(args.expanded / "protocol.json")["frozen_groups_sha256"]:
        raise ValueError("Expanded reference manifest changed")
    groups = [g for g in read(frozen) if Path(g["capture"]).name in CAPTURES]
    if len(groups) != len(CAPTURES):
        raise ValueError("Expected both artifact-containing views")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model, hashes = load_yolo_bundle(source)
    if hashes != protocol["model_hashes"] or _sha(head) != protocol["dino_head_sha256"]:
        raise ValueError("Archived weights changed")
    reviewer = DinoGrayReviewer(
        head, backbone_sha256=read(source)["components"]["dino_backbone"]["sha256"],
        image_size=model.classifier.encoder.image_size, corroborate=True,
    )
    repaired = DinoGrayReviewer(
        head, backbone_sha256=read(source)["components"]["dino_backbone"]["sha256"],
        image_size=model.classifier.encoder.image_size, corroborate=True,
        oil_gap_evidence="corroborated", guard_weak_body=True,
    )
    report = read(args.endpoint) if args.endpoint else None
    if report is not None and hashes != report["upstream_weights"]:
        raise ValueError("Temporal replay requires the endpoint model's frozen upstream weights")
    components = read(source)["components"]
    args.output.mkdir(parents=True, exist_ok=False)
    summaries = {}
    for group in groups:
        capture = Path(group["capture"])
        begin, protected = CAPTURES[capture.name]
        bank, _ = fit_bank(model, group["chip"], group["flow"], group["startup"])
        archived = {frame_number(Path(r["source"])): r for r in group["scoring"]}
        files = {frame_number(f): f for f in (capture / "frames").glob("*.png")}
        walls = group["scoring"][0]["walls"]
        if (None in archived or any(not np.array_equal(rectified(Path(r["source"]), walls), archive_frame(r))
                                    for r in archived.values())):
            raise ValueError(f"Registered view changed in {capture}")
        sparse = [(idx, Path(r["source"]), r) for idx, r in sorted(archived.items())]
        consecutive = [(i, files[i], archived.get(i)) for i in range(begin, begin + 40)]
        detector = model.new_session()
        detector.metadata["flow_direction"] = group["flow"]
        endpoint = None
        if report is not None:
            days = {r["day"] for r in group["scoring"]}
            day = next(iter(days))
            if len(days) != 1 or day not in report["nested_holdout"]:
                raise ValueError("The temporal capture needs its own held endpoint model")
            fold = report["nested_holdout"][day]
            model_path = args.endpoint.with_name(fold["model_file"])
            if day in fold["training_days"] or _sha(model_path) != fold["model_sha256"]:
                raise ValueError("Temporal endpoint fold has changed or includes the scored day")
            endpoint = dict(
                head=head, backbone=components["dino_backbone"]["sha256"],
                refiner=JointEndpointRefiner(model_path, yolo_sha256=components["yolo_model"]["sha256"],
                                             cnn_sha256=components["cnn_model"]["sha256"]),
            )
        results = {}
        for name, sequence in (("frozen_sparse", sparse), ("consecutive_40_frames", consecutive)):
            trace = replay_sequence(sequence, model=detector, bank=bank, reviewer=reviewer, repaired=repaired,
                                    protected=protected, flow=group["flow"], walls=walls, endpoint=endpoint)
            results[name] = summarize(trace)
            write(args.output / f"{capture.name}_{name}.json", dict(summary=results[name], frames=trace))
        summaries[capture.name] = results
        print(capture.name, flush=True)
    write(args.output / "summary.json", dict(
        capture_summaries=summaries, frozen_group_sha256=_sha(frozen), model_hashes=hashes,
        endpoint_report_sha256=_sha(args.endpoint) if args.endpoint else None,
        scope="Historical diagnostic. Obstruction-zone proposals on unlabeled consecutive frames are not labeled errors.",
        hardware_operations=0,
    ))


if __name__ == "__main__":
    main()
