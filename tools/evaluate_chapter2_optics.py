"""Compare the independently trained optical components on the frozen chip splits."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from backend.vision.ablation_diagnostics import MatchedDropletPair, signed_endpoint_error_summary
from backend.vision.default_recognition import _sha, load_yolo_bundle
from backend.vision.endpoint_review_policy import interval_review_status
from backend.vision.recognition_scoring import aggregate
from backend.vision.yolo_recognition import overlap
from tools.benchmark_chapter2_recognition import archive_frame, read, score_frame, selected_cnn, selected_yolo, write
from tools.train_chapter2_optics import phase_arrays, phase_network


CONFIDENCES = (0.1, 0.25, 0.5, 0.75)


def measure_route1(arms, args):
    from backend.vision.dino_gray_review import DinoGrayReviewer
    from backend.vision.route1_recognition import Route1RecognitionSession
    from tools import benchmark_chapter2_route1_dino as route

    base = arms["deployed"]
    reviewer = DinoGrayReviewer(
        args.dino_head, backbone_sha256=read(args.base)["components"]["dino_backbone"]["sha256"],
        image_size=base.classifier.encoder.image_size, corroborate=True,
    )
    cohorts = route.create_cohorts(args.archive, args.pilot, args.bootstrap)
    summary = {}
    for name, (flow, startup, held) in cohorts.items():
        if name == "candidate_day_20261105":
            continue
        bank, meta = route.fit_bank(base, name, flow, startup)
        configurations = {}
        for key, model in arms.items():
            detector = model.new_session()
            detector.metadata["flow_direction"] = flow
            detector.metadata.pop("optical_error_model", None)
            session = Route1RecognitionSession(detector, bank, reviewer, optics=None)
            results = [route.frame_replay(detector, row, bank, flow, session) for row in held]
            configurations[key] = dict(
                metrics=route.summarize(results)["arms"]["physics_chip_dino_and_trained_head"],
                dino_calls=sum(r["trained_calls"] for r in results),
                records=results,
            )
        write(args.output / f"route1_{name}.json", dict(startup=meta, arms=configurations))
        summary[name] = dict(startup=meta, arms={
            key: dict(metrics=value["metrics"], dino_calls=value["dino_calls"]) for key, value in configurations.items()
        })
        print(f"Route 1 {name}: {len(held)} frames", flush=True)
    return summary


def optical_intervals(prepared, proposals):
    return [r["interval"] for r in proposals if interval_review_status(
        r["interval"], prepared["native_shape"][1], prepared["ignored_ranges"],
    ) == "reviewable_candidate"]


def declared_arms(base, trained):
    yolo = base.new_session()
    yolo.yolo = trained.yolo
    cnn = base.new_session()
    cnn.cnn = trained.cnn
    # This arm selects raw boxes during inference. Keep the unused trained
    # endpoint variant available here for paired comparison on the base YOLO.
    cnn.mlp = trained.mlp
    new_endpoint = trained.new_session()
    new_endpoint.parameters["variant"] = "local_mlp"
    cnn_prior_endpoint = base.new_session()
    cnn_prior_endpoint.cnn = trained.cnn
    cnn_prior_endpoint.parameters["variant"] = "local_mlp"
    all_prior_endpoint = trained.new_session()
    all_prior_endpoint.mlp = base.mlp
    all_prior_endpoint.parameters["variant"] = "local_mlp"
    return dict(deployed=base, replace_yolo=yolo, replace_cnn=cnn,
                new_yolo_cnn=trained, new_yolo_cnn_endpoint=new_endpoint,
                new_cnn_prior_endpoint=cnn_prior_endpoint, new_yolo_cnn_prior_endpoint=all_prior_endpoint)


def endpoint_variants(p, anchor, score):
    options = [
        c["interval"] for c in selected_yolo(p, 0.1, "local_mlp") if c["yolo_confidence"] == score
    ]
    best = max(options, key=lambda pair: overlap(anchor, pair), default=anchor)
    if (overlap(anchor, best) < .5 or interval_review_status(
            best, p["native_shape"][1], p["ignored_ranges"]
    ) != "reviewable_candidate"):
        return anchor
    return best


def evaluate(arms, rows):
    records = []
    for row in rows:
        image = archive_frame(row)
        prepared = {k: model.prepare(image, ignored_ranges=row["ignored_ranges"])
                    for k, model in arms.items() if k != "new_yolo_cnn_endpoint"}
        prepared["new_yolo_cnn_endpoint"] = dict(prepared["new_yolo_cnn"],
                                                 session=arms["new_yolo_cnn_endpoint"]._session)
        deployed = prepared["deployed"]
        retrained = prepared["new_yolo_cnn"]
        pairs = {}
        for name, model in arms.items():
            result = model.review(image, prepared[name])
            pairs[name] = result["intervals"]
        for name, p in (("base", deployed), ("new", retrained)):
            for confidence in CONFIDENCES:
                pairs[f"{name}_yolo_{confidence}"] = optical_intervals(p, selected_yolo(p, confidence))
            for confidence in (0.3, 0.5, 0.7):
                pairs[f"{name}_cnn_{confidence}"] = optical_intervals(p, selected_cnn(p, confidence))
        result = {key: score_frame(row, image.shape[1], values, None) for key, values in pairs.items()}
        endpoint = []
        # Compare all endpoint arms from the same original YOLO anchor, independent of DINO decisions.
        new_endpoint = prepared["replace_cnn"]
        for match in result["base_yolo_0.25"]["score"]["matches"]:
            ref, anchor = match["reference"], match["prediction"]
            score = next(r["yolo_confidence"] for r in deployed["candidates"] if r["interval"] == anchor)
            endpoint.append(dict(reference=ref, raw=anchor,
                                 previously_trained=endpoint_variants(deployed, anchor, score),
                                 new_fit=endpoint_variants(new_endpoint, anchor, score)))
        records.append(dict(id=row["id"], day=row["day"], chip=row["chip_group"], source=row["source"],
                            source_sha256=row["source_sha256"], endpoints=endpoint, arms=result))
    return records


def summarize(records):
    arms = {}
    for key in records[0]["arms"]:
        entries = [r["arms"][key] for r in records]
        arms[key] = dict(**aggregate([item["score"] for item in entries]),
                         contaminated_frames=sum(i["bad"] > 0 for i in entries),
                         unknown_feedback_frames=sum(i["unknown"] > 0 for i in entries),
                         clean_length_frames=sum(i["clean_length"] for i in entries),
                         reference_frames=sum(i["frame_reference"] for i in entries))
    endpoint = [p for r in records for p in r["endpoints"]]
    paired = {}
    for name in ("raw", "previously_trained", "new_fit"):
        paired[name] = signed_endpoint_error_summary([
            MatchedDropletPair(*r["reference"], *r[name], *r["raw"]) for r in endpoint
        ])
    for baseline in ("raw", "previously_trained"):
        improvement = []
        for r in endpoint:
            ref = np.ptp(r["reference"])
            improvement.append(100 * (abs(np.ptp(r[baseline])-ref) - abs(np.ptp(r["new_fit"])-ref)) / ref)
        paired[f"delta_vs_{baseline}"] = dict(
            median_improvement_pp=float(np.median(improvement)) if improvement else None,
            improved=sum(float(x) > 1e-8 for x in improvement),
            worsened=sum(float(x) < -1e-8 for x in improvement),
        )
    return dict(frames=len(records), arms=arms, paired_endpoints=paired)


def phase_statistics(rows, checkpoints):
    import torch

    x, y, w = phase_arrays(rows)
    stats = {}
    for key, path in checkpoints.items():
        cnn, _ = phase_network(Path(path))
        with torch.inference_mode():
            p = cnn(x)[:, 0].sigmoid()
        pos = y == 1
        wt = lambda subset: float(w[subset].sum())
        stats[key] = dict(supervised_columns=len(x), water_columns=int(pos.sum()),
                          water_recall=wt(pos & (p >= .5)) / wt(pos),
                          carrier_specificity=wt(~pos & (p < .5)) / wt(~pos))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "experiment", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("dino-head", "archive", "pilot", "bootstrap"):
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--route1-only", action="store_true")
    args = parser.parse_args()
    optional = (args.dino_head, args.archive, args.pilot, args.bootstrap)
    if (args.route1_only or any(optional)) and not all(optional):
        parser.error("Route 1 replay requires --dino-head, --archive, --pilot and --bootstrap")
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    split = args.experiment / "splits.json"
    trained_path = args.experiment / "bundle.json"
    rows = read(split)
    base, base_hashes = load_yolo_bundle(args.base)
    trained, trained_hashes = load_yolo_bundle(trained_path)
    if _sha(split) != read(trained_path)["training"]["split_sha256"]:
        raise ValueError("Evaluation split no longer matches the training bundle")
    arms = declared_arms(base, trained)
    paths = {key: read(path)["components"]["cnn_model"]["path"]
             for key, path in (("base", args.base), ("new", trained_path))}
    summary = {}
    for fold in (() if args.route1_only else ("validation", "held")):
        fold_rows = rows[fold]
        data = evaluate(arms, fold_rows)
        chip_index = defaultdict(list)
        for r in data:
            chip_index[r["chip"]].append(r)
        summary[fold] = dict(overall=summarize(data), by_chip={k: summarize(v) for k, v in chip_index.items()},
                             cnn_phase=phase_statistics(fold_rows, paths))
        write(args.output / f"{fold}_frames.json", data)
        print(fold, len(data), flush=True)
    if args.dino_head is not None:
        summary["route1"] = measure_route1(arms, args)
    write(args.output / "summary.json", summary)
    write(args.output / "provenance.json", dict(base_sha256=base_hashes, trained_sha256=trained_hashes,
                                                route1_input_hashes={str(p): _sha(p) for p in optional if p and p.is_file()},
                                                evaluation_code_sha256=_sha(Path(__file__)), hardware_operations=0))


if __name__ == "__main__":
    main()
