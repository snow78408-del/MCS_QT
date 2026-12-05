"""Paired offline ablations of the installed recognition chain on archived original frames."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from backend.runtime_paths import user_data_dir
from backend.vision.ablation_diagnostics import MatchedDropletPair, signed_endpoint_error_summary
from backend.vision.default_recognition import _sha, load_yolo_bundle
from backend.vision.endpoint_review_policy import interval_review_status
from backend.vision.endpoint_shadow import bound_endpoint_proposals
from backend.vision.plug_geometry import equivalent_sphere_diameter_px
from backend.vision.recognition_preprocess import model_view
from backend.vision.recognition_scoring import aggregate, compare
from backend.vision.review_coordinates import bounded_channel_view, source_channel_length_ratios
from backend.vision.yolo_recognition import overlap


GRAY_FLOOR = 0.10
LENGTH_TOLERANCE = 0.10
DIAMETER_TOLERANCE = 0.01
ENDPOINT_THRESHOLDS = (0.3, 0.5, 0.7)
PHASE_LABELS = ("complete", "unbroken_filament", "half_droplet", "occlusion", "roi_truncated",
                "other_unmatched", "unscored")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def get_frames(archive, extra_paths):
    index = {r["source_sha256"]: r for r in read(archive / "known.json")}
    fresh = archive / "genuine_new_source/frozen_labels.json"
    freeze = read(fresh.with_name("reference_freeze.json"))
    if _sha(fresh) != freeze["choices_reference_hash"]:
        raise ValueError("Archived new-source labels changed")
    frames = [
        dict(index[h], cohort=cohort)
        for cohort in ("history", "late")
        for h in read(archive / cohort / "split.json")["test"]
    ]
    frames.extend(dict(r, cohort="late_new_originals") for r in read(fresh))
    for extra in extra_paths:
        if _sha(extra) != read(extra.with_name("reference_freeze.json"))["frozen_labels_sha256"]:
            raise ValueError(f"Frozen supplemental references changed: {extra}")
        frames.extend(read(extra))
    if len({r["source_sha256"] for r in frames}) != len(frames):
        raise ValueError("A source cannot occur twice in the ablation")
    return frames


def phase_regions(row):
    regions = [(a, b, "unbroken_filament") for a, b in row.get("known_connected_ranges", [])]
    if row.get("role") == "new_original" and row.get("previous_id") in ("N01", "N02"):
        # Ends of the explicitly marked connected region in the archived contact-region audit.
        regions += [(a, b, "unbroken_filament") for a, b in row["scoring_excluded_ranges"][-1:]]
    regions += [tuple(region) for region in row.get("chapter2_phase_regions", [])]
    return regions


def chip_group(row):
    group = row["chip_group"]
    if group == "replacement_02_20261126" and "private_chip_20261126_replacement_02" in Path(row["source"]).parts:
        return "private_chip_20261126_replacement_02"
    return group


def run_crop_challenge(model, archive, frames):
    """Rerun existing annotation-local crops, outside end-to-end scoring."""
    challenge_path = archive / "disputed_dino_actual_candidates_20261127/connected_challenge.json"
    frozen = read(challenge_path)
    by_hash = {r["source_sha256"]: r for r in frames}
    by_frame = defaultdict(list)
    for candidate in frozen["records"]:
        by_frame[candidate["source_sha256"]].append(candidate)
    results = []
    crops = 0
    for source_hash, candidates in by_frame.items():
        row = by_hash[source_hash]
        image = archive_frame(row)
        normalized, matrix = model_view(image, dict(channel_span_px=31, row_center=True))
        scaled = [[matrix[0, 0] * v for v in c["pair"]] for c in candidates]
        review = model.classifier.review_candidates(normalized, scaled)
        crops += review["encoder_crops"]
        for c, opinion in zip(candidates, review["reviews"], strict=True):
            results.append(dict(id=c["id"], source_sha256=source_hash, reference=c["reference"],
                                interval=c["pair"], opinion=opinion, passed=min(
                                    opinion["phase_score"], opinion["extent_score"]
                                ) >= model.parameters["addition_threshold"]))
    totals = defaultdict(Counter)
    for r in results:
        totals[r["reference"]]["crops"] += 1
        totals[r["reference"]]["passed"] += int(r["passed"])
    return dict(
        manifest_sha256=_sha(challenge_path), frame_count=len(by_frame), encoder_crops=crops,
        threshold=model.parameters["addition_threshold"], by_label=totals, cases=results,
    )


def archive_frame(row):
    source, view = Path(row["source"]), Path(row["view_path"])
    if _sha(source) != row["source_sha256"]:
        raise ValueError(f"Source changed for {row['id']}")
    image = np.load(view, allow_pickle=False)
    if (list(image.shape) != row["shape"] or image.dtype != np.uint8
            or hashlib.sha256(image.tobytes()).hexdigest() != row["view_sha256"]):
        raise ValueError(f"Unexpected view format for {row['id']}")
    return image


def selected_yolo(prepared, confidence, variant="raw"):
    return [
        r for r in prepared["candidates"]
        if ["yolo", variant] in r["origins"] and r["yolo_confidence"] >= confidence
    ]


def selected_cnn(prepared, threshold):
    return [
        r for r in prepared["candidates"]
        if ["cnn", "raw"] in r["origins"] and threshold in r["cnn_thresholds"]
    ]


def intervals(rows, prepared):
    return [
        r["interval"] for r in rows
        if interval_review_status(r["interval"], prepared["native_shape"][1], prepared["ignored_ranges"])
        == "reviewable_candidate"
    ]


def endpoint_pairs(anchor, prepared):
    span = prepared["native_shape"][0] - 1
    width = prepared["native_shape"][1]
    matched = {}
    for threshold in ENDPOINT_THRESHOLDS:
        best = max(
            (r["interval"] for r in selected_cnn(prepared, threshold)),
            key=lambda p: overlap(anchor, p),
            default=anchor,
        )
        if overlap(anchor, best) >= 0.5 and best is not anchor:
            bounded = bound_endpoint_proposals([anchor], [best], width, max_shift_px=0.3 * span)[0]
            if bounded == tuple(best) and interval_review_status(
                bounded, width, prepared["ignored_ranges"]
            ) == "reviewable_candidate":
                matched[threshold] = bounded
    single = matched.get(0.5, anchor)
    multi = np.median(list(matched.values()), axis=0).tolist() if len(matched) >= 2 else single
    anchor_confidence = next(
        r["yolo_confidence"] for r in selected_yolo(prepared, GRAY_FLOOR) if r["interval"] == anchor
    )
    mlp = max(
        (r for r in selected_yolo(prepared, GRAY_FLOOR, "local_mlp") if r["yolo_confidence"] == anchor_confidence),
        key=lambda r: overlap(anchor, r["interval"]),
        default=None,
    )
    learned = (
        mlp["interval"] if mlp and overlap(anchor, mlp["interval"]) >= 0.5
        and interval_review_status(mlp["interval"], width, prepared["ignored_ranges"])
        == "reviewable_candidate" else anchor
    )
    return dict(anchor=anchor, single=list(single), multi=list(multi), installed_mlp=learned,
                supported_thresholds=list(matched))


def conditional_diameter(row, image):
    if row.get("cohort") == "history" or not row.get("walls"):
        return None
    session = Path(row.get("session") or Path(row["source"]).parent.parent)
    plan_path = session / "effective_plan.json"
    if not (session / "registered_geometry.json").is_file() or not plan_path.is_file():
        return None
    plan = read(plan_path)
    optics, device = plan.get("online_recognition", {}), plan.get("apparatus", {})
    width = optics.get("channel_width_um") or device.get("channel_width_um")
    depth = optics.get("channel_depth_um") or device.get("channel_height_um")
    if not width or not depth:
        return None
    source = cv2.imdecode(np.fromfile(row["source"], np.uint8), cv2.IMREAD_GRAYSCALE)
    rectified, matrix, _ = bounded_channel_view(source, row["walls"])
    if not np.array_equal(rectified, image):
        return None
    correction = optics.get("volume_correction", 1.0)

    def measure(pairs):
        ratios = source_channel_length_ratios(pairs, matrix, image.shape)
        return [equivalent_sphere_diameter_px(width * ratio, depth, width, correction) for ratio in ratios]

    return measure


def score_frame(row, image_width, proposals, measure, *, fixed_labels=None, association_intervals=None,
                prefer_cardinality=False):
    excluded = [*row["ignored_ranges"], *row["scoring_excluded_ranges"]]
    refs = row["references"]
    score = compare(proposals, refs, image_width, excluded, association_intervals=association_intervals,
                    prefer_cardinality=prefer_cardinality)
    matched = {tuple(pair["prediction"]) for pair in score["matches"]}
    extras = {tuple(pair) for pair in score["extra_predictions"]}
    partial = row.get("partial_positive", False)
    phases = phase_regions(row)
    labels = []
    locations = proposals if association_intervals is None else association_intervals
    for pair, location in zip(proposals, locations, strict=True):
        if fixed_labels is not None:
            labels.append(fixed_labels[tuple(pair)])
            continue
        if tuple(pair) in matched:
            labels.append("complete")
            continue
        overlapping = {
            kind for a, b, kind in phases
            if min(location[1], b) - max(location[0], a) > 0.5 * (location[1] - location[0])
        }
        if not overlapping and tuple(pair) in extras and not partial:
            overlapping = {"other_unmatched"}
        labels.append(next(iter(overlapping)) if len(overlapping) == 1 else "unscored")
    if partial:
        score.update(extra=0, extra_predictions=[], predictions_excluded_from_scoring=len(proposals) - len(matched))
    bad = sum(label not in ("complete", "unscored") for label in labels)
    unknown = labels.count("unscored")
    evidence = not partial and bool(refs)
    length_error = None
    if evidence and proposals:
        measured = np.mean([b - a for a, b in proposals])
        reference = np.mean([b - a for a, b in refs])
        length_error = abs(float(measured / reference - 1))
    pred_diameter = reference_diameter = None
    if evidence and measure is not None:
        try:
            reference_diameter = float(np.mean(measure(refs)))
            if proposals:
                pred_diameter = float(np.mean(measure(proposals)))
        except ValueError:
            # Invalid very short candidates cannot supply a diameter.
            pass
    diameter_error = (
        abs(pred_diameter / reference_diameter - 1)
        if pred_diameter is not None and reference_diameter is not None else None
    )
    return dict(
        score=score, proposals=proposals, labels=labels, bad=bad, unknown=unknown,
        frame_reference=evidence, zero_reference_scope=not partial and not refs and not excluded,
        length_relative_error=length_error, diameter_relative_error=diameter_error,
        conditional_reference_um=reference_diameter, conditional_feedback_um=pred_diameter,
        clean_length=evidence and bad == unknown == 0 and length_error is not None
        and length_error <= LENGTH_TOLERANCE,
        clean_diameter=evidence and bad == unknown == 0 and diameter_error is not None
        and diameter_error <= DIAMETER_TOLERANCE,
    )


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def infer(model, row, image):
    measure = conditional_diameter(row, image)
    synchronize()
    start = perf_counter()
    prepared = model.prepare(image, ignored_ranges=row["ignored_ranges"])
    synchronize()
    prepared_at = perf_counter()
    production = model.review(image, prepared)
    synchronize()
    primary_at = perf_counter()
    gray_model = model.new_session()
    gray_model.parameters.update(review_confidence=GRAY_FLOOR,
                                 rescue_phase_min=model.parameters["addition_threshold"],
                                 rescue_extent_min=model.parameters["addition_threshold"])
    gray_prepared = dict(prepared, session=gray_model._session)
    gray = gray_model.review(image, gray_prepared)
    synchronize()
    gray_at = perf_counter()
    no_addition = model.new_session()
    no_addition.parameters["allow_cnn_additions"] = False
    production_reviews = production["candidate_reviews"]
    retained = [
        {k: production_reviews[i][k] for k in ("phase_score", "extent_score")}
        for i in no_addition._review_indices(prepared)
    ]
    without_cnn = no_addition._finish_review(
        image, prepared, {"reviews": retained, "encoder_crops": None}
    )
    raw = selected_yolo(prepared, model.parameters["confidence"])
    wide = selected_yolo(prepared, GRAY_FLOOR)
    cnn = selected_cnn(prepared, model.parameters["cnn_threshold"])
    by_interval = {tuple(r["interval"]): r for r in gray["candidate_reviews"]}
    cnn_min = model.parameters["addition_threshold"]
    no_yolo = [
        r for r in cnn if r["cnn_body_probability"] >= 0.7 and
        min(by_interval[tuple(r["interval"])][k] for k in ("phase_score", "extent_score")) >= cnn_min
    ]
    # Preserve the exact YOLO pool and geometry. Here DINO alone filters the gray zone.
    # The high-confidence anchors bypass this experimental filter in both arms.
    wide_reviewed = [
        r for r in wide if r["yolo_confidence"] >= model.parameters["confidence"] or
        min(by_interval[tuple(r["interval"])][k] for k in ("phase_score", "extent_score")) >= cnn_min
    ]
    mlp_model = model.new_session()
    mlp_model.parameters["variant"] = "local_mlp"
    mlp = mlp_model.review(image, dict(prepared, session=mlp_model._session))
    guesses = {
        "deployed": production["intervals"],
        "no_cnn_additions": without_cnn["intervals"],
        "cnn_only_reviewed": intervals(no_yolo, prepared),
        "cnn_candidate_entry": intervals(cnn, prepared),
        "yolo_candidate_entry": intervals(raw, prepared),
        "wide_yolo_without_dino": intervals(wide, prepared),
        "wide_yolo_with_gray_dino": intervals(wide_reviewed, prepared),
        "deployed_with_gray_dino": gray["intervals"],
        "deployed_with_mlp": mlp["intervals"],
    }
    scored = {arm: score_frame(row, image.shape[1], pairs, measure) for arm, pairs in guesses.items()}
    endpoint = [
        dict(reference=m["reference"], **endpoint_pairs(m["prediction"], prepared))
        for m in scored["yolo_candidate_entry"]["score"]["matches"]
    ]
    # Match once in the wider pool so a rejection cannot remap the candidate's label.
    wide_labels = dict(zip(map(tuple, guesses["wide_yolo_without_dino"]),
                           scored["wide_yolo_without_dino"]["labels"], strict=True))
    scored["wide_yolo_with_gray_dino"] = score_frame(
        row, image.shape[1], guesses["wide_yolo_with_gray_dino"], measure, fixed_labels=wide_labels
    )
    return dict(
        id=row["id"], source=row["source"], source_sha256=row["source_sha256"], view_sha256=row["view_sha256"],
        day=row["day"], group=chip_group(row), archived_group=row["chip_group"], cohort=row["cohort"],
        flow_direction=row.get("flow_direction"),
        q1=row.get("q1"), q2=row.get("q2"), within_stage_s=row.get("t", row.get("target_s")),
        operator_exact=row.get("operator_exact", False),
        reference_kind=row["reference_kind"], partial_positive=row.get("partial_positive", False),
        reference=row["references"], ignored_ranges=row["ignored_ranges"],
        scoring_excluded_ranges=row["scoring_excluded_ranges"], phase_regions=phase_regions(row),
        endpoint=endpoint, arms=scored,
        wide_candidate_decisions=[
            dict(interval=r["interval"], confidence=r["yolo_confidence"], label=wide_labels[tuple(r["interval"])],
                 in_gray_zone=r["yolo_confidence"] < model.parameters["confidence"],
                 submitted_with_dino=r["interval"] in guesses["wide_yolo_with_gray_dino"],
                 review=by_interval[tuple(r["interval"])])
            for r in wide if tuple(r["interval"]) in wide_labels
        ],
        production_reviews=production_reviews, gray_reviews=gray["candidate_reviews"],
        mlp_reviews=mlp["candidate_reviews"],
        model_calls=dict(deployed=production["model_calls"], gray=gray["model_calls"], mlp=mlp["model_calls"]),
        timings_ms=dict(deployed=(primary_at - start) * 1000, prepare=(prepared_at - start) * 1000,
                        deployed_dino=(primary_at - prepared_at) * 1000, gray_dino=(gray_at - primary_at) * 1000),
    )


def summarize(records):
    def q(values, percentile):
        return float(np.percentile(values, percentile)) if values else None

    arms = {}
    for name in records[0]["arms"]:
        full_scope = [r["arms"][name] for r in records if not r["partial_positive"]]
        partial_scope = [r["arms"][name] for r in records if r["partial_positive"]]
        arms[name] = dict(
            **aggregate([d["score"] for d in full_scope]),
            positive_only_references=sum(d["score"]["reference_count"] for d in partial_scope),
            positive_only_matched=sum(d["score"]["matched"] for d in partial_scope),
            feedback_frames=sum(bool(d["proposals"]) for d in full_scope),
            frame_reference_count=sum(d["frame_reference"] for d in full_scope),
            contaminated_frames=sum(d["bad"] > 0 for d in full_scope),
            frames_with_unscored_feedback=sum(d["unknown"] > 0 for d in full_scope),
            no_reference_feedback_frames=sum(d["zero_reference_scope"] and bool(d["proposals"]) for d in full_scope),
            clean_length_feedback_frames=sum(d["clean_length"] for d in full_scope),
            diameter_reference_count=sum(d["conditional_reference_um"] is not None for d in full_scope),
            clean_conditional_diameter_feedback_frames=sum(d["clean_diameter"] for d in full_scope),
        )
    pairs = [p for r in records if not r["partial_positive"] for p in r["endpoint"]]
    endpoint = {}
    for arm in ("anchor", "single", "multi", "installed_mlp"):
        rows = [MatchedDropletPair(*p["reference"], *p[arm], *p["anchor"]) for p in pairs]
        baseline = "single" if arm == "multi" else "anchor"
        delta = [
            100 * (abs(np.ptp(p[baseline]) - np.ptp(p["reference"]))
                   - abs(np.ptp(p[arm]) - np.ptp(p["reference"]))) / np.ptp(p["reference"])
            for p in pairs
        ]
        endpoint[arm] = dict(
            **signed_endpoint_error_summary(rows),
            changed_anchors=sum(p["anchor"] != p[arm] for p in pairs),
            pairwise_baseline=baseline, pairwise_improvement_median_pp=q(delta, 50),
            pairwise_improved=sum(bool(v > 1e-8) for v in delta),
            pairwise_worsened=sum(bool(v < -1e-8) for v in delta),
        )
    decisions = [c for r in records for c in r["wide_candidate_decisions"]]
    dino = {}
    for label in PHASE_LABELS:
        pool = [c for c in decisions if c["label"] == label]
        gray = [c for c in pool if c["in_gray_zone"]]
        dino[label] = dict(
            wide=len(pool), gray=len(gray), gray_submitted=sum(c["submitted_with_dino"] for c in gray),
            rejected=sum(not c["submitted_with_dino"] for c in gray),
            gray_rejection_rate=(sum(not c["submitted_with_dino"] for c in gray) / len(gray) if gray else None),
        )
    sensitivity = []
    gray_only = [c for c in decisions if c["in_gray_zone"]]
    for threshold in (0, 0.1, 0.2, 0.35, 0.5, 0.75, 0.9):
        passed = Counter(c["label"] for c in gray_only if min(
            c["review"]["phase_score"], c["review"]["extent_score"]
        ) >= threshold)
        sensitivity.append(dict(threshold=threshold, passed_by_label={k: passed[k] for k in PHASE_LABELS}))
    return dict(frames=len(records), arms=arms, endpoint=endpoint, dino_candidates=dino,
                retrospective_dino_score_sensitivity=sensitivity,
                model_calls={arm: dict(sum((Counter(r["model_calls"][arm]) for r in records), Counter()))
                             for arm in records[0]["model_calls"]},
                timings_ms={k: dict(median=q([r["timings_ms"][k] for r in records], 50),
                                    p95=q([r["timings_ms"][k] for r in records], 95))
                            for k in records[0]["timings_ms"]})


def axial_scatter_diagnostic(records):
    """Use a single archived 40/20 condition with true operator endpoints."""
    eligible = [
        r for r in records if r["day"] == "20261105" and r["q1"] == 40 and r["q2"] == 20
        and r["operator_exact"] and Path(r["source"]).parent.parent.name == "G1_40_50_remeasure02"
    ]
    samples = []
    for r in sorted(eligible, key=lambda x: x["within_stage_s"]):
        score = r["arms"]["deployed"]["score"]
        matches = score["matches"]
        if matches and score["missed"] == score["extra"] == 0 and r["arms"]["deployed"]["unknown"] == 0:
            samples.append(dict(id=r["id"], time_s=r["within_stage_s"],
                                manual=float(np.mean([np.ptp(m["reference"]) for m in matches])),
                                automatic=float(np.mean([np.ptp(m["prediction"]) for m in matches]))))
    if len(samples) < 2:
        return dict(total_frames=len(eligible), paired_frames=len(samples), samples=samples, statistics=None)
    auto = np.asarray([r["automatic"] for r in samples])
    manual = np.asarray([r["manual"] for r in samples])
    error = auto - manual
    cov = float(np.cov(error, manual, ddof=1)[0, 1])
    return dict(
        total_frames=len(eligible), paired_frames=len(samples), samples=samples,
        statistics=dict(automatic_sd_px=float(np.std(auto, ddof=1)), reference_sd_px=float(np.std(manual, ddof=1)),
                        algorithm_bias_px=float(np.mean(error)), paired_error_sd_px=float(np.std(error, ddof=1)),
                        covariance_px2=cov),
        same_frame_means=True, physical_measurement_accepted=False,
        reviewer_repeatability_available=False, independent_windows_available=False,
    )


def main():
    base = user_data_dir() / "analysis"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=base / "droplet_all_history_joint_20261127")
    parser.add_argument("--bundle", type=Path, default=base / "online_default_mpc_20261115_v15/deployment/bundle.json")
    parser.add_argument("--extra-frames", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows = get_frames(args.archive, args.extra_frames)
    bundle = read(args.bundle)
    model, sources = load_yolo_bundle(args.bundle)
    if model.mlp is None or model.parameters["variant"] != "raw" or not model.parameters["allow_cnn_additions"]:
        raise ValueError("The declared ablation uses the archived raw/soft-fusion deployment with endpoint weights")
    train = bundle["training"]
    development = set(train["train_source_sha256"] + train["validation_source_sha256"])
    validation = Path(bundle["validation"]["path"])
    development.update(read(validation)["source_sha256"])
    training_root = args.bundle.parents[1]
    component_training = {}
    for name, path, key in (
        ("cnn_model", "cnn/shared/completion.json", "training_source_sha256"),
        ("endpoint_mlp", "endpoint_mlp/shared/completion.json", "source_sha256"),
        ("dino_head", "review_heads/shared/completion.json", "training_source_sha256"),
    ):
        manifest_path = training_root / path
        manifest = read(manifest_path)
        if manifest["model_sha256"] != bundle["components"][name]["sha256"]:
            raise ValueError(f"Training lineage model mismatch: {name}")
        hashes = set(manifest[key])
        development.update(hashes)
        component_training[name] = dict(hash_count=len(hashes), manifest_sha256=_sha(manifest_path))
    yolo_path = training_root / "yolo/completion.json"
    yolo_training = read(yolo_path)
    if yolo_training["best_sha256"] != bundle["components"]["yolo_model"]["sha256"]:
        raise ValueError("YOLO training lineage model mismatch")
    yolo_hashes = set(yolo_training["split"]["train_source_sha256"]
                      + yolo_training["split"]["validation_source_sha256"])
    development.update(yolo_hashes)
    component_training["yolo_model"] = dict(hash_count=len(yolo_hashes), manifest_sha256=_sha(yolo_path))
    dev_rows_path = training_root / "dataset/rows.json"
    dev_rows = read(dev_rows_path)
    known = read(args.archive / "known.json")
    dev_days = sorted({r["day"] for r in [*dev_rows, *known] if r["source_sha256"] in development})
    matched_dev = {r["source_sha256"] for r in [*dev_rows, *known]} & development
    if matched_dev != development:
        raise ValueError("Training lineage contains unmapped original sources")
    lineage = dict(task_development_days=dev_days, task_development_hashes=len(development),
                   task_development_hashes_resolved=len(matched_dev),
                   task_component_training=component_training,
                   historical_folds_used_only_for_sampling=True,
                   generic_pretraining_corpus_image_exposure="not independently provable",
                   source_hashes=sources, deployment_dataset_rows_sha256=_sha(dev_rows_path),
                   input_manifest_hashes={
                       str(p): _sha(p) for p in (args.archive / "known.json", args.archive / "history/split.json",
                                                args.archive / "late/split.json",
                                                args.archive / "genuine_new_source/frozen_labels.json",
                                                *args.extra_frames)},
                   script_sha256=_sha(Path(__file__)), device=str(model.device),
                   parameters=model.parameters, gray_floor=GRAY_FLOOR,
                   gray_phase_and_extent_min=model.parameters["addition_threshold"],
                   length_tolerance=LENGTH_TOLERANCE, conditional_diameter_tolerance=DIAMETER_TOLERANCE,
                   physical_measurement_accepted=False, hardware_operations=0)
    write(args.output / "protocol.json", lineage)
    image = archive_frame(rows[0])
    infer(model, rows[0], image)
    records = []
    with (args.output / "frames.ndjson").open("x", encoding="utf-8") as stream:
        for i, row in enumerate(rows, 1):
            record = infer(model, row, archive_frame(row))
            record.update(task_development_day=row["day"] in dev_days,
                          task_development_exact_source=row["source_sha256"] in development)
            records.append(record)
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            if i % 25 == 0 or i == len(rows):
                stream.flush()
                print(f"{i}/{len(rows)} frames", flush=True)
    cohorts = defaultdict(list)
    chips = defaultdict(list)
    for r in records:
        cohorts[r["cohort"]].append(r)
        chips[(r["cohort"], r["group"])].append(r)
    challenge = [r for r in records if any(kind != "roi_truncated" for _, _, kind in r["phase_regions"])]
    summary = dict(cohorts={k: summarize(v) for k, v in cohorts.items()},
                   by_chip={f"{k[0]}/{k[1]}": summarize(v) for k, v in chips.items()},
                   labeled_phase_challenge=summarize(challenge) if challenge else None,
                   exact_development_intersections=sum(r["task_development_exact_source"] for r in records))
    write(args.output / "summary.json", summary)
    write(args.output / "fixed_crop_challenge.json", run_crop_challenge(model, args.archive, rows))
    write(args.output / "axial_scatter_diagnostic.json", axial_scatter_diagnostic(records))
    with (args.output / "per_chip.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        table = [
            dict(group=group, arm=arm, **stats)
            for group, result in summary["by_chip"].items() for arm, stats in result["arms"].items()
        ]
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
