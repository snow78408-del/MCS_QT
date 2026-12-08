"""Train and verify Route 1's DINO gray-zone connection and truncation heads."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from backend.vision.default_recognition import _sha, load_yolo_bundle
from backend.vision.dino_gray_review import BODY_TASK, NECK_TASK, SCHEMA, DinoGrayReviewer, truncation_features
from backend.vision.per_chip_anomaly_dino import encode_route1_views
from backend.vision.route1_recognition import Route1RecognitionSession
from tools.benchmark_chapter2_recognition import archive_frame, read, score_frame, write
from tools.benchmark_chapter2_route1_dino import create_cohorts, fit_bank, frame_replay, proposal_input, summarize
from tools.train_recognition_reviewers import truncated_review_examples


FIT_DAYS = ("20261026", "20261105", "20261112", "20261117")
SELECT_DAYS = ("20261118",)
# Morphology labels for connection and ROI clipping classification only.
# These intervals must never enter endpoint regression or size calibration.
CONTINUOUS = {2, 3, 7, 14, 15}
CONNECTED_HEADS = {
    6: [(280, 347), (284, 353), (291, 359)],
    12: [(114, 175), (118, 181), (124, 192)],
    13: [(432, 491), (437, 497), (440, 502)],
    17: [(381, 454), (390, 457), (399, 467)],
}
ROI_TRUNCATED = {4: [(1, 67), (445, 500)]}


def audit_classification_intervals(known, semantic):
    from tools.chip2_pancake_generation import native_caps

    result = []
    for row in known:
        ordinal = semantic.get(row["source_sha256"], {}).get("ordinal_1_based")
        regions = [(pair, task) for pairs, task in ((CONNECTED_HEADS, NECK_TASK), (ROI_TRUNCATED, BODY_TASK))
                   for pair in pairs.get(ordinal, [])]
        if not regions:
            continue
        image = archive_frame(row)
        for interval, task in regions:
            assert task in {NECK_TASK, BODY_TASK}
            caps = native_caps(image, interval)
            offsets = ([edge["cuts"]["0.5"] - x for edge, x in zip(caps["caps"], interval, strict=True)]
                       if caps is not None else None)
            result.append(dict(source_sha256=row["source_sha256"], ordinal=ordinal, task=task,
                               interval=interval, optical_offset_px=offsets,
                               endpoint_regression_eligible=False, size_calibration_eligible=False))
    resolved = [row["optical_offset_px"] for row in result if row["optical_offset_px"] is not None]
    return dict(regions=result, total=len(result), resolved=len(resolved),
                median_absolute_offset_px=float(np.median(np.abs(resolved))) if resolved else None)


def evenly_spaced(rows, limit):
    rows = sorted(rows, key=lambda row: row["source"])
    if len(rows) <= limit:
        return rows
    return [rows[i] for i in np.linspace(0, len(rows) - 1, limit).round().astype(int)]


def choose_rows(known, days, semantic):
    selected = []
    for day in days:
        pool = [row for row in known if row["day"] == day and row.get("flow_direction")]
        exact = [r for r in pool if r.get("operator_exact") and r["references"]]
        selected.extend(evenly_spaced(exact, 18))
        selected.extend(r for r in pool if r["source_sha256"] in semantic and (
            r not in exact or semantic[r["source_sha256"]].get("reviewed_hard_cases")
        ))
    return list({r["source_sha256"]: r for r in selected}.values())


def labeled_batches(model, row, gray, sem):
    """Never turn an unannotated or excluded candidate into a class label."""
    ordinal = sem.get("ordinal_1_based")
    width = gray.shape[1]
    pairs = [(tuple(pair), "complete", "reviewed_complete") for pair in row["references"]]
    pairs.extend([(pair, NECK_TASK, "assistant_localized_user_confirmed_filament")
                  for pair in CONNECTED_HEADS.get(ordinal, [])])
    pairs.extend([(pair, BODY_TASK, "visually_cropped_measurement_view")
                  for pair in ROI_TRUNCATED.get(ordinal, [])])
    assert all(label in {NECK_TASK, BODY_TASK} for _, label, kind in pairs
               if kind in {"assistant_localized_user_confirmed_filament", "visually_cropped_measurement_view"})
    pairs.extend(sem.get("reviewed_hard_cases", ()))
    if ordinal in CONTINUOUS:
        for center in np.linspace(65, width - 65, 6):
            pairs.append(((center - 30, center + 30), NECK_TASK, "user_confirmed_continuous_liquid"))
    proposals, _ = proposal_input(model, row, gray)
    guesses = [list(p["interval"]) for p in proposals]
    scored = score_frame(row, width, guesses, None)["score"]
    for match in scored["matches"]:
        if abs(match["signed_relative_length_error"]) <= 0.15:
            pairs.append((tuple(match["prediction"]), "complete", "actual_yolo_matched_complete"))
    if ordinal in CONTINUOUS:
        pairs.extend((tuple(pair), NECK_TASK, "actual_yolo_on_confirmed_continuous_liquid") for pair in guesses)
    # Keep actual source pixels and shift the view boundary through the object.
    # These are measurement-view augmentations and carry their source's fold.
    yield gray, list(dict.fromkeys(pairs))
    reference_case = dict(row, view=gray)
    for view, case in truncated_review_examples(reference_case):
        yield view, [(tuple(case["interval"]), BODY_TASK, "cropped_view_augmentation")]


def feature_bank(model, rows, semantic):
    body_bank, neck_bank, items = [], [], []
    for n, row in enumerate(rows, 1):
        gray = archive_frame(row)
        for image, pairs in labeled_batches(model, row, gray, semantic.get(row["source_sha256"], {})):
            if not pairs:
                continue
            intervals = [pair for pair, _, _ in pairs]
            body, neck = encode_route1_views(
                model.classifier.encoder, image, intervals, flow_direction=row["flow_direction"]
            )
            body_bank.append(truncation_features(body, image.shape, intervals))
            neck_bank.append(neck)
            items.extend(dict(source_sha256=row["source_sha256"], day=row["day"], chip=row["chip_group"],
                              id=row["id"], interval=pair, target=label, source_type=kind)
                         for pair, label, kind in pairs)
        if n % 10 == 0 or n == len(rows):
            print(f"encoded {n}/{len(rows)} source strips", flush=True)
    return dict(body=np.vstack(body_bank), neck=np.vstack(neck_bank), items=items)


def add_reviewed_hard_cases(audit, known, semantic):
    """Use only explicitly visible connectivity or view clipping as hard labels."""
    labels = {"visibly_connected_upstream_filament": NECK_TASK, "body_reaches_image_edge": BODY_TASK}
    by_source = {r["source_sha256"]: r for r in known}
    kept = []
    for item in audit["items"]:
        label = labels.get(item["visual_review"])
        if label is None:
            continue
        source = item["source_sha256"]
        row = by_source[source]
        left, right = map(float, item["interval"])
        if (row["day"] not in FIT_DAYS or row["source"] != item["source"] or not 0 <= left < right <= archive_frame(row).shape[1]
                or any(min(right, b) > max(left, a) for a, b in row["references"])):
            raise ValueError("Hard DINO examples require fitting-day originals and disjoint reviewed intervals")
        semantic.setdefault(source, {}).setdefault("reviewed_hard_cases", []).append(
            ((left, right), label, "visually_verified_actual_hard_candidate"),
        )
        kept.append(dict(source_sha256=source, interval=[left, right], day=row["day"], target=label))
    return kept


def fit_one(train, select, *, task, view, allowed):
    def subset(bank):
        rows = bank["items"]
        where = [i for i, r in enumerate(rows) if r["target"] in allowed]
        rows = [rows[i] for i in where]
        y = np.array([r["target"] == task for r in rows])
        return bank[view][where], y, rows

    x, y, records = subset(train)
    xv, yv, _ = subset(select)
    if len(set(y)) != 2 or len(set(yv)) != 2:
        raise ValueError(f"{task} requires positives and negatives in both splits")
    counts = Counter((r["day"], r["source_sha256"], r["target"]) for r in records)
    day_sources = Counter((day, target) for day, _, target in counts)
    w = np.array([
        1.0 / counts[r["day"], r["source_sha256"], r["target"]] / day_sources[r["day"], r["target"]]
        for r in records
    ])
    w *= len(w) / w.sum()
    scaler = StandardScaler().fit(x, sample_weight=w)
    trials = []
    with threadpool_limits(limits=2):
        for c in (0.01, 0.1, 1.0):
            head = LogisticRegression(C=c, class_weight="balanced", max_iter=1500, random_state=20261202)
            head.fit(scaler.transform(x), y, sample_weight=w)
            p = head.predict_proba(scaler.transform(xv))[:, 1]
            for threshold in (0.25, 0.35, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
                false_hold = int(np.count_nonzero((p >= threshold) & ~yv))
                caught = int(np.count_nonzero((p >= threshold) & yv))
                trials.append(dict(c=c, threshold=threshold, caught=caught, false_hold=false_hold,
                                   validation_auc=float(roc_auc_score(yv, p)), head=head))
    safe = [t for t in trials if t["false_hold"] <= 0.03 * np.count_nonzero(~yv)]
    if not safe:
        raise ValueError(f"No conservative threshold found for {task}")
    chosen = max(safe, key=lambda t: (t["caught"], -t["false_hold"], t["validation_auc"], t["threshold"]))
    head = chosen["head"]
    coef = head.coef_[0] / scaler.scale_
    bias = float(head.intercept_[0] - coef @ scaler.mean_)
    audit = dict(
        fit_positive=int(y.sum()), fit_negative=int((~y).sum()),
        selection_positive=int(yv.sum()), selection_negative=int((~yv).sum()),
        chosen={k: v for k, v in chosen.items() if k != "head"},
        trials=[{k: v for k, v in trial.items() if k != "head"} for trial in trials],
    )
    return coef, bias, chosen["threshold"], audit


def crop_challenge(model, bank, reviewer, rows, candidates):
    out = []
    for row in rows:
        clips = [c for c in candidates if c["source_sha256"] == row["source_sha256"]]
        if not clips:
            continue
        gray = archive_frame(row)
        pairs = [c["pair"] for c in clips]
        body, neck = encode_route1_views(model.classifier.encoder, gray, pairs,
                                         flow_direction=bank.flow_direction)
        score = reviewer.predict(body, neck, gray.shape, pairs)
        local = bank.score_encoded(pairs, body, neck)
        for c, s, ref in zip(clips, score, local, strict=True):
            out.append(dict(id=row["id"], source_sha256=row["source_sha256"], pair=c["pair"],
                            target=c["reference"], learned=s, original_held=ref.is_anomalous,
                            trained_held_reasons=reviewer.decide(ref, s)))
    y = [r["target"] == "connected_reference_crop" for r in out]
    return dict(records=out, learned_neck_auc=float(roc_auc_score(y, [r["learned"][NECK_TASK] for r in out])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "semantic", "bundle", "pilot", "bootstrap", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--held-filament-review", type=Path)
    parser.add_argument("--reviewed-hard-cases", type=Path)
    parser.add_argument("--corroborated-review", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    known = read(args.archive / "known.json")
    semantic = {r["source_sha256"]: r for r in read(args.semantic)["records"]}
    write(args.output / "classification_interval_audit.json", audit_classification_intervals(known, semantic))
    hard_cases = add_reviewed_hard_cases(read(args.reviewed_hard_cases), known, semantic) if args.reviewed_hard_cases else []
    train_rows, select_rows = [choose_rows(known, days, semantic) for days in (FIT_DAYS, SELECT_DAYS)]
    cohorts = {
        chip: coh for chip, coh in create_cohorts(args.archive, args.pilot, args.bootstrap).items()
        if not chip.endswith("20261105")
    }
    test_days = {row["day"] for _, boot, test in cohorts.values() for row in [*boot, *test]}
    if test_days & (set(FIT_DAYS) | set(SELECT_DAYS)):
        raise ValueError("An evaluation day appears in training or threshold selection")
    path = args.output / "dino_gray_head.npz"
    inputs = [args.archive / "known.json", args.semantic, args.pilot, args.bootstrap]
    if args.reviewed_hard_cases is not None:
        inputs.append(args.reviewed_hard_cases)
    held_filaments = []
    if args.held_filament_review is not None:
        held_path = args.held_filament_review
        if _sha(held_path) != read(held_path.with_name("reference_freeze.json"))["frozen_labels_sha256"]:
            raise ValueError("Extra real-filament labels changed")
        held_filaments = read(held_path)
        if any(r["day"] not in test_days or not r["known_connected_ranges"] for r in held_filaments):
            raise ValueError("Extra real-filament samples must come from a held day with traced connectivity")
        inputs.append(held_path)
    model, weights = load_yolo_bundle(args.bundle)
    model_metadata = read(args.bundle)
    encoder = model.classifier.encoder
    backbone_sha = model_metadata["components"]["dino_backbone"]["sha256"]
    frozen = dict(
        schema=SCHEMA, backbone_sha256=backbone_sha, encoder_image_size=encoder.image_size,
        training_days=list(FIT_DAYS), threshold_selection_days=list(SELECT_DAYS),
        held_days=sorted(test_days), production_authorized=False,
        source_hashes={str(p): _sha(p) for p in inputs}, base_model_hashes=weights,
        fit_source_sha256=[r["source_sha256"] for r in train_rows],
        select_source_sha256=[r["source_sha256"] for r in select_rows],
        task_labels=[NECK_TASK, BODY_TASK], script_sha256=_sha(Path(__file__)),
        corroborated_review=args.corroborated_review,
        reviewed_actual_hard_cases=hard_cases,
    )
    source_files = [
        "backend/vision/dino_gray_review.py", "backend/vision/per_chip_anomaly_dino.py",
        "backend/vision/route1_recognition.py", "backend/vision/yolo_recognition.py",
        "backend/vision/online_observer.py",
        "tools/benchmark_chapter2_route1_dino.py",
    ]
    root = Path(__file__).resolve().parents[1]
    frozen["runtime_source_hashes"] = {name: _sha(root / name) for name in source_files}
    write(args.output / "plan.json", frozen)
    print("training split", len(train_rows), "threshold split", len(select_rows), flush=True)
    train, select = [feature_bank(model, rows, semantic) for rows in (train_rows, select_rows)]
    write(args.output / "reference_manifest.json", dict(train=train["items"], selection=select["items"]))
    nc, ni, nt, na = fit_one(train, select, task=NECK_TASK, view="neck", allowed={"complete", NECK_TASK})
    bc, bi, bt, ba = fit_one(train, select, task=BODY_TASK, view="body", allowed={"complete", BODY_TASK})
    frozen["thresholds"] = {NECK_TASK: nt, BODY_TASK: bt}
    np.savez_compressed(path, neck_coef=nc, body_coef=bc, intercepts=[ni, bi], metadata=json.dumps(frozen))
    write(args.output / "training.json", dict(weight_sha256=_sha(path), neck=na, body=ba,
                                               deployment_approved=False))
    reviewer = DinoGrayReviewer(path, backbone_sha256=backbone_sha, image_size=encoder.image_size,
                                corroborate=args.corroborated_review)
    crop_path = args.archive / "disputed_dino_actual_candidates_20261127/connected_challenge.json"
    summary = {}
    for chip, (flow, startup, test) in cohorts.items():
        assert {r["source_sha256"] for r in startup}.isdisjoint(r["source_sha256"] for r in test)
        bank, boot = fit_bank(model, chip, flow, startup)
        detector = model.new_session()
        detector.metadata["flow_direction"] = flow
        route1 = Route1RecognitionSession(detector, bank, reviewer, optics=None)
        replay = [frame_replay(model, row, bank, flow, route1) for row in test]
        info = dict(bootstrap=boot, summary=summarize(replay))
        if chip == "private_chip_20261119_01":
            info["crop_challenge"] = crop_challenge(model, bank, reviewer, test, read(crop_path)["records"])
        additional = [r for r in held_filaments if r["chip_group"] == chip]
        if additional:
            used = {r["source_sha256"] for r in [*startup, *test, *train_rows, *select_rows]}
            if used & {r["source_sha256"] for r in additional}:
                raise ValueError("Extra filament replay requires source-disjoint originals")
            extra = [frame_replay(model, row, bank, flow, route1) for row in additional]
            info["actual_filament_challenge"] = {
                "summary": summarize(extra), "frames": extra,
            }
        write(args.output / f"{chip}.json", dict(info, frames=replay))
        summary[chip] = info
        print(chip, info["summary"]["arms"]["physics_chip_dino_and_trained_head"]["matched"], flush=True)
    write(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
