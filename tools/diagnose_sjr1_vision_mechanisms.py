"""Offline vision mechanism diagnostics for sjr1 (Paper 1 / Fig. 2, v2 unified scoring).

Uses the repository's canonical 1:1 Hungarian matcher and excluded-region scope
(backend.vision.recognition_scoring.compare), production ``rect=True`` YOLO
inference, and exact inverse horizontal coordinate mapping via ``axial_yolo_input``
for all three preprocessing modes. Zero hardware operations.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from backend.vision.ablation_diagnostics import (
    MatchedDropletPair,
    signed_endpoint_error_summary,
)
from backend.vision.default_recognition import load_yolo_bundle
from backend.vision.recognition_preprocess import model_view
from backend.vision.recognition_scoring import compare as official_compare
from backend.vision.yolo_recognition import axial_yolo_input

DEFAULT_JOINT_DIR = Path(r"E:\MCS_QT_Data\analysis\droplet_all_history_joint_20261127")
DEFAULT_ONLINE_BUNDLE = Path(
    r"E:\MCS_QT_Data\analysis\online_default_mpc_20261115_v15\deployment\bundle.json"
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _iou_1d(a: Sequence[float], b: Sequence[float]) -> float:
    inter = max(0.0, min(float(a[1]), float(b[1])) - max(float(a[0]), float(b[0])))
    union = max(float(a[1]), float(b[1])) - min(float(a[0]), float(b[0]))
    return inter / union if union > 0.0 else 0.0


def _roc_auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float | None:
    if not pos_scores or not neg_scores:
        return None
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif math.isclose(p, n, abs_tol=1e-12):
                wins += 0.5
    return wins / total


def diagnose_endpoint_signed_bias(joint_dir: Path) -> dict[str, Any]:
    """Decompose signed left/right/length errors per chip on the late 5-chip holdout.

    Also reports per-chip detection coverage (reference_count, matched, missed, extra),
    exact same-droplet paired comparisons across arms locked by (frame_id, reference),
    and strict leave-one-chip-out (LOCO) global constant bias correction checks.
    """
    records = _load_json(joint_dir / "late" / "paired_ablation.json")
    arms = ("default", "full", "only_yolo")
    output: dict[str, Any] = {}
    arm_droplet_map: dict[str, dict[tuple[str, float, float], tuple[str, MatchedDropletPair]]] = {
        a: {} for a in arms
    }
    for arm in arms:
        per_group: dict[str, list[MatchedDropletPair]] = defaultdict(list)
        cov_group: dict[str, dict[str, int]] = defaultdict(
            lambda: {"frames": 0, "reference_count": 0, "matched": 0, "missed": 0, "extra": 0}
        )
        all_pairs: list[MatchedDropletPair] = []
        for row in records:
            if row.get("partial"):
                continue
            arm_data = row["data"].get(arm)
            if not arm_data:
                continue
            det = arm_data["detection"]
            cg = cov_group[row["group"]]
            cg["frames"] += 1
            cg["reference_count"] += int(det["reference_count"])
            cg["matched"] += int(det["matched"])
            cg["missed"] += int(det["missed"])
            cg["extra"] += int(det["extra"])
            for m in det["matches"]:
                ref = m["reference"]
                pred = m["prediction"]
                pair = MatchedDropletPair(
                    gt_left_px=float(ref[0]),
                    gt_right_px=float(ref[1]),
                    pred_left_px=float(pred[0]),
                    pred_right_px=float(pred[1]),
                )
                per_group[row["group"]].append(pair)
                all_pairs.append(pair)
                key = (str(row["id"]), round(float(ref[0]), 3), round(float(ref[1]), 3))
                arm_droplet_map[arm][key] = (str(row["group"]), pair)

        overall = signed_endpoint_error_summary(all_pairs)
        overall_cov = {
            k: sum(cg[k] for cg in cov_group.values())
            for k in ("frames", "reference_count", "matched", "missed", "extra")
        }
        # Strict leave-one-chip-out global constant length-bias correction evaluation.
        loco_by_chip: dict[str, Any] = {}
        loco_all_raw_rel: list[float] = []
        loco_all_adj_rel: list[float] = []
        for hold_chip, hold_pairs in sorted(per_group.items()):
            dev_pairs = [p for g, ps in per_group.items() if g != hold_chip for p in ps]
            dev_len_bias = (
                float(np.mean([(p.pred_right_px - p.pred_left_px) - (p.gt_right_px - p.gt_left_px) for p in dev_pairs]))
                if dev_pairs
                else 0.0
            )
            raw_rel = [
                abs((p.pred_right_px - p.pred_left_px) - (p.gt_right_px - p.gt_left_px)) / max(p.gt_right_px - p.gt_left_px, 1e-6)
                for p in hold_pairs
            ]
            adj_rel = [
                abs(((p.pred_right_px - p.pred_left_px) - dev_len_bias) - (p.gt_right_px - p.gt_left_px))
                / max(p.gt_right_px - p.gt_left_px, 1e-6)
                for p in hold_pairs
            ]
            loco_all_raw_rel.extend(raw_rel)
            loco_all_adj_rel.extend(adj_rel)
            loco_by_chip[hold_chip] = {
                "count": len(hold_pairs),
                "dev_fitted_length_bias_px": dev_len_bias,
                "raw_length_rel_p95": float(np.percentile(raw_rel, 95)) if raw_rel else None,
                "loco_adjusted_length_rel_p95": float(np.percentile(adj_rel, 95)) if adj_rel else None,
                "raw_length_mae_px": float(np.mean([abs((p.pred_right_px - p.pred_left_px) - (p.gt_right_px - p.gt_left_px)) for p in hold_pairs])) if hold_pairs else None,
                "loco_adjusted_length_mae_px": float(np.mean([abs(((p.pred_right_px - p.pred_left_px) - dev_len_bias) - (p.gt_right_px - p.gt_left_px)) for p in hold_pairs])) if hold_pairs else None,
            }

        output[arm] = {
            "conditional_note": "Endpoint bias is conditional on matched droplets; inspect detection_coverage alongside.",
            "detection_coverage_overall": overall_cov,
            "overall": overall,
            "by_chip": {
                g: {
                    **signed_endpoint_error_summary(per_group[g]),
                    "detection_coverage": cov_group[g],
                }
                for g in sorted(cov_group.keys())
            },
            "leave_one_chip_out_global_bias_check": {
                "overall_raw_length_rel_p95": float(np.percentile(loco_all_raw_rel, 95)) if loco_all_raw_rel else None,
                "overall_loco_adjusted_length_rel_p95": float(np.percentile(loco_all_adj_rel, 95)) if loco_all_adj_rel else None,
                "by_chip": loco_by_chip,
            },
        }

    # Same-frame, same-reference-droplet paired arm comparison.
    paired_comparisons: dict[str, Any] = {}
    for arm_a, arm_b in (("default", "full"), ("only_yolo", "full")):
        shared_keys = sorted(set(arm_droplet_map[arm_a].keys()) & set(arm_droplet_map[arm_b].keys()))
        abs_len_a: list[float] = []
        abs_len_b: list[float] = []
        ep_mae_a: list[float] = []
        ep_mae_b: list[float] = []
        improved = 0
        worsened = 0
        tied = 0
        for k in shared_keys:
            _, pa = arm_droplet_map[arm_a][k]
            _, pb = arm_droplet_map[arm_b][k]
            gt_len = pa.gt_right_px - pa.gt_left_px
            la = abs((pa.pred_right_px - pa.pred_left_px) - gt_len)
            lb = abs((pb.pred_right_px - pb.pred_left_px) - gt_len)
            abs_len_a.append(la)
            abs_len_b.append(lb)
            ep_mae_a.append(0.5 * (abs(pa.pred_left_px - pa.gt_left_px) + abs(pa.pred_right_px - pa.gt_right_px)))
            ep_mae_b.append(0.5 * (abs(pb.pred_left_px - pb.gt_left_px) + abs(pb.pred_right_px - pb.gt_right_px)))
            if lb < la - 1e-6:
                improved += 1
            elif lb > la + 1e-6:
                worsened += 1
            else:
                tied += 1
        paired_comparisons[f"{arm_a}_vs_{arm_b}"] = {
            "shared_reference_droplets": len(shared_keys),
            f"{arm_a}_length_mae_px": float(np.mean(abs_len_a)) if abs_len_a else None,
            f"{arm_b}_length_mae_px": float(np.mean(abs_len_b)) if abs_len_b else None,
            f"{arm_a}_endpoint_mae_px": float(np.mean(ep_mae_a)) if ep_mae_a else None,
            f"{arm_b}_endpoint_mae_px": float(np.mean(ep_mae_b)) if ep_mae_b else None,
            f"{arm_b}_improved_length_count": improved,
            f"{arm_b}_worsened_length_count": worsened,
            "tied_count": tied,
        }
    output["paired_same_droplet_comparison"] = paired_comparisons
    return output


def diagnose_yolo_history_and_preprocessing(
    joint_dir: Path,
    *,
    max_frames_per_day: int = 60,
) -> dict[str, Any]:
    """Run production-parity rect=True YOLO inference with canonical scoring & inverse mapping."""
    from ultralytics import YOLO

    known = _load_json(joint_dir / "known.json")
    hist_bundle = _load_json(joint_dir / "history" / "bundle_refined_runtime.json")
    hist_yolo_path = Path(hist_bundle["components"]["yolo_model"]["path"])
    hist_yolo_sha = hist_bundle["components"]["yolo_model"]["sha256"]

    online_bundle = _load_json(DEFAULT_ONLINE_BUNDLE)
    online_yolo_path = Path(online_bundle["components"]["yolo_model"]["path"])
    online_yolo_sha = online_bundle["components"]["yolo_model"]["sha256"]

    hist_rows_by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    late_worst_rows: list[dict[str, Any]] = []
    for r in known:
        if r.get("partial_positive"):
            continue
        if r["day"] in ("20261026", "20261105"):
            hist_rows_by_day[r["day"]].append(r)
        elif r["chip_group"] in ("private_chip_20261126_new", "private_chip_20261126_replacement_02"):
            late_worst_rows.append(r)

    def _eval_yolo_on_rows(yolo_model, rows: Sequence[dict[str, Any]], modes: Sequence[str]) -> dict[str, Any]:
        thresholds = (0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75)
        frames_with_exclusions = sum(
            1 for r in rows if (r.get("ignored_ranges") or r.get("scoring_excluded_ranges"))
        )
        result: dict[str, Any] = {
            "scoring_protocol": "official_1to1_hungarian_with_excluded_ranges_and_rect_true",
            "frames": len(rows),
            "frames_with_excluded_ranges": frames_with_exclusions,
            "source_hashes": {r["id"]: {"source_sha256": r["source_sha256"], "view_sha256": r["view_sha256"]} for r in rows},
            "modes": {},
        }
        for mode in modes:
            max_scores: list[float] = []
            gt_total = 0
            tp_at = {t: 0 for t in thresholds}
            fp_at = {t: 0 for t in thresholds}
            excl_at = {t: 0 for t in thresholds}
            raw_box_counts: list[int] = []
            x_scales: list[float] = []
            for row in rows:
                gray = np.load(row["view_path"])
                width = int(gray.shape[1])
                img, x_scale = axial_yolo_input(gray, preprocess_mode=mode)
                x_scales.append(x_scale)
                pred = yolo_model.predict(
                    img, imgsz=640, conf=0.001, iou=0.5, max_det=64, verbose=False, rect=True
                )[0]
                boxes = pred.boxes.xyxy.detach().cpu().numpy()
                confs = pred.boxes.conf.detach().cpu().numpy()
                raw_box_counts.append(len(confs))
                max_scores.append(float(np.max(confs)) if len(confs) else 0.0)
                refs = [list(map(float, ref)) for ref in row.get("references", [])]
                excluded = [
                    list(map(float, rng))
                    for rng in (*(row.get("ignored_ranges") or []), *(row.get("scoring_excluded_ranges") or []))
                ]
                gt_total += len(refs)
                for thr in thresholds:
                    kept: list[list[float]] = []
                    for b, c in sorted(zip(boxes, confs), key=lambda v: -float(v[1])):
                        if float(c) < thr:
                            continue
                        pair = [float(b[0]) / x_scale, float(b[2]) / x_scale]
                        if 0.0 < pair[0] < pair[1] < width - 1.0 and not any(
                            min(pair[1], p[1]) > max(pair[0], p[0]) for p in kept
                        ):
                            kept.append(pair)
                    scored = official_compare(kept, refs, width, excluded=excluded)
                    tp_at[thr] += int(scored["matched"])
                    fp_at[thr] += int(scored["extra"])
                    excl_at[thr] += int(scored["predictions_excluded_from_scoring"])
            result["modes"][mode] = {
                "gt_droplets": gt_total,
                "mean_x_scale_from_native": float(np.mean(x_scales)) if x_scales else 1.0,
                "mean_raw_boxes_at_0p001": float(np.mean(raw_box_counts)) if raw_box_counts else 0.0,
                "max_conf_median": float(np.median(max_scores)) if max_scores else 0.0,
                "max_conf_p90": float(np.percentile(max_scores, 90)) if max_scores else 0.0,
                "max_conf_max": float(np.max(max_scores)) if max_scores else 0.0,
                "threshold_sweep": {
                    str(thr): {
                        "tp": tp_at[thr],
                        "fp": fp_at[thr],
                        "excluded_proposals": excl_at[thr],
                        "recall": (tp_at[thr] / gt_total) if gt_total > 0 else None,
                    }
                    for thr in thresholds
                },
            }
        return result

    modes = ("percentile_1_99", "robust_interior_iqr", "channel_model_view")
    hist_yolo = YOLO(str(hist_yolo_path))
    hist_diag: dict[str, Any] = {
        "yolo_path": str(hist_yolo_path),
        "yolo_sha256": hist_yolo_sha,
        "days": {},
    }
    for day, rows in sorted(hist_rows_by_day.items()):
        hist_diag["days"][day] = _eval_yolo_on_rows(hist_yolo, rows[:max_frames_per_day], modes)

    online_yolo = YOLO(str(online_yolo_path))
    late_diag = {
        "yolo_path": str(online_yolo_path),
        "yolo_sha256": online_yolo_sha,
        "late_worst_two_chips": _eval_yolo_on_rows(online_yolo, late_worst_rows, modes),
    }
    return {
        "history_retrained_yolo": hist_diag,
        "online_default_yolo_late_worst": late_diag,
    }


def diagnose_dino_20261105_separability(joint_dir: Path) -> dict[str, Any]:
    """Run real DINO reviewer on 20261105 no_dino TP vs FP candidates."""
    recheck_dir = joint_dir / "historical_strict_recheck"
    bundle_path = recheck_dir / "bundle_20261105_runtime.json"
    bundle_meta = _load_json(bundle_path)
    frames_1105 = _load_json(recheck_dir / "frames_20261105.json")
    known_map = {r["id"]: r for r in _load_json(joint_dir / "known.json")}

    recognizer, _ = load_yolo_bundle(bundle_path)

    tp_phase: list[float] = []
    tp_extent: list[float] = []
    tp_object: list[float] = []
    fp_phase: list[float] = []
    fp_extent: list[float] = []
    fp_object: list[float] = []
    vetoed_tp_phase: list[float] = []
    vetoed_tp_extent: list[float] = []
    vetoed_tp_object: list[float] = []
    kept_tp_count = 0
    vetoed_tp_count = 0

    for row in frames_1105:
        no_dino = row["data"]["no_dino"]["detection"]
        full = row["data"]["full"]["detection"]
        tp_matches = no_dino["matches"]
        tp_boxes = [list(map(float, m["prediction"])) for m in tp_matches]
        fp_boxes = [list(map(float, e)) for e in no_dino["extra_predictions"]]
        full_ref_keys = {tuple(round(float(x), 3) for x in m["reference"]) for m in full["matches"]}
        all_boxes = tp_boxes + fp_boxes
        if not all_boxes:
            continue
        krow = known_map[row["id"]]
        gray = np.load(krow["view_path"])
        normalized, matrix = model_view(gray, dict(channel_span_px=31, row_center=True))
        scale = float(matrix[0, 0])
        scaled_boxes = [[a * scale, b * scale] for a, b in all_boxes]
        opinion = recognizer.classifier.review_candidates(normalized, scaled_boxes)
        reviews = opinion["reviews"]

        for idx, rev in enumerate(reviews):
            p_s = float(rev["phase_score"])
            e_s = float(rev["extent_score"])
            o_s = float(rev.get("object_score", 1.0))
            if idx < len(tp_boxes):
                tp_phase.append(p_s)
                tp_extent.append(e_s)
                tp_object.append(o_s)
                ref_key = tuple(round(float(x), 3) for x in tp_matches[idx]["reference"])
                if ref_key in full_ref_keys:
                    kept_tp_count += 1
                else:
                    vetoed_tp_count += 1
                    vetoed_tp_phase.append(p_s)
                    vetoed_tp_extent.append(e_s)
                    vetoed_tp_object.append(o_s)
            else:
                fp_phase.append(p_s)
                fp_extent.append(e_s)
                fp_object.append(o_s)

    def _stats(vals: Sequence[float]) -> dict[str, float | int | None]:
        if not vals:
            return {"n": 0, "median": None, "p10": None, "p90": None}
        return {
            "n": len(vals),
            "median": float(np.median(vals)),
            "p10": float(np.percentile(vals, 10)),
            "p90": float(np.percentile(vals, 90)),
        }

    return {
        "bundle_path": str(bundle_path),
        "dino_head_sha256": bundle_meta["components"]["dino_head"]["sha256"],
        "dino_backbone_sha256": bundle_meta["components"]["dino_backbone"]["sha256"],
        "matching_identity_basis": "shared_manual_reference_coordinates",
        "tp_candidates_evaluated": len(tp_phase),
        "fp_candidates_evaluated": len(fp_phase),
        "tp_kept_in_full": kept_tp_count,
        "tp_vetoed_in_full": vetoed_tp_count,
        "roc_auc": {
            "phase_score": _roc_auc(tp_phase, fp_phase),
            "extent_score": _roc_auc(tp_extent, fp_extent),
            "object_score": _roc_auc(tp_object, fp_object),
            "min_phase_extent": _roc_auc(
                [min(a, b) for a, b in zip(tp_phase, tp_extent)],
                [min(a, b) for a, b in zip(fp_phase, fp_extent)],
            ),
        },
        "tp_scores": {"phase": _stats(tp_phase), "extent": _stats(tp_extent), "object": _stats(tp_object)},
        "fp_scores": {"phase": _stats(fp_phase), "extent": _stats(fp_extent), "object": _stats(fp_object)},
        "vetoed_tp_scores": {
            "phase": _stats(vetoed_tp_phase),
            "extent": _stats(vetoed_tp_extent),
            "object": _stats(vetoed_tp_object),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run sjr1 v2 offline vision mechanism diagnostics.")
    parser.add_argument("--joint-dir", type=Path, default=DEFAULT_JOINT_DIR)
    parser.add_argument("--max-frames-per-day", type=int, default=60)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    result = {
        "schema": "sjr1-vision-mechanism-diagnostics-v2",
        "hardware_operations": 0,
        "endpoint_signed_bias": diagnose_endpoint_signed_bias(args.joint_dir),
        "yolo_history_and_preprocessing": diagnose_yolo_history_and_preprocessing(
            args.joint_dir, max_frames_per_day=args.max_frames_per_day
        ),
        "dino_20261105_separability": diagnose_dino_20261105_separability(args.joint_dir),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
