"""Offline vision mechanism diagnostics for sjr1 (Paper 1 / Fig. 2).

Runs three concrete, zero-hardware diagnostics on archived source views and
verified model weights:
  1. Signed left/right/length endpoint bias decomposition per chip (late fold).
  2. Real YOLO inference audit on historical 20261026/20261105 zero-detection
     failure & preprocessing comparison (percentile_1_99 vs robust_interior_iqr
     vs channel_model_view) on both historical and chip-03 Q30/Q40/Q50 views.
  3. Real DINO inference ROC-AUC & score distribution on the 20261105 recovery
     TP vs FP candidates rejected/kept by DINO.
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
from backend.vision.yolo_recognition import (
    YOLO_PREPROCESS_MODES,
    axial_yolo_image,
)

DEFAULT_JOINT_DIR = Path(r"E:\MCS_QT_Data\analysis\droplet_all_history_joint_20261127")
DEFAULT_CHIP03_DIR = Path(r"E:\MCS_QT_Data\analysis\chip03_q30_q40_coverage_review_20261201")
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
    """Decompose signed left/right/length errors per chip on the late 5-chip holdout."""
    records = _load_json(joint_dir / "late" / "paired_ablation.json")
    arms = ("default", "full", "only_yolo")
    output: dict[str, Any] = {}
    for arm in arms:
        per_group: dict[str, list[MatchedDropletPair]] = defaultdict(list)
        all_pairs: list[MatchedDropletPair] = []
        for row in records:
            if row.get("partial"):
                continue
            arm_data = row["data"].get(arm)
            if not arm_data:
                continue
            for m in arm_data["detection"]["matches"]:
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

        overall = signed_endpoint_error_summary(all_pairs)
        # Check counterfactual constant length-bias subtraction (diagnostic only).
        bias_removed_rel_p95: float | None = None
        bias_removed_rel_median: float | None = None
        if all_pairs and overall["length_bias_px"] is not None:
            shift = float(overall["length_bias_px"])
            rel_after = [
                abs(((p.pred_right_px - p.pred_left_px) - shift) - (p.gt_right_px - p.gt_left_px))
                / (p.gt_right_px - p.gt_left_px)
                for p in all_pairs
            ]
            bias_removed_rel_median = float(np.median(rel_after))
            bias_removed_rel_p95 = float(np.percentile(rel_after, 95))

        output[arm] = {
            "overall": overall,
            "counterfactual_constant_bias_removed": {
                "length_rel_median": bias_removed_rel_median,
                "length_rel_p95": bias_removed_rel_p95,
            },
            "by_chip": {g: signed_endpoint_error_summary(ps) for g, ps in sorted(per_group.items())},
        }
    return output


def diagnose_yolo_history_and_preprocessing(
    joint_dir: Path,
    *,
    max_frames_per_day: int = 60,
) -> dict[str, Any]:
    """Run real YOLO inference at conf=0.001 across preprocessing modes on historical & late worst chips."""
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
        result: dict[str, Any] = {}
        for mode in modes:
            max_scores: list[float] = []
            gt_total = 0
            tp_at = {t: 0 for t in thresholds}
            fp_at = {t: 0 for t in thresholds}
            raw_box_counts: list[int] = []
            for row in rows:
                gray = np.load(row["view_path"])
                img = axial_yolo_image(gray, preprocess_mode=mode)
                pred = yolo_model.predict(img, imgsz=640, conf=0.001, iou=0.5, max_det=64, verbose=False)[0]
                boxes = pred.boxes.xyxy.detach().cpu().numpy()
                confs = pred.boxes.conf.detach().cpu().numpy()
                raw_box_counts.append(len(confs))
                max_scores.append(float(np.max(confs)) if len(confs) else 0.0)
                refs = [list(map(float, ref)) for ref in row.get("references", [])]
                gt_total += len(refs)
                for thr in thresholds:
                    kept = [[float(b[0]), float(b[2])] for b, c in zip(boxes, confs) if float(c) >= thr]
                    matched_refs: set[int] = set()
                    tp = 0
                    for p_box in kept:
                        best_i, best_iou = -1, 0.0
                        for ri, r_box in enumerate(refs):
                            if ri in matched_refs:
                                continue
                            iou = _iou_1d(p_box, r_box)
                            if iou > best_iou:
                                best_iou, best_i = iou, ri
                        if best_iou >= 0.5 and best_i >= 0:
                            matched_refs.add(best_i)
                            tp += 1
                    tp_at[thr] += tp
                    fp_at[thr] += len(kept) - tp
            result[mode] = {
                "frames": len(rows),
                "gt_droplets": gt_total,
                "mean_raw_boxes_at_0p001": float(np.mean(raw_box_counts)) if raw_box_counts else 0.0,
                "max_conf_median": float(np.median(max_scores)) if max_scores else 0.0,
                "max_conf_p90": float(np.percentile(max_scores, 90)) if max_scores else 0.0,
                "max_conf_max": float(np.max(max_scores)) if max_scores else 0.0,
                "threshold_sweep": {
                    str(thr): {
                        "tp": tp_at[thr],
                        "fp": fp_at[thr],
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
        sample = rows[:max_frames_per_day]
        hist_diag["days"][day] = _eval_yolo_on_rows(hist_yolo, sample, modes)

    online_yolo = YOLO(str(online_yolo_path))
    late_diag = {
        "yolo_path": str(online_yolo_path),
        "yolo_sha256": online_yolo_sha,
        "late_worst_two_chips": _eval_yolo_on_rows(online_yolo, late_worst_rows, modes),
    }

    # Also test chip-03 Q30/Q40/Q50 glare frames if available.
    chip03_diag: dict[str, Any] = {}
    sel_path = DEFAULT_CHIP03_DIR / "selection.json"
    if sel_path.is_file():
        import cv2
        from backend.vision.rectified_roi import rectify_channel_frame

        replay_cfg = _load_json(DEFAULT_CHIP03_DIR / "replay_configuration.json")
        # Read existing strip views directly from capture or compute via geometry if views exist.
        sel_rows = _load_json(sel_path)
        quad = replay_cfg.get("channel_quad") or replay_cfg.get("quad")
        if quad is not None:
            by_flow: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for item in sel_rows:
                by_flow[int(item["flow"])].append(item)
            for flow_val, items in sorted(by_flow.items()):
                flow_res: dict[str, Any] = {}
                for mode in modes:
                    confs_max: list[float] = []
                    ge_025 = 0
                    ge_075 = 0
                    for item in items:
                        raw = cv2.imread(item["image"], cv2.IMREAD_GRAYSCALE)
                        if raw is None:
                            continue
                        strip = rectify_channel_frame(raw, quad)
                        img = axial_yolo_image(strip, preprocess_mode=mode)
                        pred = online_yolo.predict(img, imgsz=640, conf=0.001, iou=0.5, max_det=64, verbose=False)[0]
                        confs = pred.boxes.conf.detach().cpu().numpy()
                        mx = float(np.max(confs)) if len(confs) else 0.0
                        confs_max.append(mx)
                        if mx >= 0.25:
                            ge_025 += 1
                        if mx >= 0.75:
                            ge_075 += 1
                    flow_res[mode] = {
                        "frames": len(confs_max),
                        "max_conf_median": float(np.median(confs_max)) if confs_max else 0.0,
                        "frames_with_cand_ge_0p25": ge_025,
                        "frames_with_cand_ge_0p75": ge_075,
                    }
                chip03_diag[f"q{flow_val}_20"] = flow_res

    return {
        "history_retrained_yolo": hist_diag,
        "online_default_yolo_late_worst": late_diag,
        "online_default_yolo_chip03_glare": chip03_diag,
    }


def diagnose_dino_20261105_separability(joint_dir: Path) -> dict[str, Any]:
    """Run real DINO reviewer on 20261105 no_dino TP vs FP candidates to measure separability (AUC)."""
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
        tp_boxes = [list(map(float, m["prediction"])) for m in no_dino["matches"]]
        fp_boxes = [list(map(float, e)) for e in no_dino["extra_predictions"]]
        full_tp_boxes = [list(map(float, m["prediction"])) for m in full["matches"]]
        all_boxes = tp_boxes + fp_boxes
        if not all_boxes:
            continue
        krow = known_map[row["id"]]
        gray = np.load(krow["view_path"])
        from backend.vision.recognition_preprocess import model_view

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
                box = tp_boxes[idx]
                kept = any(_iou_1d(box, fb) >= 0.5 for fb in full_tp_boxes)
                if kept:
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
        "tp_scores": {
            "phase": _stats(tp_phase),
            "extent": _stats(tp_extent),
            "object": _stats(tp_object),
        },
        "fp_scores": {
            "phase": _stats(fp_phase),
            "extent": _stats(fp_extent),
            "object": _stats(fp_object),
        },
        "vetoed_tp_scores": {
            "phase": _stats(vetoed_tp_phase),
            "extent": _stats(vetoed_tp_extent),
            "object": _stats(vetoed_tp_object),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run sjr1 offline vision mechanism diagnostics.")
    parser.add_argument("--joint-dir", type=Path, default=DEFAULT_JOINT_DIR)
    parser.add_argument("--max-frames-per-day", type=int, default=60)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    result = {
        "schema": "sjr1-vision-mechanism-diagnostics-v1",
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
