"""Comprehensive offline evaluation of sjr1 vision upgrades (Fig. 2).

Evaluates:
  2A. SpecialCaseGate vs frozen DINO head on the direct connected-filament
      challenge (N01, N02, J01, J02: 11 complete droplets vs 8 connected crops);
  2B. Dormant-by-default SpecialCaseGate on 2026-11-05 historical shift
      (294 TP + 34 FP) and Late 5 chips (43 frames, 132 refs), measuring clean
      TP bypass rate, deep-review wake-up rate, and FP/anomaly hold rate;
  2C. Whole-corpus canonical evaluation of robust_interior_iqr vs
      percentile_1_99 across ALL non-partial frames (all days / chip groups)
      in known.json using online default YOLO (11296aef...) + rect=True +
      official 1:1 Hungarian matching + excluded ranges;
  2D. Left-vs-right endpoint flank intensity gradient diagnostic on the two
      opposite-bias late chips (20261126_new vs 20261126_replacement_02).

Zero hardware operations.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.default_recognition import load_yolo_bundle
from backend.vision.recognition_preprocess import model_view
from backend.vision.recognition_scoring import compare as official_compare
from backend.vision.special_case_gate import SpecialCaseGateConfig, evaluate_special_case_gate
from backend.vision.yolo_recognition import axial_yolo_input

DEFAULT_JOINT_DIR = Path(r"E:\MCS_QT_Data\analysis\droplet_all_history_joint_20261127")
DEFAULT_ONLINE_BUNDLE = Path(
    r"E:\MCS_QT_Data\analysis\online_default_mpc_20261115_v15\deployment\bundle.json"
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _roc_auc(pos: Sequence[float], neg: Sequence[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif math.isclose(p, n, abs_tol=1e-12):
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _cnn_prob_native(recognizer, gray: np.ndarray) -> tuple[np.ndarray, float]:
    normalized, matrix = model_view(gray, dict(channel_span_px=31, row_center=True))
    prob_norm = recognizer.cnn.probability(normalized)
    scale = float(matrix[0, 0])
    xs = np.arange(gray.shape[1], dtype=np.float64) * scale
    prob_native = np.interp(xs, np.arange(len(prob_norm), dtype=np.float64), prob_norm)
    return prob_native, scale


def eval_2a_connected_filament_challenge(joint_dir: Path, recognizer) -> dict[str, Any]:
    """Compare frozen DINO vs SpecialCaseGate physical/CNN upstream-neck cues on 11 intact vs 8 connected."""
    ch_path = joint_dir / "disputed_dino_actual_candidates_20261127" / "connected_challenge.json"
    ch = _load_json(ch_path)
    known = _load_json(joint_dir / "known.json")
    fresh = _load_json(joint_dir / "genuine_new_source" / "frozen_labels.json")
    frame_lookup: dict[str, dict[str, Any]] = {}
    for row in known:
        if row.get("role") == "new_original" and row.get("previous_id") in ("N01", "N02"):
            frame_lookup[str(row["previous_id"])] = row
    for row in fresh:
        if row.get("id") in ("J01", "J02"):
            frame_lookup[str(row["id"])] = row

    by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in ch["records"]:
        by_frame[str(rec["id"])].append(rec)

    intact_min_cnn: list[float] = []
    conn_min_cnn: list[float] = []
    intact_dark: list[float] = []
    conn_dark: list[float] = []
    intact_flagged = 0
    conn_flagged = 0
    intact_total = 0
    conn_total = 0
    details: list[dict[str, Any]] = []

    cfg = SpecialCaseGateConfig(flow_direction="right_to_left")
    for fid, recs in sorted(by_frame.items()):
        frow = frame_lookup.get(fid)
        if frow is None:
            continue
        view_path = frow.get("view_path")
        if view_path and Path(view_path).exists():
            gray = np.load(view_path)
        else:
            # Load via genuine_new_source rectified view or raw path
            alt = joint_dir / "views" / f"{frow['id']}.npy"
            if alt.exists():
                gray = np.load(alt)
            else:
                import cv2
                from backend.vision.rectified_roi import extract_rectified_strip
                raw = cv2.imread(str(frow["source"]), cv2.IMREAD_GRAYSCALE)
                if raw is None:
                    continue
                rect = frow.get("field_rectification") or {}
                gray = extract_rectified_strip(raw, rect["walls"]) if "walls" in rect else raw

        prob_native, _ = _cnn_prob_native(recognizer, gray)
        cands = [{"interval": r["pair"], "yolo_confidence": 0.95} for r in recs]
        gate = evaluate_special_case_gate(gray, cands, cnn_prob_native=prob_native, config=cfg)

        for r, dec in zip(recs, gate["decisions"]):
            is_conn = r["reference"] == "connected_reference_crop"
            flagged = dec["category"] in ("unbroken_filament", "half_droplet", "occlusion_or_low_snr") or (
                not dec["size_feedback_eligible"]
            )
            min_c = dec["upstream_neck_min_cnn_prob"]
            bright_s = dec["upstream_bright_core_snr"]
            if is_conn:
                conn_total += 1
                conn_flagged += int(flagged)
                if min_c is not None:
                    conn_min_cnn.append(min_c)
                if bright_s is not None:
                    conn_dark.append(bright_s)
            else:
                intact_total += 1
                intact_flagged += int(flagged)
                if min_c is not None:
                    intact_min_cnn.append(min_c)
                if bright_s is not None:
                    intact_dark.append(bright_s)
            details.append(
                {
                    "frame_id": fid,
                    "reference": r["reference"],
                    "pair": r["pair"],
                    "dino": r["dino"],
                    "gate_category": dec["category"],
                    "gate_triggers": dec["triggers"],
                    "size_feedback_eligible": dec["size_feedback_eligible"],
                    "upstream_neck_min_cnn_prob": min_c,
                    "upstream_bright_core_snr": bright_s,
                    "overlaps_unclosed_ribbon": dec["overlaps_unclosed_ribbon"],
                }
            )

    return {
        "challenge_path": str(ch_path),
        "baseline_frozen_dino_summary": ch["summary"],
        "intact_total": intact_total,
        "intact_flagged_or_held": intact_flagged,
        "connected_total": conn_total,
        "connected_flagged_or_held": conn_flagged,
        "upstream_min_cnn_auc_connected_higher": _roc_auc(conn_min_cnn, intact_min_cnn),
        "upstream_bright_core_snr_auc_connected_higher": _roc_auc(conn_dark, intact_dark),
        "intact_min_cnn_median": float(np.median(intact_min_cnn)) if intact_min_cnn else None,
        "connected_min_cnn_median": float(np.median(conn_min_cnn)) if conn_min_cnn else None,
        "intact_bright_core_snr_median": float(np.median(intact_dark)) if intact_dark else None,
        "connected_bright_core_snr_median": float(np.median(conn_dark)) if conn_dark else None,
        "records": details,
    }


def eval_2b_historical_and_late_gate(joint_dir: Path, online_recognizer) -> dict[str, Any]:
    """Evaluate dormant-by-default SpecialCaseGate on 2026-11-05 and Late 5 chips."""
    known_map = {r["id"]: r for r in _load_json(joint_dir / "known.json")}
    recheck_dir = joint_dir / "historical_strict_recheck"
    frames_1105 = _load_json(recheck_dir / "frames_20261105.json")
    late_records = _load_json(joint_dir / "late" / "paired_ablation.json")

    cfg = SpecialCaseGateConfig(flow_direction="right_to_left")

    def _run_on_dataset(rows: Sequence[dict[str, Any]], arm_key: str) -> dict[str, Any]:
        tp_cats = Counter()
        fp_cats = Counter()
        tp_clean_bypass = 0
        tp_deep_wake = 0
        tp_size_ok = 0
        tp_total = 0
        fp_clean_bypass = 0
        fp_deep_wake = 0
        fp_size_ok = 0
        fp_total = 0
        false_feedback_frames = 0
        frames_evaluated = 0
        for row in rows:
            if row.get("partial"):
                continue
            krow = known_map.get(row["id"])
            if krow is None or not Path(krow["view_path"]).exists():
                continue
            det = row["data"][arm_key]["detection"]
            tp_boxes = [list(map(float, m["prediction"])) for m in det["matches"]]
            fp_boxes = [list(map(float, e)) for e in det["extra_predictions"]]
            all_boxes = tp_boxes + fp_boxes
            if not all_boxes:
                continue
            frames_evaluated += 1
            gray = np.load(krow["view_path"])
            prob_native, _ = _cnn_prob_native(online_recognizer, gray)
            ignored = [list(map(float, r)) for r in (krow.get("ignored_ranges") or [])]

            cands = []
            for box in all_boxes:
                a, b = box
                x0 = max(0, int(math.floor(a)))
                x1 = min(len(prob_native), int(math.ceil(b)) + 1)
                body_p = float(np.mean(prob_native[x0:x1])) if x1 > x0 else 0.0
                cands.append(
                    {
                        "interval": box,
                        "yolo_confidence": 0.85,  # primary candidates already passed primary conf
                        "cnn_body_probability": body_p,
                        "cnn_agreement": 0.8 if body_p >= 0.35 else 0.1,
                    }
                )
            gate = evaluate_special_case_gate(
                gray, cands, cnn_prob_native=prob_native, ignored_ranges=ignored, config=cfg
            )
            frame_has_fp_feedback = False
            for idx, dec in enumerate(gate["decisions"]):
                if idx < len(tp_boxes):
                    tp_total += 1
                    tp_cats[dec["category"]] += 1
                    tp_clean_bypass += int(dec["category"] == "clean_intact_droplet")
                    tp_deep_wake += int(dec["invoke_deep_reviewer"])
                    tp_size_ok += int(dec["size_feedback_eligible"])
                else:
                    fp_total += 1
                    fp_cats[dec["category"]] += 1
                    fp_clean_bypass += int(dec["category"] == "clean_intact_droplet")
                    fp_deep_wake += int(dec["invoke_deep_reviewer"])
                    fp_size_ok += int(dec["size_feedback_eligible"])
                    if dec["size_feedback_eligible"]:
                        frame_has_fp_feedback = True
            if frame_has_fp_feedback:
                false_feedback_frames += 1

        total_cands = tp_total + fp_total
        total_wake = tp_deep_wake + fp_deep_wake
        return {
            "frames_evaluated": frames_evaluated,
            "tp_total": tp_total,
            "tp_clean_bypass": tp_clean_bypass,
            "tp_size_feedback_eligible": tp_size_ok,
            "tp_deep_review_triggered": tp_deep_wake,
            "tp_categories": dict(tp_cats),
            "fp_total": fp_total,
            "fp_blocked_from_size_feedback": fp_total - fp_size_ok,
            "fp_clean_bypass_leakage": fp_clean_bypass,
            "fp_deep_review_triggered": fp_deep_wake,
            "fp_categories": dict(fp_cats),
            "false_candidate_feedback_frames": false_feedback_frames,
            "overall_deep_review_wakeup_rate": (total_wake / total_cands) if total_cands else 0.0,
        }

    return {
        "historical_20261105_no_dino_candidates": _run_on_dataset(frames_1105, "no_dino"),
        "late_5chips_only_yolo_candidates": _run_on_dataset(late_records, "only_yolo"),
    }


def eval_2c_whole_corpus_iqr_vs_percentile(joint_dir: Path) -> dict[str, Any]:
    """Compare percentile_1_99 vs robust_interior_iqr across ALL non-partial frames in known.json."""
    from ultralytics import YOLO

    known = _load_json(joint_dir / "known.json")
    online_bundle = _load_json(DEFAULT_ONLINE_BUNDLE)
    yolo_path = Path(online_bundle["components"]["yolo_model"]["path"])
    yolo_sha = online_bundle["components"]["yolo_model"]["sha256"]
    yolo_model = YOLO(str(yolo_path))

    rows = [r for r in known if not r.get("partial_positive") and Path(r["view_path"]).exists()]
    thresholds = (0.25, 0.50, 0.75)
    modes = ("percentile_1_99", "robust_interior_iqr")

    by_chip: dict[str, dict[str, Any]] = {}
    overall: dict[str, Any] = {}
    for mode in modes:
        overall[mode] = {
            "frames": 0,
            "gt": 0,
            "thresholds": {str(t): {"tp": 0, "fp": 0, "excl": 0} for t in thresholds},
        }

    for row in rows:
        chip = str(row["chip_group"])
        if chip not in by_chip:
            by_chip[chip] = {
                m: {"frames": 0, "gt": 0, "thresholds": {str(t): {"tp": 0, "fp": 0, "excl": 0} for t in thresholds}}
                for m in modes
            }
        gray = np.load(row["view_path"])
        width = int(gray.shape[1])
        refs = [list(map(float, ref)) for ref in row.get("references", [])]
        excluded = [
            list(map(float, rng))
            for rng in (*(row.get("ignored_ranges") or []), *(row.get("scoring_excluded_ranges") or []))
        ]

        for mode in modes:
            img, x_scale = axial_yolo_input(gray, preprocess_mode=mode)
            pred = yolo_model.predict(
                img, imgsz=640, conf=0.05, iou=0.5, max_det=64, verbose=False, rect=True
            )[0]
            boxes = pred.boxes.xyxy.detach().cpu().numpy()
            confs = pred.boxes.conf.detach().cpu().numpy()

            overall[mode]["frames"] += 1
            overall[mode]["gt"] += len(refs)
            by_chip[chip][mode]["frames"] += 1
            by_chip[chip][mode]["gt"] += len(refs)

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
                tkey = str(thr)
                for bucket in (overall[mode]["thresholds"][tkey], by_chip[chip][mode]["thresholds"][tkey]):
                    bucket["tp"] += int(scored["matched"])
                    bucket["fp"] += int(scored["extra"])
                    bucket["excl"] += int(scored["predictions_excluded_from_scoring"])

    # Compute recall & worst-chip summary at each threshold.
    chip_summary: dict[str, Any] = {}
    for chip, mdict in sorted(by_chip.items()):
        chip_summary[chip] = {}
        for mode in modes:
            gt = mdict[mode]["gt"]
            chip_summary[chip][mode] = {
                "frames": mdict[mode]["frames"],
                "gt": gt,
                "thresholds": {
                    tkey: {
                        **vals,
                        "recall": (vals["tp"] / gt) if gt > 0 else None,
                    }
                    for tkey, vals in mdict[mode]["thresholds"].items()
                },
            }

    for mode in modes:
        gt = overall[mode]["gt"]
        for tkey, vals in overall[mode]["thresholds"].items():
            vals["recall"] = (vals["tp"] / gt) if gt > 0 else None

    return {
        "yolo_path": str(yolo_path),
        "yolo_sha256": yolo_sha,
        "scoring_protocol": "official_1to1_hungarian_with_excluded_ranges_and_rect_true",
        "total_non_partial_frames": len(rows),
        "chip_groups_count": len(by_chip),
        "overall": overall,
        "by_chip": chip_summary,
    }


def eval_2d_opposite_endpoint_flank_asymmetry(joint_dir: Path) -> dict[str, Any]:
    """Inspect left vs right intensity-gradient polarity on 20261126_new vs replacement_02."""
    known_map = {r["id"]: r for r in _load_json(joint_dir / "known.json")}
    late_records = _load_json(joint_dir / "late" / "paired_ablation.json")
    target_chips = ("private_chip_20261126_new", "private_chip_20261126_replacement_02", "private_chip_20261126_chapter4_new_03")
    stats: dict[str, dict[str, list[float]]] = {
        c: {"left_grad": [], "right_grad": [], "wall_bright_ratio": [], "interior_iqr": []} for c in target_chips
    }
    for row in late_records:
        chip = row["group"]
        if row.get("partial") or chip not in stats:
            continue
        krow = known_map.get(row["id"])
        if krow is None or not Path(krow["view_path"]).exists():
            continue
        gray = np.load(krow["view_path"]).astype(np.float32)
        h, w = gray.shape
        margin = max(1, int(round(0.1 * h)))
        interior = gray[margin : h - margin, :]
        q25, q75 = np.percentile(interior, [25, 75])
        wall_max = float(np.percentile(np.vstack([gray[:margin, :], gray[h - margin :, :]]), 98))
        int_med = float(np.median(interior))
        stats[chip]["wall_bright_ratio"].append((wall_max - int_med) / max(float(q75 - q25), 1.0))
        stats[chip]["interior_iqr"].append(float(q75 - q25))

        center = np.mean(gray[int(h * 0.35) : int(h * 0.65), :], axis=0)
        for m in row["data"]["full"]["detection"]["matches"]:
            l_gt, r_gt = int(round(m["reference"][0])), int(round(m["reference"][1]))
            if 4 <= l_gt < w - 4 and 4 <= r_gt < w - 4:
                # Contrast step across left and right ground-truth caps (inside minus outside)
                stats[chip]["left_grad"].append(float(np.mean(center[l_gt + 1 : l_gt + 4]) - np.mean(center[l_gt - 3 : l_gt])))
                stats[chip]["right_grad"].append(float(np.mean(center[r_gt - 3 : r_gt]) - np.mean(center[r_gt + 1 : r_gt + 4])))

    return {
        chip: {
            "n_droplets": len(v["left_grad"]),
            "left_cap_inside_minus_outside_median": float(np.median(v["left_grad"])) if v["left_grad"] else None,
            "right_cap_inside_minus_outside_median": float(np.median(v["right_grad"])) if v["right_grad"] else None,
            "wall_glare_to_iqr_ratio_median": float(np.median(v["wall_bright_ratio"])) if v["wall_bright_ratio"] else None,
            "interior_iqr_median": float(np.median(v["interior_iqr"])) if v["interior_iqr"] else None,
        }
        for chip, v in stats.items()
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate sjr1 vision upgrades across full corpus.")
    parser.add_argument("--joint-dir", type=Path, default=DEFAULT_JOINT_DIR)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    online_recognizer, _ = load_yolo_bundle(DEFAULT_ONLINE_BUNDLE)
    report = {
        "schema": "sjr1-vision-upgrades-eval-v1",
        "hardware_operations": 0,
        "exp_2a_connected_filament_challenge": eval_2a_connected_filament_challenge(args.joint_dir, online_recognizer),
        "exp_2b_dormant_gate_historical_and_late": eval_2b_historical_and_late_gate(args.joint_dir, online_recognizer),
        "exp_2c_whole_corpus_iqr_vs_percentile": eval_2c_whole_corpus_iqr_vs_percentile(args.joint_dir),
        "exp_2d_opposite_endpoint_flank_asymmetry": eval_2d_opposite_endpoint_flank_asymmetry(args.joint_dir),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
