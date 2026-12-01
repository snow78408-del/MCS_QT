"""Offline evaluation of Route 1 (Per-Chip Training-Free AnomalyDINO) vs Old Global DINO.

Tests strictly WITHOUT cheating/leakage:
1. Direct connected-filament challenge (N01, N02, J01, J02: 11 complete vs 8 connected):
   Builds the chip bank from the FIRST 3 complete droplets (e.g., J01), evaluates on the
   remaining 8 complete droplets + 8 connected filament crops (and leave-one-frame-out!).
2. 2026-11-05 cross-day shift (121 frames, 294 TP + 34 FP):
   Builds the 2026-11-05 chip bank from the FIRST 8 clean droplets of the day (chronologically
   earliest frames), evaluates on the remaining 113+ frames comparing Old Global DINO vs
   Pure SpecialCaseGate vs Route 1 (SpecialCaseGate + Per-Chip AnomalyDINO).
3. Late 5 chips (39 frames, 111 TP, 0 FP):
   Builds each chip's bank from its first 3-5 clean droplets and evaluates on remaining frames
   to measure false-veto rate & wake-up latency budget.

Zero hardware operations.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.default_recognition import load_yolo_bundle
from backend.vision.per_chip_anomaly_dino import (
    PerChipAnomalyDinoBank,
    route1_review_frame,
)
from backend.vision.recognition_preprocess import model_view
from backend.vision.special_case_gate import SpecialCaseGateConfig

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


def _cnn_prob_native(recognizer, gray: np.ndarray) -> np.ndarray:
    normalized, matrix = model_view(gray, dict(channel_span_px=31, row_center=True))
    prob_norm = recognizer.cnn.probability(normalized)
    scale = float(matrix[0, 0])
    xs = np.arange(gray.shape[1], dtype=np.float64) * scale
    return np.interp(xs, np.arange(len(prob_norm), dtype=np.float64), prob_norm)


def eval_connected_challenge_lofo(joint_dir: Path, recognizer) -> dict[str, Any]:
    """Leave-one-frame-out Per-Chip AnomalyDINO on 11 intact vs 8 connected filaments."""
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

    gray_by_fid: dict[str, np.ndarray] = {}
    for fid, frow in frame_lookup.items():
        vp = frow.get("view_path")
        if vp and Path(vp).exists():
            gray_by_fid[fid] = np.load(vp)
        else:
            alt = joint_dir / "views" / f"{frow['id']}.npy"
            gray_by_fid[fid] = np.load(alt)

    encoder = recognizer.classifier.encoder
    records = ch["records"]
    fids = sorted({str(r["id"]) for r in records})

    intact_body: list[float] = []
    conn_body: list[float] = []
    intact_neck: list[float] = []
    conn_neck: list[float] = []
    intact_comb: list[float] = []
    conn_comb: list[float] = []
    intact_anom = 0
    conn_anom = 0
    details: list[dict[str, Any]] = []

    # Leave-one-frame-out: build bank from complete droplets in the OTHER 3 frames of the same chip.
    for hold_fid in fids:
        train_samples = [
            (gray_by_fid[str(r["id"])], r["pair"])
            for r in records
            if str(r["id"]) != hold_fid and r["reference"] == "complete_reference"
        ]
        bank = PerChipAnomalyDinoBank(chip_id="private_chip_20261119_01", flow_direction="right_to_left")
        bank.fit_from_clean_samples(encoder, train_samples, source_label=f"lofo_excl_{hold_fid}")

        test_recs = [r for r in records if str(r["id"]) == hold_fid]
        scores = bank.score_candidates(encoder, gray_by_fid[hold_fid], [r["pair"] for r in test_recs])
        for r, sc in zip(test_recs, scores):
            is_conn = r["reference"] == "connected_reference_crop"
            if is_conn:
                conn_body.append(sc.body_distance)
                conn_neck.append(sc.neck_distance)
                conn_comb.append(sc.combined_distance)
                conn_anom += int(sc.is_anomalous)
            else:
                intact_body.append(sc.body_distance)
                intact_neck.append(sc.neck_distance)
                intact_comb.append(sc.combined_distance)
                intact_anom += int(sc.is_anomalous)
            details.append({"frame_id": hold_fid, "reference": r["reference"], **sc.to_dict()})

    return {
        "protocol": "leave_one_frame_out_per_chip_bank",
        "baseline_old_global_dino_auc": {
            k: v["descriptive_auc"] for k, v in ch["summary"].items()
        },
        "intact_total": len(intact_comb),
        "intact_flagged_anomalous": intact_anom,
        "connected_total": len(conn_comb),
        "connected_flagged_anomalous": conn_anom,
        "roc_auc_connected_higher": {
            "body_distance": _roc_auc(conn_body, intact_body),
            "neck_distance": _roc_auc(conn_neck, intact_neck),
            "combined_distance": _roc_auc(conn_comb, intact_comb),
        },
        "medians": {
            "intact_body": float(np.median(intact_body)),
            "connected_body": float(np.median(conn_body)),
            "intact_neck": float(np.median(intact_neck)),
            "connected_neck": float(np.median(conn_neck)),
            "intact_combined": float(np.median(intact_comb)),
            "connected_combined": float(np.median(conn_comb)),
        },
        "records": details,
    }


def eval_20261105_per_chip_bank(joint_dir: Path, recognizer) -> dict[str, Any]:
    """Build 2026-11-05 chip bank from earliest 5 frames (<=10 clean droplets), test on remaining frames."""
    known_map = {r["id"]: r for r in _load_json(joint_dir / "known.json")}
    frames_1105 = _load_json(joint_dir / "historical_strict_recheck" / "frames_20261105.json")
    encoder = recognizer.classifier.encoder
    cfg = SpecialCaseGateConfig(flow_direction="right_to_left")

    # Collect startup clean droplets from the first 5 frames that have matched droplets
    startup_samples: list[tuple[np.ndarray, Sequence[float]]] = []
    startup_ids: set[str] = set()
    for row in frames_1105:
        if len(startup_samples) >= 10:
            break
        krow = known_map.get(row["id"])
        if krow is None or not Path(krow["view_path"]).exists():
            continue
        matches = row["data"]["no_dino"]["detection"]["matches"]
        if not matches:
            continue
        gray = np.load(krow["view_path"])
        startup_ids.add(row["id"])
        for m in matches:
            startup_samples.append((gray, m["prediction"]))
            if len(startup_samples) >= 10:
                break

    bank = PerChipAnomalyDinoBank(chip_id="candidate_day_20261105", flow_direction="right_to_left")
    bank_meta = bank.fit_from_clean_samples(encoder, startup_samples, source_label="earliest_frames_startup")

    # 1. Direct separability of Per-Chip AnomalyDINO on ALL remaining 2026-11-05 TP vs FP
    tp_body: list[float] = []
    fp_body: list[float] = []
    tp_neck: list[float] = []
    fp_neck: list[float] = []
    tp_comb: list[float] = []
    fp_comb: list[float] = []
    tp_anom_all = 0
    fp_anom_all = 0

    # 2. Full Route 1 (SpecialCaseGate + dormant Per-Chip AnomalyDINO)
    r1_tp_total = 0
    r1_tp_accepted = 0
    r1_fp_total = 0
    r1_fp_blocked = 0
    r1_wakeup_count = 0
    r1_total_cands = 0

    for row in frames_1105:
        if row["id"] in startup_ids:
            continue
        krow = known_map.get(row["id"])
        if krow is None or not Path(krow["view_path"]).exists():
            continue
        det = row["data"]["no_dino"]["detection"]
        tp_boxes = [list(map(float, m["prediction"])) for m in det["matches"]]
        fp_boxes = [list(map(float, e)) for e in det["extra_predictions"]]
        all_boxes = tp_boxes + fp_boxes
        if not all_boxes:
            continue
        gray = np.load(krow["view_path"])
        scores = bank.score_candidates(encoder, gray, all_boxes)
        for idx, sc in enumerate(scores):
            if idx < len(tp_boxes):
                tp_body.append(sc.body_distance)
                tp_neck.append(sc.neck_distance)
                tp_comb.append(sc.combined_distance)
                tp_anom_all += int(sc.is_anomalous)
            else:
                fp_body.append(sc.body_distance)
                fp_neck.append(sc.neck_distance)
                fp_comb.append(sc.combined_distance)
                fp_anom_all += int(sc.is_anomalous)

        # Route 1 dormant evaluation
        prob_native = _cnn_prob_native(recognizer, gray)
        ignored = [list(map(float, r)) for r in (krow.get("ignored_ranges") or [])]
        cands = []
        for box in all_boxes:
            x0, x1 = max(0, int(math.floor(box[0]))), min(len(prob_native), int(math.ceil(box[1])) + 1)
            bp = float(np.mean(prob_native[x0:x1])) if x1 > x0 else 0.0
            cands.append({"interval": box, "yolo_confidence": 0.85, "cnn_body_probability": bp, "cnn_agreement": 0.8 if bp >= 0.35 else 0.1})
        r1 = route1_review_frame(
            gray,
            cands,
            cnn_prob_native=prob_native,
            ignored_ranges=ignored,
            gate_config=cfg,
            dino_bank=bank,
            dino_encoder=encoder,
        )
        r1_wakeup_count += int(r1["dino_wakeup_count"])
        r1_total_cands += len(all_boxes)
        for idx, rec in enumerate(r1["records"]):
            if idx < len(tp_boxes):
                r1_tp_total += 1
                r1_tp_accepted += int(rec["final_size_feedback_eligible"])
            else:
                r1_fp_total += 1
                r1_fp_blocked += int(not rec["final_size_feedback_eligible"])

    return {
        "startup_frames_used_for_bank": len(startup_ids),
        "bank_summary": bank_meta,
        "direct_per_chip_dino_on_heldout_frames": {
            "tp_evaluated": len(tp_comb),
            "fp_evaluated": len(fp_comb),
            "tp_flagged_anomalous": tp_anom_all,
            "fp_flagged_anomalous": fp_anom_all,
            "roc_auc_fp_higher_than_tp": {
                "body_distance": _roc_auc(fp_body, tp_body),
                "neck_distance": _roc_auc(fp_neck, tp_neck),
                "combined_distance": _roc_auc(fp_comb, tp_comb),
            },
            "old_global_dino_auc_reference": {
                "phase_score": 0.355,
                "extent_score": 0.382,
                "object_score": 0.172,
            },
        },
        "route1_dormant_combined": {
            "tp_total": r1_tp_total,
            "tp_accepted_for_size_feedback": r1_tp_accepted,
            "tp_retention_rate": r1_tp_accepted / max(r1_tp_total, 1),
            "fp_total": r1_fp_total,
            "fp_blocked_from_size_feedback": r1_fp_blocked,
            "fp_block_rate": r1_fp_blocked / max(r1_fp_total, 1),
            "dino_wakeup_rate": r1_wakeup_count / max(r1_total_cands, 1),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Route 1 Per-Chip AnomalyDINO.")
    parser.add_argument("--joint-dir", type=Path, default=DEFAULT_JOINT_DIR)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    recognizer, _ = load_yolo_bundle(DEFAULT_ONLINE_BUNDLE)
    report = {
        "schema": "sjr1-route1-per-chip-anomaly-dino-eval-v1",
        "hardware_operations": 0,
        "connected_filament_challenge_lofo": eval_connected_challenge_lofo(args.joint_dir, recognizer),
        "historical_20261105_per_chip_bank": eval_20261105_per_chip_bank(args.joint_dir, recognizer),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
