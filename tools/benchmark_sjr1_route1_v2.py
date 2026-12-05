"""Reproducible offline benchmark for Route 1 v2 Per-Chip AnomalyDINO & Temporal Ensemble.

Evaluates three complementary real-data checks (zero hardware operations):
  1. All 20 multi-frame chip groups in known.json (302 frames, 994 GT droplets),
     strictly self-bootstrapped with ZERO ground-truth labels:
       - Tier-1 bootstrap prefers clean_intact_droplet (YOLO>=0.75 + CNN agrees)
         so chips with high-conf YOLO FPs (e.g., 20261008) never poison M_chip.
       - Tier-2 fallback uses bootstrap_eligible (high-conf YOLO + clean physical
         topology, ignoring CNN shift) ONLY when Tier 1 has < 3 droplets
         (unblocking weak-CNN chips such as replacement_02).
       - Per-frame empty-oil flat-field subtraction on archival frames + dual-channel
         conformal thresholds + DINO neck arbitration for soft bright-core suspects.
  2. Connected-filament challenge (N01, N02, J01, J02: 11 complete vs 8 connected
     filaments) checking flat-field SpecialCaseGate + strict LOFO dual-channel
     Per-Chip AnomalyDINO AUC and filament blocking rate.
  3. High-speed aliased chronological frame stream (capture_30_50_40, target_0,
     80 real frames) validating TemporalBackgroundEstimator + EnsembleWindowSummary
     robust MAD outlier rejection (no unrealistic same-droplet ID tracking!).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.campaign.live_gateway import ChronologicalFrameStream
from backend.vision.default_recognition import load_yolo_bundle
from backend.vision.per_chip_anomaly_dino import (
    PerChipAnomalyDinoBank,
    TemporalBackgroundEstimator,
    route1_review_frame,
    select_route1_candidates,
    summarize_ensemble_window,
)
from backend.vision.recognition_scoring import aggregate, compare as official_compare
from backend.vision.special_case_gate import SpecialCaseGateConfig, evaluate_special_case_gate

JOINT_DIR = Path(r"E:\MCS_QT_Data\analysis\droplet_all_history_joint_20261127")
ONLINE_BUNDLE = Path(r"E:\MCS_QT_Data\analysis\online_default_mpc_20261115_v15\deployment\bundle.json")
CHRONO_DIR = Path(r"E:\MCS_QT_Data\experiments\private_chip_20261126_chapter4_new_03\capture_30_50_40")
V1_JSON = Path(r"E:\MCS_QT_Data\analysis\sjr1_upgrade_20261201\route1_full_chip_live_sim.json")
OUT_PATH = Path(r"E:\MCS_QT_Data\analysis\sjr1_upgrade_20261201\route1_v2_full_benchmark.json")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _dedup_yolo(prep: dict[str, Any], primary_variant: str, min_conf: float = 0.15) -> list[dict[str, Any]]:
    return select_route1_candidates(prep["candidates"], primary_variant, min_yolo_confidence=min_conf)


def eval_disjoint_candidate_ablation(recognizer: Any, encoder: Any, variant: str) -> dict[str, Any]:
    """Compare the candidate sources on identical frames excluded from the DINO bank."""
    by_chip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _load_json(JOINT_DIR / "known.json"):
        if not row.get("partial_positive") and Path(row["view_path"]).exists():
            by_chip[str(row["chip_group"])].append(row)

    all_scores: dict[str, list[dict]] = defaultdict(list)
    results = {}
    cfg = SpecialCaseGateConfig(flow_direction=recognizer.metadata["flow_direction"], primary_yolo_confidence=0.75)
    for chip, rows in sorted(by_chip.items()):
        if len(rows) < 5 or sum(len(row["references"]) for row in rows) < 10:
            continue
        n_startup = min(6, len(rows) // 3)
        startup, held_out = rows[:n_startup], rows[n_startup:40]
        startup_sources = {row["source_sha256"] for row in startup}
        examples = []
        scores: dict[str, list[dict]] = defaultdict(list)
        bank = None
        for index, row in enumerate([*startup, *held_out]):
            training = index < n_startup
            if not training and row["source_sha256"] in startup_sources:
                continue
            gray = np.load(row["view_path"])
            excluded = row.get("ignored_ranges") or ()
            prep = recognizer.prepare(gray, ignored_ranges=excluded)
            raw_prob = recognizer.cnn.probability(prep["normalized"])
            scale = float(prep["matrix"][0][0])
            prob = np.interp(np.arange(gray.shape[1]) * scale, np.arange(len(raw_prob)), raw_prob)
            review_args = dict(
                cnn_prob_native=prob, ignored_ranges=excluded, gate_config=cfg,
                expected_span_px_range=(16.0, 45.0),
            )
            yolo = _dedup_yolo(prep, variant)
            if training:
                decisions = evaluate_special_case_gate(
                    gray, yolo, cnn_prob_native=prob, ignored_ranges=excluded, config=cfg,
                )["decisions"]
                examples.extend((gray, dec["interval"]) for dec in decisions if dec["bootstrap_eligible"])
                continue
            if bank is None and len(examples) >= 3:
                bank = PerChipAnomalyDinoBank(chip_id=chip, flow_direction=cfg.flow_direction)
                bank.fit_from_clean_samples(encoder, examples[:8], source_label="disjoint_archived_startup")
            combined = select_route1_candidates(prep["candidates"], variant, include_cnn=True)
            original = recognizer.review(gray, prep)["intervals"]
            outputs = {"current_chain": original}
            for arm, candidates in (("route1_yolo", yolo), ("route1_yolo_cnn", combined)):
                outputs[arm] = route1_review_frame(
                    gray, candidates, dino_bank=bank, dino_encoder=encoder, **review_args,
                )["size_feedback_eligible_intervals"]
            for arm, intervals in outputs.items():
                scores[arm].append(official_compare(
                    intervals, row["references"], gray.shape[1],
                    excluded=[*excluded, *(row.get("scoring_excluded_ranges") or ())],
                ))
        for arm, rows_scored in scores.items():
            all_scores[arm].extend(rows_scored)
        results[chip] = {
            "startup_sources": sorted(startup_sources),
            "bank_size": bank.bank_size if bank is not None else 0,
            "arms": {arm: aggregate(values) for arm, values in scores.items()},
        }
    return {
        "split": "Within-chip source-disjoint development check in archive order",
        "hardware_operations": 0,
        "by_chip": results,
        "overall": {arm: aggregate(values) for arm, values in all_scores.items()},
    }


def eval_20_chips(recognizer: Any, encoder: Any, primary_variant: str) -> dict[str, Any]:
    known = _load_json(JOINT_DIR / "known.json")
    by_chip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in known:
        if r.get("partial_positive") or not Path(r["view_path"]).exists():
            continue
        by_chip[str(r["chip_group"])].append(r)

    gate_cfg = SpecialCaseGateConfig(flow_direction="right_to_left", primary_yolo_confidence=0.75)
    chip_results: dict[str, Any] = {}
    totals = {
        "frames": 0,
        "gt": 0,
        "yolo75_tp": 0,
        "yolo75_fp": 0,
        "yolo25_tp": 0,
        "yolo25_fp": 0,
        "route1_v2_tp": 0,
        "route1_v2_fp": 0,
        "route1_clean_bypass": 0,
        "route1_dino_wakeups": 0,
        "route1_total_cands": 0,
        "route1_rescued_gray": 0,
        "route1_rescued_soft_fil": 0,
    }
    all_fast_ms: list[float] = []
    all_r1_ms: list[float] = []

    for chip, rows in sorted(by_chip.items()):
        gt_chip = sum(len(r.get("references", [])) for r in rows)
        if len(rows) < 5 or gt_chip < 10:
            continue

        prepared_frames: list[dict[str, Any]] = []
        for row in rows[:40]:
            gray = np.load(row["view_path"])
            t0 = time.perf_counter()
            prep = recognizer.prepare(gray)
            scale = float(np.asarray(prep["matrix"])[0, 0])
            prob_norm = recognizer.cnn.probability(prep["normalized"])
            prob_native = np.interp(np.arange(gray.shape[1], dtype=np.float64) * scale, np.arange(len(prob_norm)), prob_norm)
            t_fast_ms = (time.perf_counter() - t0) * 1000.0
            all_fast_ms.append(t_fast_ms)
            prepared_frames.append(
                {
                    "row": row,
                    "gray": gray,
                    "prob_native": prob_native,
                    "cands": _dedup_yolo(prep, primary_variant, min_conf=0.15),
                    "fast_ms": t_fast_ms,
                }
            )

        # Two-tier self-bootstrap (ZERO GT labels!):
        # Tier 1: clean_intact_droplet (YOLO>=0.75 + CNN agrees + clean topology).
        startup_samples: list[tuple[np.ndarray, list[float]]] = []
        startup_mode = "tier1_clean_0.75"
        for pf in prepared_frames:
            if len(startup_samples) >= 8:
                break
            g = evaluate_special_case_gate(
                pf["gray"],
                pf["cands"],
                cnn_prob_native=pf["prob_native"],
                ignored_ranges=pf["row"].get("ignored_ranges") or (),
                config=gate_cfg,
            )
            for dec in g["decisions"]:
                if dec["category"] == "clean_intact_droplet":
                    startup_samples.append((pf["gray"], dec["interval"]))
                    if len(startup_samples) >= 8:
                        break
        # Tier 2 fallback: bootstrap_eligible (YOLO>=0.75 + clean topology, ignores CNN shift)
        # ONLY if Tier 1 found < 3 clean droplets (prevents bank deadlock on weak-CNN chips!).
        if len(startup_samples) < 3:
            startup_mode = "tier2_topology_0.75"
            for pf in prepared_frames:
                if len(startup_samples) >= 8:
                    break
                g = evaluate_special_case_gate(
                    pf["gray"],
                    pf["cands"],
                    cnn_prob_native=pf["prob_native"],
                    ignored_ranges=pf["row"].get("ignored_ranges") or (),
                    config=gate_cfg,
                )
                for dec in g["decisions"]:
                    if dec["bootstrap_eligible"]:
                        startup_samples.append((pf["gray"], dec["interval"]))
                        if len(startup_samples) >= 8:
                            break
        # Tier 3 fallback: relaxed YOLO>=0.40 clean topology for ultra-weak contrast chips.
        if len(startup_samples) < 3:
            startup_mode = "tier3_relaxed_0.40"
            cfg_boot = SpecialCaseGateConfig(flow_direction="right_to_left", primary_yolo_confidence=0.40)
            for pf in prepared_frames:
                if len(startup_samples) >= 6:
                    break
                g = evaluate_special_case_gate(
                    pf["gray"],
                    pf["cands"],
                    cnn_prob_native=pf["prob_native"],
                    ignored_ranges=pf["row"].get("ignored_ranges") or (),
                    config=cfg_boot,
                )
                for dec in g["decisions"]:
                    if dec["bootstrap_eligible"]:
                        startup_samples.append((pf["gray"], dec["interval"]))
                        if len(startup_samples) >= 6:
                            break

        bank: PerChipAnomalyDinoBank | None = None
        if len(startup_samples) >= 3:
            bank = PerChipAnomalyDinoBank(chip_id=chip, flow_direction="right_to_left", dual_channel_gate=True)
            bank.fit_from_clean_samples(encoder, startup_samples, source_label=startup_mode)

        c_gt = 0
        y75_tp = y75_fp = 0
        y25_tp = y25_fp = 0
        r2_tp = r2_fp = 0
        c_clean = c_wake = c_cands = c_resc_gray = c_resc_soft = 0
        chip_ms: list[float] = []

        for pf in prepared_frames:
            row = pf["row"]
            gray = pf["gray"]
            width = int(gray.shape[1])
            refs = [list(map(float, ref)) for ref in row.get("references", [])]
            excluded = [
                list(map(float, rng))
                for rng in (*(row.get("ignored_ranges") or []), *(row.get("scoring_excluded_ranges") or []))
            ]
            c_gt += len(refs)

            s75 = official_compare([c["interval"] for c in pf["cands"] if float(c["yolo_confidence"]) >= 0.75], refs, width, excluded=excluded)
            y75_tp += int(s75["matched"])
            y75_fp += int(s75["extra"])

            s25 = official_compare([c["interval"] for c in pf["cands"] if float(c["yolo_confidence"]) >= 0.25], refs, width, excluded=excluded)
            y25_tp += int(s25["matched"])
            y25_fp += int(s25["extra"])

            t1 = time.perf_counter()
            r2 = route1_review_frame(
                gray,
                pf["cands"],
                cnn_prob_native=pf["prob_native"],
                ignored_ranges=row.get("ignored_ranges") or (),
                gate_config=gate_cfg,
                dino_bank=bank,
                dino_encoder=encoder if bank is not None else None,
                expected_span_px_range=(16.0, 45.0),
            )
            tot_ms = pf["fast_ms"] + (time.perf_counter() - t1) * 1000.0
            chip_ms.append(tot_ms)
            all_r1_ms.append(tot_ms)

            sr2 = official_compare(r2["size_feedback_eligible_intervals"], refs, width, excluded=excluded)
            r2_tp += int(sr2["matched"])
            r2_fp += int(sr2["extra"])
            c_clean += int(r2["clean_bypass_count"])
            c_wake += int(r2["dino_wakeup_count"])
            c_cands += len(pf["cands"])
            c_resc_gray += sum(1 for rec in r2["records"] if rec["final_status"] == "rescued_by_per_chip_anomaly_dino")
            c_resc_soft += sum(1 for rec in r2["records"] if rec["final_status"] == "rescued_soft_filament_by_per_chip_dino")

        chip_results[chip] = {
            "frames": len(prepared_frames),
            "gt": c_gt,
            "bank_initialized": bank is not None,
            "bank_startup_mode": startup_mode if bank is not None else "uninitialized",
            "bank_size": bank.bank_size if bank is not None else 0,
            "body_threshold": bank.body_threshold if bank is not None else None,
            "neck_threshold": bank.neck_threshold if bank is not None else None,
            "yolo_0p75": {"tp": y75_tp, "fp": y75_fp, "recall": y75_tp / max(c_gt, 1)},
            "yolo_0p25": {"tp": y25_tp, "fp": y25_fp, "recall": y25_tp / max(c_gt, 1)},
            "route1_v2": {
                "tp": r2_tp,
                "fp": r2_fp,
                "recall": r2_tp / max(c_gt, 1),
                "delta_tp_vs_0p75": r2_tp - y75_tp,
                "delta_fp_vs_0p75": r2_fp - y75_fp,
                "delta_fp_vs_0p25": r2_fp - y25_fp,
                "rescued_gray": c_resc_gray,
                "rescued_soft_fil": c_resc_soft,
                "dino_wakeup_rate": c_wake / max(c_cands, 1),
                "median_frame_ms": float(np.median(chip_ms)),
                "p95_frame_ms": float(np.percentile(chip_ms, 95)),
            },
        }
        totals["frames"] += len(prepared_frames)
        totals["gt"] += c_gt
        totals["yolo75_tp"] += y75_tp
        totals["yolo75_fp"] += y75_fp
        totals["yolo25_tp"] += y25_tp
        totals["yolo25_fp"] += y25_fp
        totals["route1_v2_tp"] += r2_tp
        totals["route1_v2_fp"] += r2_fp
        totals["route1_clean_bypass"] += c_clean
        totals["route1_dino_wakeups"] += c_wake
        totals["route1_total_cands"] += c_cands
        totals["route1_rescued_gray"] += c_resc_gray
        totals["route1_rescued_soft_fil"] += c_resc_soft

    return {
        "overall": {
            **totals,
            "yolo75_recall": totals["yolo75_tp"] / max(totals["gt"], 1),
            "yolo25_recall": totals["yolo25_tp"] / max(totals["gt"], 1),
            "route1_v2_recall": totals["route1_v2_tp"] / max(totals["gt"], 1),
            "route1_v2_precision": totals["route1_v2_tp"] / max(totals["route1_v2_tp"] + totals["route1_v2_fp"], 1),
            "route1_wakeup_rate": totals["route1_dino_wakeups"] / max(totals["route1_total_cands"], 1),
            "fast_path_median_ms": float(np.median(all_fast_ms)),
            "route1_v2_median_ms": float(np.median(all_r1_ms)),
            "route1_v2_p95_ms": float(np.percentile(all_r1_ms, 95)),
        },
        "by_chip": chip_results,
    }


def eval_connected_filament_safety(recognizer: Any, encoder: Any) -> dict[str, Any]:
    """Leave-one-frame-out safety check on 11 intact vs 8 connected filaments (N01, N02, J01, J02)."""
    ch_path = JOINT_DIR / "disputed_dino_actual_candidates_20261127" / "connected_challenge.json"
    if not ch_path.exists():
        return {"skipped": True}
    ch = _load_json(ch_path)
    known = _load_json(JOINT_DIR / "known.json")
    fresh = _load_json(JOINT_DIR / "genuine_new_source" / "frozen_labels.json")
    frame_lookup: dict[str, dict[str, Any]] = {}
    for row in known:
        if row.get("role") == "new_original" and row.get("previous_id") in ("N01", "N02"):
            frame_lookup[str(row["previous_id"])] = row
    for row in fresh:
        if row.get("id") in ("J01", "J02"):
            frame_lookup[str(row["id"])] = row

    gray_by_fid: dict[str, np.ndarray] = {}
    prob_by_fid: dict[str, np.ndarray] = {}
    for fid, frow in frame_lookup.items():
        vp = frow.get("view_path")
        gray = np.load(vp) if vp and Path(vp).exists() else np.load(JOINT_DIR / "views" / f"{frow['id']}.npy")
        gray_by_fid[fid] = gray
        prep = recognizer.prepare(gray)
        scale = float(np.asarray(prep["matrix"])[0, 0])
        prob_norm = recognizer.cnn.probability(prep["normalized"])
        prob_by_fid[fid] = np.interp(np.arange(gray.shape[1], dtype=np.float64) * scale, np.arange(len(prob_norm)), prob_norm)

    records = ch["records"]
    fids = sorted({str(r["id"]) for r in records})
    gate_cfg = SpecialCaseGateConfig(flow_direction="right_to_left", primary_yolo_confidence=0.75)

    y_true: list[int] = []
    body_s: list[float] = []
    neck_s: list[float] = []
    comb_s: list[float] = []
    intact_gate_fp = 0
    fil_gate_caught = 0
    intact_dino_flagged = 0
    fil_dino_blocked = 0
    intact_route1_passed = 0
    fil_route1_blocked = 0

    for hold_fid in fids:
        train_samples = [
            (gray_by_fid[str(r["id"])], r["pair"])
            for r in records
            if str(r["id"]) != hold_fid and r["reference"] == "complete_reference"
        ]
        bank = PerChipAnomalyDinoBank(chip_id="private_chip_20261119_01", flow_direction="right_to_left", dual_channel_gate=True)
        bank.fit_from_clean_samples(encoder, train_samples, source_label=f"lofo_excl_{hold_fid}")

        test_recs = [r for r in records if str(r["id"]) == hold_fid]
        gray = gray_by_fid[hold_fid]
        prob = prob_by_fid[hold_fid]
        scores = bank.score_candidates(encoder, gray, [r["pair"] for r in test_recs])
        for r, sc in zip(test_recs, scores):
            is_conn = r["reference"] == "connected_reference_crop"
            y_true.append(1 if is_conn else 0)
            body_s.append(sc.body_distance)
            neck_s.append(sc.neck_distance)
            comb_s.append(sc.combined_distance)
            if is_conn:
                fil_dino_blocked += int(sc.is_anomalous)
            else:
                intact_dino_flagged += int(sc.is_anomalous)

            # Full end-to-end Route 1 v2 decision on this candidate
            r2 = route1_review_frame(
                gray,
                [{"interval": list(map(float, r["pair"])), "yolo_confidence": 0.90, "cnn_body_probability": 0.90, "cnn_agreement": 0.90}],
                cnn_prob_native=prob,
                gate_config=gate_cfg,
                dino_bank=bank,
                dino_encoder=encoder,
            )
            dec = r2["records"][0]
            if is_conn:
                if dec["category"] == "unbroken_filament":
                    fil_gate_caught += 1
                if not dec["final_size_feedback_eligible"]:
                    fil_route1_blocked += 1
            else:
                if dec["category"] == "unbroken_filament":
                    intact_gate_fp += 1
                if dec["final_size_feedback_eligible"]:
                    intact_route1_passed += 1

    return {
        "n_intact": sum(1 for y in y_true if y == 0),
        "n_connected_filament": sum(1 for y in y_true if y == 1),
        "gate_v2_intact_false_alarm": intact_gate_fp,
        "gate_v2_filament_caught": fil_gate_caught,
        "dino_v2_body_auc": float(roc_auc_score(y_true, body_s)),
        "dino_v2_neck_auc": float(roc_auc_score(y_true, neck_s)),
        "dino_v2_combined_auc": float(roc_auc_score(y_true, comb_s)),
        "dino_v2_dual_channel_intact_flagged": intact_dino_flagged,
        "dino_v2_dual_channel_filament_blocked": fil_dino_blocked,
        "route1_v2_end_to_end_intact_passed": intact_route1_passed,
        "route1_v2_end_to_end_filament_blocked": fil_route1_blocked,
    }


def eval_chrono_ensemble(recognizer: Any, encoder: Any, primary_variant: str) -> dict[str, Any]:
    """Validate high-speed TemporalBackgroundEstimator + EnsembleWindowSummary on 80 real frames."""
    if not CHRONO_DIR.exists():
        return {"skipped": True}
    stream = ChronologicalFrameStream(CHRONO_DIR, phase_filter=("target_0",), max_frames=80)
    bg_est = TemporalBackgroundEstimator(window_frames=15, min_frames=5)
    gate_cfg = SpecialCaseGateConfig(flow_direction="right_to_left", primary_yolo_confidence=0.75)

    frames_cache: list[dict[str, Any]] = []
    for _ in range(stream.total_frames):
        gray = stream.next_frame(wrap=False).gray_rectified
        bg = bg_est.update(gray)
        prep = recognizer.prepare(gray)
        scale = float(np.asarray(prep["matrix"])[0, 0])
        prob_norm = recognizer.cnn.probability(prep["normalized"])
        prob_native = np.interp(np.arange(gray.shape[1], dtype=np.float64) * scale, np.arange(len(prob_norm)), prob_norm)
        frames_cache.append({"gray": gray, "bg": bg, "prob": prob_native, "cands": _dedup_yolo(prep, primary_variant, 0.15)})

    boot: list[tuple[np.ndarray, list[float]]] = []
    for f in frames_cache[:20]:
        if len(boot) >= 8:
            break
        g = evaluate_special_case_gate(f["gray"], f["cands"], cnn_prob_native=f["prob"], config=gate_cfg, background_gray=f["bg"])
        for d in g["decisions"]:
            if d["category"] == "clean_intact_droplet":
                boot.append((f["gray"], d["interval"]))
                if len(boot) >= 8:
                    break
    if len(boot) < 3:
        for f in frames_cache[:20]:
            if len(boot) >= 8:
                break
            g = evaluate_special_case_gate(f["gray"], f["cands"], cnn_prob_native=f["prob"], config=gate_cfg, background_gray=f["bg"])
            for d in g["decisions"]:
                if d["bootstrap_eligible"]:
                    boot.append((f["gray"], d["interval"]))
                    if len(boot) >= 8:
                        break

    bank = PerChipAnomalyDinoBank(chip_id="chrono_target_0", flow_direction="right_to_left", dual_channel_gate=True)
    if len(boot) >= 3:
        bank.fit_from_clean_samples(encoder, boot)

    reviews: list[dict[str, Any]] = []
    for f in frames_cache:
        reviews.append(
            route1_review_frame(
                f["gray"],
                f["cands"],
                cnn_prob_native=f["prob"],
                gate_config=gate_cfg,
                dino_bank=bank if bank.is_ready else None,
                dino_encoder=encoder if bank.is_ready else None,
                background_gray=f["bg"],
            )
        )

    # Split into 4 windows of 20 frames each (high-speed aliased ensemble consensus)
    windows = [summarize_ensemble_window(reviews[i : i + 20]).to_dict() for i in range(0, len(reviews), 20)]
    return {
        "total_frames": len(reviews),
        "bank_size": bank.bank_size,
        "temporal_bg_ready": bg_est.is_ready,
        "windows_20f": windows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-ablation", type=Path, metavar="OUTPUT_JSON")
    args = parser.parse_args()
    recognizer, _ = load_yolo_bundle(ONLINE_BUNDLE)
    encoder = recognizer.classifier.encoder
    primary_variant = recognizer.parameters.get("variant", "raw")

    if args.candidate_ablation:
        result = eval_disjoint_candidate_ablation(recognizer, encoder, primary_variant)
        args.candidate_ablation.parent.mkdir(parents=True, exist_ok=True)
        with args.candidate_ablation.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False)
        print(json.dumps(result["overall"], ensure_ascii=False))
        return 0

    chips_v2 = eval_20_chips(recognizer, encoder, primary_variant)
    fil_safety = eval_connected_filament_safety(recognizer, encoder)
    chrono = eval_chrono_ensemble(recognizer, encoder, primary_variant)

    v1_ref = _load_json(V1_JSON) if V1_JSON.exists() else None
    delta_vs_v1 = None
    if v1_ref is not None:
        delta_vs_v1 = {
            "v1_tp": v1_ref["overall"]["route1_tp"],
            "v2_tp": chips_v2["overall"]["route1_v2_tp"],
            "delta_tp": chips_v2["overall"]["route1_v2_tp"] - v1_ref["overall"]["route1_tp"],
            "v1_fp": v1_ref["overall"]["route1_fp"],
            "v2_fp": chips_v2["overall"]["route1_v2_fp"],
            "delta_fp": chips_v2["overall"]["route1_v2_fp"] - v1_ref["overall"]["route1_fp"],
            "v1_recall": v1_ref["overall"]["route1_recall"],
            "v2_recall": chips_v2["overall"]["route1_v2_recall"],
        }

    out = {
        "schema": "sjr1-route1-v2-full-benchmark-v2",
        "hardware_operations": 0,
        "delta_vs_v1": delta_vs_v1,
        "twenty_chip_eval": chips_v2,
        "connected_filament_safety": fil_safety,
        "chronological_80f_ensemble": chrono,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {OUT_PATH}")
    print("DELTA_VS_V1:", json.dumps(delta_vs_v1))
    print("OVERALL_V2:", json.dumps(chips_v2["overall"]))
    print("FILAMENT_SAFETY:", json.dumps(fil_safety))
    print("CHRONO_WINDOWS:", json.dumps(chrono.get("windows_20f", [])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
