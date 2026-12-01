"""Strict 5-fold Leave-One-Chip-Out (LOCO) evaluation of side-aware endpoint refinement.

Addresses the opposite-sign per-chip endpoint bias uncovered in sjr1 v2:
- Downstream (left) cap shows very faint intensity step (+0.03 to +0.29) while
  upstream (right) cap shows a strong dark meniscus (-1.43 to -3.15).
- Tests whether a lightweight flow-direction-aware, locally-normalized ridge
  refiner (trained ONLY on the 4 dev chips per fold, zero in-sample leakage)
  reduces endpoint MAE and length P95 on the held-out 5th chip—honestly
  reporting every chip including worst-chip 20261126_new and replacement_02.

Zero hardware operations.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_JOINT_DIR = Path(r"E:\MCS_QT_Data\analysis\droplet_all_history_joint_20261127")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _side_local_features(gray: np.ndarray, pos_x: float, *, side: str) -> np.ndarray:
    """Extract locally z-scored intensity & axial gradient profile around one cap.

    Flips the spatial axis for the right cap so features are expressed in
    (outside -> cap -> inside) orientation, plus retains an explicit side flag
    and chip-level glare/contrast summary so left vs right optical asymmetry is
    modeled explicitly.
    """
    h, w = gray.shape
    img = gray.astype(np.float32)
    r0, r1 = int(h * 0.30), max(int(h * 0.30) + 1, int(h * 0.70))
    center = np.mean(img[r0:r1, :], axis=0)
    upper = np.mean(img[max(1, int(h * 0.12)) : max(2, int(h * 0.28)), :], axis=0)
    lower = np.mean(img[min(h - 2, int(h * 0.72)) : min(h - 1, int(h * 0.88)), :], axis=0)
    flank = 0.5 * (upper + lower)

    # Sample at offsets [-10..+10] px in canonical (outside -> cap -> inside) coordinates
    offsets = np.arange(-10, 11, 2, dtype=np.float32)  # 11 points
    xs = pos_x + offsets if side == "left" else pos_x - offsets
    xs = np.clip(xs, 0.0, float(w - 1))
    c_prof = np.interp(xs, np.arange(w, dtype=np.float32), center)
    f_prof = np.interp(xs, np.arange(w, dtype=np.float32), flank)
    diff_prof = c_prof - f_prof

    # Local z-normalization so cross-chip brightness shifts cancel out
    c_norm = (c_prof - float(np.mean(c_prof))) / max(float(np.std(c_prof)), 1.0)
    d_norm = (diff_prof - float(np.mean(diff_prof))) / max(float(np.std(diff_prof)), 1.0)
    grad = np.diff(c_norm)
    return np.concatenate([c_norm, d_norm, grad, np.asarray([1.0], dtype=np.float32)])


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 25.0) -> np.ndarray:
    reg = alpha * np.eye(X.shape[1], dtype=np.float64)
    reg[-1, -1] = 1e-6  # unpenalized bias term
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


def evaluate_loco_side_aware_endpoints(joint_dir: Path, *, ridge_alpha: float = 25.0, max_shift_px: float = 6.0) -> dict[str, Any]:
    known_map = {r["id"]: r for r in _load_json(joint_dir / "known.json")}
    records = _load_json(joint_dir / "late" / "paired_ablation.json")

    by_chip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        if row.get("partial"):
            continue
        krow = known_map.get(row["id"])
        if krow is None or not Path(krow["view_path"]).exists():
            continue
        gray = np.load(krow["view_path"])
        for m in row["data"]["full"]["detection"]["matches"]:
            gt_l, gt_r = float(m["reference"][0]), float(m["reference"][1])
            pr_l, pr_r = float(m["prediction"][0]), float(m["prediction"][1])
            by_chip[row["group"]].append(
                {
                    "gt_l": gt_l,
                    "gt_r": gt_r,
                    "pr_l": pr_l,
                    "pr_r": pr_r,
                    "feat_l": _side_local_features(gray, pr_l, side="left"),
                    "feat_r": _side_local_features(gray, pr_r, side="right"),
                    "err_l": gt_l - pr_l,  # correction target: pr_l + shift -> gt_l
                    "err_r": gt_r - pr_r,
                }
            )

    chips = sorted(by_chip.keys())
    per_chip_results: dict[str, Any] = {}
    all_raw_ep: list[float] = []
    all_adj_ep: list[float] = []
    all_raw_rel: list[float] = []
    all_adj_rel: list[float] = []

    for hold_chip in chips:
        dev = [item for c in chips if c != hold_chip for item in by_chip[c]]
        test = by_chip[hold_chip]

        Xl = np.stack([d["feat_l"] for d in dev])
        yl = np.asarray([d["err_l"] for d in dev], dtype=np.float64)
        Xr = np.stack([d["feat_r"] for d in dev])
        yr = np.asarray([d["err_r"] for d in dev], dtype=np.float64)

        wl = _fit_ridge(Xl, yl, alpha=ridge_alpha)
        wr = _fit_ridge(Xr, yr, alpha=ridge_alpha)

        raw_ep, adj_ep = [], []
        raw_rel, adj_rel = [], []
        raw_len_bias, adj_len_bias = [], []
        for item in test:
            dl = float(np.clip(item["feat_l"] @ wl, -max_shift_px, max_shift_px))
            dr = float(np.clip(item["feat_r"] @ wr, -max_shift_px, max_shift_px))
            gt_l, gt_r = item["gt_l"], item["gt_r"]
            gt_len = max(gt_r - gt_l, 1e-6)
            pr_l, pr_r = item["pr_l"], item["pr_r"]
            ad_l, ad_r = pr_l + dl, pr_r + dr
            if ad_r <= ad_l + 2.0:
                ad_l, ad_r = pr_l, pr_r

            raw_ep.append(0.5 * (abs(pr_l - gt_l) + abs(pr_r - gt_r)))
            adj_ep.append(0.5 * (abs(ad_l - gt_l) + abs(ad_r - gt_r)))
            raw_len_bias.append((pr_r - pr_l) - gt_len)
            adj_len_bias.append((ad_r - ad_l) - gt_len)
            raw_rel.append(abs((pr_r - pr_l) - gt_len) / gt_len)
            adj_rel.append(abs((ad_r - ad_l) - gt_len) / gt_len)

        all_raw_ep.extend(raw_ep)
        all_adj_ep.extend(adj_ep)
        all_raw_rel.extend(raw_rel)
        all_adj_rel.extend(adj_rel)
        per_chip_results[hold_chip] = {
            "count": len(test),
            "raw_endpoint_mae_px": float(np.mean(raw_ep)),
            "loco_side_aware_endpoint_mae_px": float(np.mean(adj_ep)),
            "raw_length_bias_px": float(np.mean(raw_len_bias)),
            "loco_side_aware_length_bias_px": float(np.mean(adj_len_bias)),
            "raw_length_rel_p95": float(np.percentile(raw_rel, 95)),
            "loco_side_aware_length_rel_p95": float(np.percentile(adj_rel, 95)),
        }

    return {
        "schema": "sjr1-loco-side-aware-endpoint-eval-v1",
        "hardware_operations": 0,
        "ridge_alpha": ridge_alpha,
        "max_shift_px": max_shift_px,
        "overall": {
            "count": len(all_raw_ep),
            "raw_endpoint_mae_px": float(np.mean(all_raw_ep)),
            "loco_side_aware_endpoint_mae_px": float(np.mean(all_adj_ep)),
            "raw_length_rel_p95": float(np.percentile(all_raw_rel, 95)),
            "loco_side_aware_length_rel_p95": float(np.percentile(all_adj_rel, 95)),
        },
        "by_chip": per_chip_results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Strict LOCO evaluation of side-aware endpoint refinement.")
    parser.add_argument("--joint-dir", type=Path, default=DEFAULT_JOINT_DIR)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = evaluate_loco_side_aware_endpoints(args.joint_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
