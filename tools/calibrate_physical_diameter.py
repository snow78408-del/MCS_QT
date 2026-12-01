"""Offline physical diameter Bland-Altman calibration & schema-v2 record builder.

Enforces unique droplet/sample IDs, independent training vs validation split
when fitting a volume-correction factor, and explicit pre-registered agreement
bounds (bias & 95% LoA half-width) before granting physical_scale_verified.
Zero hardware operations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from backend.vision.calibration import (
    CalibrationRecord,
    PhysicalMetrologyRecord,
    load_calibration,
)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_paired_diameter_observations(
    path: str | Path,
    *,
    pairing_mode: str = "droplet",
) -> list[dict[str, Any]]:
    if pairing_mode not in ("droplet", "condition_batch"):
        raise ValueError("pairing_mode must be 'droplet' or 'condition_batch'")
    source = Path(path)
    if source.suffix.lower() == ".json":
        payload = json.loads(source.read_text(encoding="utf-8-sig"))
        rows = payload["observations"] if isinstance(payload, dict) else payload
    else:
        with source.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    parsed: list[dict[str, Any]] = []
    seen_ids: set[tuple[str, str]] = set()
    for row in rows:
        online = float(row["online_um"])
        offline = float(row["offline_sphere_um"])
        if not (math.isfinite(online) and math.isfinite(offline) and online > 0.0 and offline > 0.0):
            raise ValueError(f"Invalid positive diameter pair: {row!r}")
        cid = str(row.get("condition_id", "")).strip()
        if not cid:
            raise ValueError(f"condition_id is required in every row: {row!r}")
        sample_id = str(row.get("sample_id") or row.get("droplet_id") or "").strip()
        if pairing_mode == "droplet":
            if not sample_id:
                raise ValueError("Each paired droplet row requires a non-empty sample_id or droplet_id")
            key = (cid, sample_id)
            if key in seen_ids:
                raise ValueError(f"Duplicate paired droplet record detected: {key}")
            seen_ids.add(key)
        parsed.append(
            {
                "condition_id": cid,
                "sample_id": sample_id or cid,
                "online_um": online,
                "offline_sphere_um": offline,
                "source_id": str(row.get("source_id", "")).strip(),
            }
        )
    if not parsed:
        raise ValueError("At least one paired online/offline observation is required")
    return parsed


def compute_bland_altman_calibration(
    observations: Sequence[dict[str, Any]],
    *,
    volume_correction_factor: float = 1.0,
) -> dict[str, Any]:
    if not observations:
        raise ValueError("observations must not be empty")
    if not math.isfinite(volume_correction_factor) or volume_correction_factor <= 0.0:
        raise ValueError("volume_correction_factor must be finite and positive")

    raw_online = np.asarray([float(row["online_um"]) for row in observations], dtype=np.float64)
    online = raw_online * (volume_correction_factor ** (1.0 / 3.0))
    offline = np.asarray([float(row["offline_sphere_um"]) for row in observations], dtype=np.float64)
    diffs = online - offline
    bias = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    loa_low = bias - 1.96 * sd
    loa_high = bias + 1.96 * sd
    loa_half = 0.5 * (loa_high - loa_low)
    rmse = float(np.sqrt(np.mean(diffs**2)))
    max_abs_rel = float(np.max(np.abs(diffs) / offline))
    vol_ratios = (offline / raw_online) ** 3
    recommended_volume_correction = float(np.median(vol_ratios))

    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row, on_val, off_val in zip(observations, online, offline):
        grouped[str(row["condition_id"])].append((float(on_val), float(off_val)))
    per_condition: dict[str, dict[str, float | int]] = {}
    for cid, items in sorted(grouped.items()):
        c_on = np.asarray([x[0] for x in items], dtype=np.float64)
        c_off = np.asarray([x[1] for x in items], dtype=np.float64)
        c_diff = c_on - c_off
        per_condition[cid] = {
            "count": len(items),
            "online_mean_um": float(np.mean(c_on)),
            "offline_mean_um": float(np.mean(c_off)),
            "bias_um": float(np.mean(c_diff)),
            "rmse_um": float(np.sqrt(np.mean(c_diff**2))),
        }

    return {
        "n_droplets": int(len(observations)),
        "applied_volume_correction_factor": float(volume_correction_factor),
        "bias_um": bias,
        "sd_um": sd,
        "loa_95_um": [float(loa_low), float(loa_high)],
        "loa_half_width_um": float(loa_half),
        "rmse_um": rmse,
        "max_abs_relative_error": max_abs_rel,
        "recommended_volume_correction_factor": recommended_volume_correction,
        "per_condition": per_condition,
    }


def build_v2_physical_calibration(
    base_calibration: CalibrationRecord,
    observations: Sequence[dict[str, Any]],
    *,
    validation_sha256: str,
    channel_width_um: float,
    channel_depth_um: float,
    depth_source: str,
    depth_uncertainty_um: float,
    end_correction_widths: float = 1.0 / 3.0,
    apply_recommended_volume_correction: bool = False,
    validation_observations: Sequence[dict[str, Any]] | None = None,
    max_allowed_abs_bias_um: float = 2.0,
    max_allowed_loa_half_width_um: float = 2.5,
) -> tuple[CalibrationRecord, dict[str, Any]]:
    fit_stats = compute_bland_altman_calibration(observations, volume_correction_factor=1.0)
    volume_factor = (
        fit_stats["recommended_volume_correction_factor"] if apply_recommended_volume_correction else 1.0
    )

    has_independent_val = validation_observations is not None and len(validation_observations) > 0
    if apply_recommended_volume_correction:
        eval_rows = validation_observations if has_independent_val else observations
        eval_stats = compute_bland_altman_calibration(eval_rows, volume_correction_factor=volume_factor)
        eval_scope = "independent_validation_set" if has_independent_val else "in_sample_fitted_only"
    else:
        eval_rows = validation_observations if has_independent_val else observations
        eval_stats = compute_bland_altman_calibration(eval_rows, volume_correction_factor=1.0)
        eval_scope = "independent_validation_set" if has_independent_val else "uncorrected_direct_comparison"

    failures: list[str] = []
    if depth_source == "nominal_mask_unverified":
        failures.append("depth_source_nominal_unverified")
    if eval_stats["n_droplets"] < 30:
        failures.append("fewer_than_30_validation_droplets")
    if apply_recommended_volume_correction and not has_independent_val:
        failures.append("fitted_volume_correction_requires_independent_validation_set")
    if abs(eval_stats["bias_um"]) > max_allowed_abs_bias_um:
        failures.append(
            f"abs_bias_exceeds_limit:{abs(eval_stats['bias_um']):.3f}>{max_allowed_abs_bias_um:.3f}"
        )
    if eval_stats["loa_half_width_um"] > max_allowed_loa_half_width_um:
        failures.append(
            f"loa_half_width_exceeds_limit:{eval_stats['loa_half_width_um']:.3f}>{max_allowed_loa_half_width_um:.3f}"
        )
    if len(validation_sha256) != 64:
        failures.append("invalid_validation_sha256")

    verified = len(failures) == 0
    metrology = PhysicalMetrologyRecord(
        channel_width_um=channel_width_um,
        channel_depth_um=channel_depth_um,
        depth_source=depth_source,
        depth_uncertainty_um=depth_uncertainty_um,
        volume_correction_factor=volume_factor,
        end_correction_widths=end_correction_widths,
        offline_sphere_bias_um=eval_stats["bias_um"],
        offline_sphere_loa_um=(eval_stats["loa_95_um"][0], eval_stats["loa_95_um"][1]),
        offline_sphere_n_droplets=eval_stats["n_droplets"],
        offline_validation_sha256=validation_sha256.lower(),
        max_allowed_abs_bias_um=max_allowed_abs_bias_um,
        max_allowed_loa_half_width_um=max_allowed_loa_half_width_um,
        physical_scale_verified=verified,
    )
    v2_record = CalibrationRecord(
        schema_version=2,
        calibration_id=f"{base_calibration.calibration_id}-phys-v2",
        created_at=base_calibration.created_at,
        magnification=base_calibration.magnification,
        view_id=base_calibration.view_id,
        pixel_to_micron=base_calibration.pixel_to_micron,
        uncertainty_um_per_px=base_calibration.uncertainty_um_per_px,
        calibration_image_sha256=base_calibration.calibration_image_sha256,
        cross_view_cv_percent=base_calibration.cross_view_cv_percent,
        physical_metrology=metrology,
    )
    v2_record.validate()
    report = {
        "schema": "physical-diameter-calibration-report-v2",
        "hardware_operations": 0,
        "base_calibration_id": base_calibration.calibration_id,
        "physical_scale_verified": v2_record.physical_scale_verified,
        "verification_failure_reasons": failures,
        "evaluation_scope": eval_scope,
        "volume_correction_applied": bool(apply_recommended_volume_correction),
        "fit_bland_altman": fit_stats,
        "evaluation_bland_altman": eval_stats,
        "validation_source_sha256": validation_sha256.lower(),
    }
    return v2_record, report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build schema-v2 physical calibration from offline free-sphere pairs.")
    parser.add_argument("--base-calibration", required=True, help="Existing schema-v1 calibration JSON.")
    parser.add_argument("--pairs", required=True, help="Primary paired CSV/JSON (requires condition_id & sample_id).")
    parser.add_argument("--validation-pairs", default=None, help="Optional independent validation CSV/JSON.")
    parser.add_argument("--pairing-mode", choices=("droplet", "condition_batch"), default="droplet")
    parser.add_argument("--channel-width-um", type=float, required=True)
    parser.add_argument("--channel-depth-um", type=float, required=True)
    parser.add_argument("--depth-source", required=True)
    parser.add_argument("--depth-uncertainty-um", type=float, default=1.0)
    parser.add_argument("--end-correction-widths", type=float, default=1.0 / 3.0)
    parser.add_argument("--max-abs-bias-um", type=float, default=2.0)
    parser.add_argument("--max-loa-half-width-um", type=float, default=2.5)
    parser.add_argument("--apply-volume-correction", action="store_true")
    parser.add_argument("--output-calibration", required=True)
    parser.add_argument("--output-report", required=True)
    args = parser.parse_args(argv)

    base = load_calibration(args.base_calibration)
    observations = load_paired_diameter_observations(args.pairs, pairing_mode=args.pairing_mode)
    val_obs = (
        load_paired_diameter_observations(args.validation_pairs, pairing_mode=args.pairing_mode)
        if args.validation_pairs
        else None
    )
    digest = file_sha256(args.validation_pairs or args.pairs)
    v2, report = build_v2_physical_calibration(
        base,
        observations,
        validation_sha256=digest,
        channel_width_um=args.channel_width_um,
        channel_depth_um=args.channel_depth_um,
        depth_source=args.depth_source,
        depth_uncertainty_um=args.depth_uncertainty_um,
        end_correction_widths=args.end_correction_widths,
        apply_recommended_volume_correction=args.apply_volume_correction,
        validation_observations=val_obs,
        max_allowed_abs_bias_um=args.max_abs_bias_um,
        max_allowed_loa_half_width_um=args.max_loa_half_width_um,
    )
    out_cal = Path(args.output_calibration)
    out_rep = Path(args.output_report)
    out_cal.parent.mkdir(parents=True, exist_ok=True)
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_cal.write_text(json.dumps(v2.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    out_rep.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
