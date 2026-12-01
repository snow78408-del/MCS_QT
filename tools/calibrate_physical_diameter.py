"""Offline physical diameter Bland-Altman calibration & schema-v2 record builder.

Compares online plug-equivalent diameter readings against independent offline
microscopy measurements of collected free spherical droplets (or cured
microspheres), computes Bland-Altman agreement and volume-correction factor,
and emits a validated schema-v2 CalibrationRecord JSON without touching hardware.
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


def load_paired_diameter_observations(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if source.suffix.lower() == ".json":
        payload = json.loads(source.read_text(encoding="utf-8-sig"))
        rows = payload["observations"] if isinstance(payload, dict) else payload
    else:
        with source.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    parsed: list[dict[str, Any]] = []
    for row in rows:
        online = float(row["online_um"])
        offline = float(row["offline_sphere_um"])
        if not (math.isfinite(online) and math.isfinite(offline) and online > 0.0 and offline > 0.0):
            raise ValueError(f"Invalid positive diameter pair: {row!r}")
        parsed.append(
            {
                "condition_id": str(row.get("condition_id", "default")).strip() or "default",
                "online_um": online,
                "offline_sphere_um": offline,
            }
        )
    if not parsed:
        raise ValueError("At least one paired online/offline observation is required")
    return parsed


def compute_bland_altman_calibration(
    observations: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    if not observations:
        raise ValueError("observations must not be empty")
    online = np.asarray([float(row["online_um"]) for row in observations], dtype=np.float64)
    offline = np.asarray([float(row["offline_sphere_um"]) for row in observations], dtype=np.float64)
    diffs = online - offline
    bias = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    loa_low = bias - 1.96 * sd
    loa_high = bias + 1.96 * sd
    rmse = float(np.sqrt(np.mean(diffs**2)))
    max_abs_rel = float(np.max(np.abs(diffs) / offline))
    # Volume scales with diameter^3, so multiplying V by (D_phys / D_opt)^3 aligns diameters.
    vol_ratios = (offline / online) ** 3
    recommended_volume_correction = float(np.median(vol_ratios))
    corrected_online = online * (recommended_volume_correction ** (1.0 / 3.0))
    corrected_diffs = corrected_online - offline
    corrected_rmse = float(np.sqrt(np.mean(corrected_diffs**2)))

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in observations:
        grouped[str(row.get("condition_id", "default"))].append(row)
    per_condition: dict[str, dict[str, float | int]] = {}
    for cid, items in sorted(grouped.items()):
        c_on = np.asarray([float(x["online_um"]) for x in items], dtype=np.float64)
        c_off = np.asarray([float(x["offline_sphere_um"]) for x in items], dtype=np.float64)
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
        "bias_um": bias,
        "sd_um": sd,
        "loa_95_um": [float(loa_low), float(loa_high)],
        "rmse_um": rmse,
        "max_abs_relative_error": max_abs_rel,
        "recommended_volume_correction_factor": recommended_volume_correction,
        "post_correction_rmse_um": corrected_rmse,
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
) -> tuple[CalibrationRecord, dict[str, Any]]:
    stats = compute_bland_altman_calibration(observations)
    can_verify = (
        depth_source != "nominal_mask_unverified"
        and stats["n_droplets"] >= 30
        and len(validation_sha256) == 64
    )
    volume_factor = (
        stats["recommended_volume_correction_factor"] if apply_recommended_volume_correction else 1.0
    )
    metrology = PhysicalMetrologyRecord(
        channel_width_um=channel_width_um,
        channel_depth_um=channel_depth_um,
        depth_source=depth_source,
        depth_uncertainty_um=depth_uncertainty_um,
        volume_correction_factor=volume_factor,
        end_correction_widths=end_correction_widths,
        offline_sphere_bias_um=stats["bias_um"],
        offline_sphere_loa_um=(stats["loa_95_um"][0], stats["loa_95_um"][1]),
        offline_sphere_n_droplets=stats["n_droplets"],
        offline_validation_sha256=validation_sha256.lower(),
        physical_scale_verified=can_verify,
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
        "schema": "physical-diameter-calibration-report-v1",
        "hardware_operations": 0,
        "base_calibration_id": base_calibration.calibration_id,
        "physical_scale_verified": v2_record.physical_scale_verified,
        "volume_correction_applied": bool(apply_recommended_volume_correction),
        "bland_altman": stats,
        "validation_source_sha256": validation_sha256.lower(),
    }
    return v2_record, report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build schema-v2 physical calibration from offline free-sphere pairs.")
    parser.add_argument("--base-calibration", required=True, help="Existing schema-v1 calibration JSON.")
    parser.add_argument("--pairs", required=True, help="CSV or JSON file with condition_id, online_um, offline_sphere_um.")
    parser.add_argument("--channel-width-um", type=float, required=True)
    parser.add_argument("--channel-depth-um", type=float, required=True)
    parser.add_argument("--depth-source", required=True, help="profilometer|confocal|sem_cross_section|offline_sphere_fit|nominal_mask_unverified")
    parser.add_argument("--depth-uncertainty-um", type=float, default=1.0)
    parser.add_argument("--end-correction-widths", type=float, default=1.0 / 3.0)
    parser.add_argument("--apply-volume-correction", action="store_true")
    parser.add_argument("--output-calibration", required=True, help="Destination path for schema-v2 calibration JSON.")
    parser.add_argument("--output-report", required=True, help="Destination path for Bland-Altman report JSON.")
    args = parser.parse_args(argv)

    base = load_calibration(args.base_calibration)
    observations = load_paired_diameter_observations(args.pairs)
    digest = file_sha256(args.pairs)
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
