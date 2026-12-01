from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from backend.vision.ablation_diagnostics import (
    MatchedDropletPair,
    decompose_window_variance,
    frame_feedback_contamination_summary,
    signed_endpoint_error_summary,
)
from backend.vision.calibration import (
    CalibrationRecord,
    PhysicalMetrologyRecord,
    load_calibration,
)
from backend.vision.yolo_recognition import axial_yolo_image
from tools.calibrate_physical_diameter import (
    build_v2_physical_calibration,
    compute_bland_altman_calibration,
    main as calibrate_cli_main,
)


def _base_v1() -> dict:
    return {
        "schema_version": 1,
        "calibration_id": "cal-2026-12-01",
        "created_at": "2026-12-01T10:00:00+08:00",
        "magnification": "10x",
        "view_id": "chip-01/gen",
        "pixel_to_micron": 1.85,
        "uncertainty_um_per_px": 0.02,
        "calibration_image_sha256": "b" * 64,
        "cross_view_cv_percent": 1.2,
    }


def test_v1_calibration_remains_backward_compatible() -> None:
    record = CalibrationRecord.from_mapping(_base_v1())
    assert record.schema_version == 1
    assert record.physical_scale_verified is False
    assert "physical_metrology" not in record.to_dict()


def test_v2_physical_metrology_rejects_unverified_depth_claiming_verified() -> None:
    with pytest.raises(ValueError, match="nominal_mask_unverified"):
        PhysicalMetrologyRecord(
            channel_width_um=50.0,
            channel_depth_um=50.0,
            depth_source="nominal_mask_unverified",
            depth_uncertainty_um=2.0,
            offline_sphere_bias_um=0.5,
            offline_sphere_loa_um=(-0.2, 1.2),
            offline_sphere_n_droplets=40,
            offline_validation_sha256="c" * 64,
            physical_scale_verified=True,
        )


def test_v2_physical_metrology_requires_minimum_30_offline_spheres() -> None:
    with pytest.raises(ValueError, match="at least 30"):
        PhysicalMetrologyRecord(
            channel_width_um=50.0,
            channel_depth_um=50.0,
            depth_source="profilometer",
            depth_uncertainty_um=0.5,
            offline_sphere_bias_um=0.2,
            offline_sphere_loa_um=(-0.3, 0.7),
            offline_sphere_n_droplets=12,
            offline_validation_sha256="c" * 64,
            physical_scale_verified=True,
        )


def test_bland_altman_cli_builds_signed_v2_calibration(tmp_path: Path) -> None:
    v1_path = tmp_path / "base_v1.json"
    v1_path.write_text(json.dumps(_base_v1()), encoding="utf-8")

    pairs_path = tmp_path / "offline_spheres.csv"
    with pairs_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["condition_id", "online_um", "offline_sphere_um"])
        writer.writeheader()
        for idx in range(36):
            cond = f"q{40 + (idx % 3) * 10}_20"
            true_d = 65.0 + (idx % 3) * 10.0
            # Online reading has ~+1.5 um systematic bias and small scatter
            online_d = true_d + 1.5 + (idx % 5 - 2) * 0.08
            writer.writerow({"condition_id": cond, "online_um": f"{online_d:.3f}", "offline_sphere_um": f"{true_d:.3f}"})

    out_cal = tmp_path / "cal_v2.json"
    out_rep = tmp_path / "cal_report.json"
    exit_code = calibrate_cli_main(
        [
            "--base-calibration",
            str(v1_path),
            "--pairs",
            str(pairs_path),
            "--channel-width-um",
            "50.0",
            "--channel-depth-um",
            "49.2",
            "--depth-source",
            "profilometer",
            "--depth-uncertainty-um",
            "0.4",
            "--apply-volume-correction",
            "--output-calibration",
            str(out_cal),
            "--output-report",
            str(out_rep),
        ]
    )
    assert exit_code == 0
    loaded = load_calibration(out_cal)
    assert loaded.schema_version == 2
    assert loaded.physical_scale_verified is True
    assert loaded.physical_metrology is not None
    assert loaded.physical_metrology.offline_sphere_n_droplets == 36
    assert loaded.physical_metrology.volume_correction_factor < 1.0
    report = json.loads(out_rep.read_text(encoding="utf-8"))
    assert report["hardware_operations"] == 0
    assert report["bland_altman"]["post_correction_rmse_um"] < report["bland_altman"]["rmse_um"]


def test_robust_yolo_preprocessing_resists_wall_glare() -> None:
    rng = np.random.default_rng(7)
    gray = rng.normal(loc=110.0, scale=6.0, size=(30, 200)).clip(0, 255).astype(np.uint8)
    # Dark droplet body in center
    gray[8:22, 70:120] = 65
    # Bright specular glare confined to top wall border (rows 0..2)
    gray[0:2, 10:60] = 255

    legacy = axial_yolo_image(gray, preprocess_mode="percentile_1_99")
    robust = axial_yolo_image(gray, preprocess_mode="robust_interior_iqr")
    aligned = axial_yolo_image(gray, preprocess_mode="channel_model_view")
    assert legacy.shape == (128, 200, 3)
    assert robust.shape == (128, 200, 3)
    assert aligned.shape == (128, 200, 3)
    # Robust mode preserves stronger center-droplet contrast when border glare saturates 255.
    legacy_contrast = float(legacy[40:88, 150:190, 0].mean() - legacy[40:88, 75:115, 0].mean())
    robust_contrast = float(robust[40:88, 150:190, 0].mean() - robust[40:88, 75:115, 0].mean())
    assert robust_contrast > legacy_contrast


def test_ablation_diagnostics_endpoints_contamination_and_variance() -> None:
    pairs = [
        MatchedDropletPair(10, 60, 12, 59, baseline_pred_left_px=14, baseline_pred_right_px=58),
        MatchedDropletPair(20, 70, 22, 69, baseline_pred_left_px=21, baseline_pred_right_px=70),
        MatchedDropletPair(30, 80, 32, 79, baseline_pred_left_px=35, baseline_pred_right_px=78),
    ]
    ep = signed_endpoint_error_summary(pairs)
    assert ep["count"] == 3
    assert ep["left_bias_px"] == pytest.approx(2.0)
    assert ep["right_bias_px"] == pytest.approx(-1.0)
    assert ep["length_bias_px"] == pytest.approx(-3.0)
    assert ep["paired_improved"] == 2
    assert ep["paired_worsened"] == 1

    frames = [
        {
            "non_complete_candidates": 2,
            "non_complete_submitted": 0,
            "complete_candidates": 3,
            "complete_rejected": 0,
            "feedback_emitted": True,
            "feedback_abs_error_um": 0.4,
        },
        {
            "non_complete_candidates": 3,
            "non_complete_submitted": 1,
            "complete_candidates": 2,
            "complete_rejected": 1,
            "feedback_emitted": True,
            "feedback_abs_error_um": 3.2,
        },
    ]
    cont = frame_feedback_contamination_summary(frames, feedback_tolerance_um=0.78)
    assert cont["non_complete_candidates"] == 5
    assert cont["submitted_per_100_non_complete"] == pytest.approx(20.0)
    assert cont["false_candidate_feedback_frames"] == 1
    assert cont["qualified_clean_feedback_rate"] == pytest.approx(0.5)

    var = decompose_window_variance(
        auto_windows_um=[79.1, 79.2, 79.0, 79.15, 79.05, 79.1],
        manual_windows_um=[77.6, 77.65, 77.55, 77.6, 77.58, 77.62],
        target_tolerance_um=0.78,
    )
    assert var["algorithm_bias_um"] == pytest.approx(1.5, abs=0.05)
    assert var["feasible_at_3sigma"] is True
