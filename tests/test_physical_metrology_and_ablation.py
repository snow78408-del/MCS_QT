from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from backend.pid_control.model_library.session_corpus import discover_sessions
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
from backend.vision.yolo_recognition import axial_yolo_image, axial_yolo_input
from tools.calibrate_physical_diameter import (
    build_v2_physical_calibration,
    load_paired_diameter_observations,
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


def _write_pairs_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["condition_id", "sample_id", "online_um", "offline_sphere_um"])
        writer.writeheader()
        writer.writerows(rows)


def test_v1_calibration_remains_backward_compatible_and_rejects_string_bool() -> None:
    record = CalibrationRecord.from_mapping(_base_v1())
    assert record.schema_version == 1
    assert record.physical_scale_verified is False
    assert "physical_metrology" not in record.to_dict()

    with pytest.raises(ValueError, match="JSON boolean"):
        PhysicalMetrologyRecord.from_mapping(
            {
                "channel_width_um": 50.0,
                "channel_depth_um": 50.0,
                "depth_source": "profilometer",
                "depth_uncertainty_um": 0.5,
                "physical_scale_verified": "false",
            }
        )


def test_v2_physical_metrology_rejects_large_bias_duplicates_and_insample_fit(tmp_path: Path) -> None:
    # 1. Duplicate droplet IDs rejected
    dup_csv = tmp_path / "dup.csv"
    _write_pairs_csv(
        dup_csv,
        [{"condition_id": "q50_20", "sample_id": "d1", "online_um": "80.0", "offline_sphere_um": "40.0"}] * 30,
    )
    with pytest.raises(ValueError, match="Duplicate paired droplet"):
        load_paired_diameter_observations(dup_csv)

    # 2. Unique IDs but 40 um bias must NOT be marked verified!
    base = CalibrationRecord.from_mapping(_base_v1())
    bad_rows = [
        {"condition_id": "q50_20", "sample_id": f"d{i}", "online_um": 80.0, "offline_sphere_um": 40.0}
        for i in range(32)
    ]
    v2_bad, rep_bad = build_v2_physical_calibration(
        base,
        bad_rows,
        validation_sha256="c" * 64,
        channel_width_um=50.0,
        channel_depth_um=50.0,
        depth_source="profilometer",
        depth_uncertainty_um=0.4,
    )
    assert v2_bad.physical_scale_verified is False
    assert any("abs_bias_exceeds_limit" in r for r in rep_bad["verification_failure_reasons"])

    # 3. Fitted volume correction without an independent validation set cannot claim verified!
    good_fit_rows = [
        {"condition_id": f"q{40 + (i % 3) * 10}_20", "sample_id": f"f{i}", "online_um": 76.5 + (i % 3), "offline_sphere_um": 75.0 + (i % 3)}
        for i in range(36)
    ]
    v2_insample, rep_insample = build_v2_physical_calibration(
        base,
        good_fit_rows,
        validation_sha256="d" * 64,
        channel_width_um=50.0,
        channel_depth_um=49.5,
        depth_source="profilometer",
        depth_uncertainty_um=0.4,
        apply_recommended_volume_correction=True,
    )
    assert v2_insample.physical_scale_verified is False
    assert "fitted_volume_correction_requires_independent_validation_set" in rep_insample["verification_failure_reasons"]


def test_bland_altman_cli_verifies_with_independent_validation_split(tmp_path: Path) -> None:
    v1_path = tmp_path / "base_v1.json"
    v1_path.write_text(json.dumps(_base_v1()), encoding="utf-8")

    fit_csv = tmp_path / "fit_spheres.csv"
    val_csv = tmp_path / "val_spheres.csv"
    _write_pairs_csv(
        fit_csv,
        [
            {
                "condition_id": f"q{40 + (i % 3) * 10}_20",
                "sample_id": f"fit_{i}",
                "online_um": f"{65.0 + (i % 3) * 10.0 + 1.5 + (i % 5 - 2) * 0.08:.3f}",
                "offline_sphere_um": f"{65.0 + (i % 3) * 10.0:.3f}",
            }
            for i in range(36)
        ],
    )
    _write_pairs_csv(
        val_csv,
        [
            {
                "condition_id": f"q{45 + (i % 3) * 10}_20",
                "sample_id": f"val_{i}",
                "online_um": f"{68.0 + (i % 3) * 10.0 + 1.5 + (i % 5 - 2) * 0.08:.3f}",
                "offline_sphere_um": f"{68.0 + (i % 3) * 10.0:.3f}",
            }
            for i in range(36)
        ],
    )

    out_cal = tmp_path / "cal_v2.json"
    out_rep = tmp_path / "cal_report.json"
    code = calibrate_cli_main(
        [
            "--base-calibration",
            str(v1_path),
            "--pairs",
            str(fit_csv),
            "--validation-pairs",
            str(val_csv),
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
    assert code == 0
    loaded = load_calibration(out_cal)
    assert loaded.schema_version == 2
    assert loaded.physical_scale_verified is True
    report = json.loads(out_rep.read_text(encoding="utf-8"))
    assert report["evaluation_scope"] == "independent_validation_set"
    assert abs(report["evaluation_bland_altman"]["bias_um"]) < 0.25


def test_yolo_preprocess_modes_and_channel_model_view_coordinate_inverse_mapping() -> None:
    rng = np.random.default_rng(7)
    # Use height=35, width=489 so model_view scales width to ~446 (scale != 1.0).
    gray = rng.normal(loc=110.0, scale=4.0, size=(35, 489)).clip(0, 255).astype(np.uint8)
    # Place a moderate-contrast dark plug with known native endpoints [150, 260].
    gray[8:27, 150:261] = 75
    # Add bright specular wall glare (>1.5% of pixels) on top wall border rows 0..2.
    gray[0:3, 20:220] = 255

    leg_img, leg_scale = axial_yolo_input(gray, preprocess_mode="percentile_1_99")
    rob_img, rob_scale = axial_yolo_input(gray, preprocess_mode="robust_interior_iqr")
    cmv_img, cmv_scale = axial_yolo_input(gray, preprocess_mode="channel_model_view")

    assert leg_img.shape == (128, 489, 3) and leg_scale == 1.0
    assert rob_img.shape == (128, 489, 3) and rob_scale == 1.0
    assert cmv_img.shape[0] == 128 and cmv_img.shape[1] != 489 and cmv_scale < 1.0

    # Verify inverse mapping recovers native [150, 260] endpoints within 1.5 px in all 3 modes!
    for img, scale in ((leg_img, leg_scale), (rob_img, rob_scale), (cmv_img, cmv_scale)):
        profile = img[40:88, :, 0].mean(axis=0)
        dark_cols = np.where(profile < np.median(profile) - 25.0)[0]
        left_native = float(dark_cols[0]) / scale
        right_native = float(dark_cols[-1]) / scale
        assert abs(left_native - 150.0) <= 1.5
        assert abs(right_native - 260.0) <= 1.5

    # Verify robust mode improves glare contrast over percentile_1_99.
    leg_c = float(leg_img[40:88, 320:420, 0].mean() - leg_img[40:88, 170:240, 0].mean())
    rob_c = float(rob_img[40:88, 320:420, 0].mean() - rob_img[40:88, 170:240, 0].mean())
    assert rob_c > leg_c


def test_ablation_diagnostics_covariance_and_empty_session_discovery(tmp_path: Path) -> None:
    # Exact peer-audit counterexample: constant auto=78, manual=[74, 78, 82] -> sigma_auto=0, corr=-1!
    var = decompose_window_variance(
        auto_windows_um=[78.0, 78.0, 78.0],
        manual_windows_um=[74.0, 78.0, 82.0],
        target_tolerance_um=0.78,
    )
    assert var["sigma_auto_observed_um"] == pytest.approx(0.0, abs=1e-12)
    assert var["corr_meas_drop"] == pytest.approx(-1.0, abs=1e-9)
    assert var["covariance_warning"] is True
    assert var["sigma_quadrature_independent_um"] == pytest.approx(5.6568542, abs=1e-4)
    # Exact variance identity check: Var(auto) == Var(meas) + Var(drop) + 2*Cov
    reconstructed_var = var["sigma_meas_um"] ** 2 + var["sigma_drop_um"] ** 2 + 2.0 * var["cov_meas_drop_um2"]
    assert reconstructed_var == pytest.approx(var["sigma_auto_observed_um"] ** 2, abs=1e-9)

    # Empty directory session discovery must return [] cleanly (whether rg exists or not).
    empty_dir = tmp_path / "empty_sessions"
    empty_dir.mkdir()
    assert discover_sessions(empty_dir) == []

    # Check endpoint & contamination helpers remain intact.
    ep = signed_endpoint_error_summary([MatchedDropletPair(10, 60, 12, 59, 14, 58)])
    assert ep["paired_improved"] == 1
    cont = frame_feedback_contamination_summary(
        [{"non_complete_candidates": 5, "non_complete_submitted": 0, "complete_candidates": 2, "complete_rejected": 0, "feedback_emitted": True, "feedback_abs_error_um": 0.3}],
        feedback_tolerance_um=0.78,
    )
    assert cont["zero_event_95pct_upper_per_100"] == pytest.approx(60.0)
