from __future__ import annotations

import json

import numpy as np
import pytest

from backend.vision.plug_geometry import motion_blur_compensated_plug_length_um, motion_blur_length_um
from backend.vision.rectified_measurement import check_generation_wall_frames, normalize_generation_wall_frame, precheck_wall_centering
from tools.analyze_motion_blur_metrology import verified_intervals
from tools.benchmark_air_bubble_guard import calibrate_threshold, evaluate, paired_air_candidates, raw_optics
from tools.benchmark_library_size_curve import (
    COMMON_GRID, START_FLOW, TARGET_FLOWS, TransitionReference, oil_ratios, quality_profile, replay,
)
from tools.capture_tier1_live_walls import qualify_and_write_live_walls


def step_scene(top_shift: float, bottom_shift: float, *, reverse=False,
               top_slope: float = 0., bottom_slope: float = 0.,
               top_outlier: float = 0., span: int = 32) -> tuple[list[np.ndarray], list[dict]]:
    h, w = 160, 400
    y, x = np.mgrid[:h, :w]
    top = 42 + top_shift + top_slope * (x - w / 2) + top_outlier * ((130 <= x) & (x <= 176))
    bottom = 42 + span + bottom_shift + bottom_slope * (x - w / 2)
    inside = (np.tanh((y - top) / .8) - np.tanh((y - bottom) / .8)) / 2.
    frames = [160. + (-1. if not reverse else 1.) * 36. * inside + np.sin((x + i) / 24.) for i in range(6)]
    walls = [dict(x1=.03, x2=.97, y1=row / h, y2=row / h) for row in (42, 42 + span)]
    return frames, walls


@pytest.mark.parametrize("shift", [-5.5, -4., 2., 3.25, 5.5])
def test_signed_edge_blocks_at_or_above_limit(shift: float) -> None:
    frames, walls = step_scene(shift, shift)
    result = precheck_wall_centering(frames, walls)
    assert result["wall_evidence_mode"] == "signed_edge_polarity_pair"
    assert result["dy_px"] == pytest.approx(shift, abs=.125)
    assert not result["feedback_allowed"]
    assert result["effective_walls"] == walls
    adjusted = precheck_wall_centering(frames, walls, auto_center=True)
    assert adjusted["feedback_allowed"] == (abs(shift) <= 5)
    if adjusted["feedback_allowed"]:
        assert adjusted["status"] == "auto_centered"
        assert all(r["wall_evidence_mode"] == result["wall_evidence_mode"] for r in adjusted["recheck"])


def test_signed_edge_requires_matching_polarity_and_rigid_span() -> None:
    centered = precheck_wall_centering(*step_scene(.75, .75))
    assert centered["feedback_allowed"] and centered["wall_evidence_mode"] == "signed_edge_polarity_pair"
    assert not precheck_wall_centering(*step_scene(.75, 3.25))["feedback_allowed"]
    assert not precheck_wall_centering(*step_scene(.75, .75, reverse=True))["feedback_allowed"]


@pytest.mark.parametrize(("shift", "status"), [(.75, "centered"), (3.25, "geometry_offset_unresolved")])
def test_shared_live_wall_check_rechecks_polarity_without_admitting_shift(shift: float, status: str) -> None:
    frames, walls = step_scene(shift, shift, reverse=True)
    frames = [normalize_generation_wall_frame(frame) for frame in frames]
    centered = check_generation_wall_frames(frames, walls)
    if status == "centered":
        assert centered["status"] == "centered" and centered["contrast_polarity"] == "reversed"
    else:
        assert not centered["feedback_allowed"]


@pytest.mark.parametrize("shift", [0., 3.25])
def test_capture_extends_measurement_only_after_both_frame_halves_pass(tmp_path, shift):
    frames, walls = step_scene(shift, shift)
    for wall in walls:
        wall.update(x1=.3, x2=.7)
    optical = tmp_path / "scale.json"
    optical.write_text(json.dumps({"pixel_to_micron": 50. / 32.}), encoding="utf-8")
    registered = tmp_path / "registered.json"
    registered.write_text(json.dumps(dict(status="centered", width_check_passed=True, effective_walls=walls)),
                          encoding="utf-8")
    result = qualify_and_write_live_walls(
        [frame.astype(np.uint8) for frame in frames], output_dir=tmp_path, prefix="extended",
        optical_calibration=optical, camera_meta={}, registered_walls_path=registered, measurement_x_range_px=(20, 380),
    )
    payload = json.loads((tmp_path / "extended_walls.json").read_text(encoding="utf-8"))
    assert payload["measurement_x_range_px"] == [20, 380]
    assert payload["effective_walls"][0]["x1"] == .05 and payload["effective_walls"][0]["x2"] == .95
    assert result["qualified"] is (shift == 0.)


def test_signed_edge_robust_fit_excludes_one_top_wall_outlier() -> None:
    frames, walls = step_scene(.25, .25, top_outlier=4.)
    result = precheck_wall_centering(frames, walls)
    assert result["wall_evidence_mode"] == "signed_edge_polarity_pair"
    assert result["status"] == "centered" and result["feedback_allowed"]
    top_peaks = result["wall_peak_diagnostics"]["signed_edge_polarity_pair"][0]["peaks"]
    assert top_peaks[2]["segment_eligible"] and top_peaks[2]["dy_px"] > 3.
    assert result["inlier_segments"] == [[0, 1, 3, 4, 5, 6], list(range(7))]
    assert result["confidence"] == pytest.approx(6 / 7)
    assert result["effective_walls"] == walls


def test_fractional_wall_limit_blocks_translation_smaller_than_two_pixels() -> None:
    frames, walls = step_scene(1.25, 1.25, span=14)
    result = precheck_wall_centering(frames, walls)
    assert result["wall_evidence_mode"] == "signed_edge_polarity_pair"
    assert 0 < result["dy_px"] < 2. and result["dy_fraction"] >= .07
    assert not result["feedback_allowed"]


def test_signed_edge_accepts_small_tilt_and_width_delta() -> None:
    frames, walls = step_scene(-.8, 1.9, top_slope=.010, bottom_slope=.009)
    result = precheck_wall_centering(frames, walls)
    assert result["status"] == "centered" and result["feedback_allowed"]
    assert result["dy_px"] == pytest.approx(.55, abs=.20)
    assert result["delta_span_fraction"] == pytest.approx(2.7 / 32., abs=.008)
    assert result["wall_slope_deltas_px_per_px"] == pytest.approx([.010, .009], abs=.001)
    assert all(r <= .90 for r in result["max_line_residuals_px"])
    assert result["effective_walls"] == walls and result["fitted_walls"] != walls


@pytest.mark.parametrize("offsets,slopes", [
    ((-2.4, 2.4), (0., 0.)),
    ((0., 0.), (.022, .022)),
    ((0., 0.), (.011, -.011)),
])
def test_signed_edge_rejects_excess_width_or_tilt(offsets, slopes) -> None:
    frames, walls = step_scene(*offsets, top_slope=slopes[0], bottom_slope=slopes[1])
    result = precheck_wall_centering(frames, walls, auto_center=True)
    assert not result["feedback_allowed"] and result["effective_walls"] == walls


@pytest.mark.parametrize("offsets,slopes", [
    ((-5.9, -2.4), (0., 0.)),
    ((-4., -4.), (.0135, .0135)),
])
def test_auto_center_requires_tighter_geometry_than_default(offsets, slopes) -> None:
    frames, walls = step_scene(*offsets, top_slope=slopes[0], bottom_slope=slopes[1])
    result = precheck_wall_centering(frames, walls, auto_center=True)
    assert result["wall_evidence_mode"] == "signed_edge_polarity_pair"
    assert result["status"] == "geometry_offset_unresolved" and result["effective_walls"] == walls
    assert "recheck" not in result


def test_coarse_centered_cannot_authorize_missing_local_edges(monkeypatch) -> None:
    import backend.vision.rectified_measurement as measurement

    fake = dict(dy_px=0., separation_relative_delta=0., tilt_delta=0., current_frame_wall_slope_delta=0.,
                current_frame_upper_y_px=42., current_frame_lower_y_px=74.)
    monkeypatch.setattr(measurement, "verify_reused_walls", lambda *args, **options: fake)
    _, walls = step_scene(0, 0)
    result = precheck_wall_centering([np.full((160, 400), 120, np.uint8)] * 6, walls, auto_center=True)
    assert not result["feedback_allowed"] and result["wall_evidence_mode"] is None


def test_motion_blur_units_zero_exposure_and_geometric_limit() -> None:
    travel = motion_blur_length_um(70.51, 50., 50., 80.e-6)
    assert travel == pytest.approx(37.605333333)
    assert motion_blur_length_um(70.51, 50., 50., 80.e-6, 1.1) == pytest.approx(1.1 * travel)
    assert motion_blur_compensated_plug_length_um(110., 70.51, 50., 50.) == 110.
    assert motion_blur_compensated_plug_length_um(110., 70.51, 50., 50., 80.e-6) == pytest.approx(110. - travel)
    with pytest.raises(ValueError, match="one third"):
        motion_blur_compensated_plug_length_um(50. / 3., 70.51, 50., 50.)
    for args in ((-1, 50, 50, .01, 1), (70, 0, 50, .01, 1), (70, 50, 50, -1, 1), (70, 50, 50, .01, np.nan)):
        with pytest.raises(ValueError):
            motion_blur_length_um(*args)


def test_pitch_requires_independent_complete_phase_and_explicit_adjacency() -> None:
    review = dict(review_status="pending", reviewer=None, objects=[], confirmed_adjacent_pairs=[])
    with pytest.raises(ValueError, match="completed phase"):
        verified_intervals(review, 340)
    review.update(review_status="complete", reviewer="visual reviewer",
                  objects=[dict(interval_px=[40., 90.], phase="unbroken_filament")])
    with pytest.raises(ValueError, match="complete independent"):
        verified_intervals(review, 340)
    review.update(objects=[dict(interval_px=v, phase="complete_independent_droplet")
                           for v in ([40., 90.], [123., 175.], [214., 268.])],
                  confirmed_adjacent_pairs=[[1, 2]])
    assert verified_intervals(review, 340)[1] == [(1, 2)]
    review["confirmed_adjacent_pairs"] = [[0, 2]]
    with pytest.raises(ValueError, match="adjacency"):
        verified_intervals(review, 340)


def test_oil_retains_unsuccessful_and_censored_cases() -> None:
    case = replay(dict(chip="missing", attempts=[]), TARGET_FLOWS[0], TransitionReference(()),
                  np.full(len(COMMON_GRID), .5))
    assert not case["hit"] and case["total_case_estimated_oil_ul"] == START_FLOW[0]
    miss = dict(total_case_estimated_oil_ul=25., hit=False, joint_hit=False)
    hit = dict(total_case_estimated_oil_ul=65., hit=True, joint_hit=False)
    group = [[dict(cases=[miss, hit]), dict(cases=[miss, miss])]]
    stats, totals = oil_ratios(group, ["A", "B"], np.array([[0, 0], [0, 1], [1, 1]]), None)
    assert stats["mean_total_estimated_oil_ul"]["value"] == 35.
    per_hit = stats["amortized_oil_per_hit_ul"]
    assert per_hit["value"] == 140.
    assert per_hit["scored_case_denominator_range"] == [4, 4]
    assert per_hit["ratio_divisor_range"] == [1, 1]
    assert per_hit["valid_paired_bootstrap_draws"] == 2
    assert stats["amortized_oil_per_joint_hit_ul"]["value"] is None
    assert totals.shape == (1, 2, 4)


def test_donor_quality_prior_excludes_air_and_retains_the_retest() -> None:
    donor = {"attempts": [{"flow": START_FLOW, "state": "excluded_air"},
                          {"flow": START_FLOW, "state": "usable"}]}
    assert quality_profile([donor])[COMMON_GRID.index(START_FLOW)] == pytest.approx(2 / 3)


def test_air_candidate_union_preserves_original_submissions_and_ties() -> None:
    paired = paired_air_candidates([[10., 40.], [60., 95.]], [[12., 41.], [110., 150.]])
    assert len(paired) == 3
    assert sum(item["old"] is not None for item in paired) == 2
    assert sum(item["route1"] is not None for item in paired) == 2
    assert calibrate_threshold(np.array([0., 1., 2., 2.]), 0.) == 2.
    assert calibrate_threshold(np.array([0., 1., 2., 3.]), .25) == 2.


def test_held_chip_threshold_remains_independent_of_its_droplets() -> None:
    def row(chip, label, score, sha):
        return dict(chip=chip, label=label, source_sha256=sha,
                    features=dict(dark_rim_contrast_dn=score, dark_rim_ratio=score,
                                  center_transmission_ratio=1., rim_gradient_ratio=score))

    rows = [row("A", "air", 5., "0" * 64), row("A", "droplet", 100., "1" * 64),
            row("B", "droplet", 1., "2" * 64), row("C", "droplet", 2., "3" * 64)]
    report = evaluate(rows)["scores"]["rim_gradient_ratio"]["limits"]["0.0"]
    assert report["per_chip"]["A"]["threshold"] == 2.
    assert report["air_threshold_no_chip_overlap"] == 2.
    assert report["air_blocked"] == 1 and report["droplet_crossfit_false_reject"] == 1


def test_air_optics_uses_local_background_and_abstains_when_occluded() -> None:
    image = np.full((32, 185), 120, np.uint8)
    y, x = np.ogrid[:32, :185]
    radius = 10.56
    d = np.hypot(x - np.clip(x, 55 + radius, 120 - radius), y - 15.5)
    image[np.abs(d - radius) < 2.] = 65
    image[(x >= 75) & (x <= 98) & (np.abs(y - 15.5) <= 5)] = 150
    features = raw_optics(image, [55., 120.], [[55., 120.]])
    assert features["oil_background_dn"] == 120.
    assert features["dark_rim_contrast_dn"] == 55.
    assert features["center_transmission_ratio"] == pytest.approx(1.25)
    assert raw_optics(image, [55., 120.], [[0., 184.]]) is None
