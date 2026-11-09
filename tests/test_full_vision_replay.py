from __future__ import annotations

import numpy as np
import pytest

from tools.full_vision_replay import (
    distinct_triplet, ridge_diagnostic, summarize, support_in_window, time_cells,
)


def test_time_support_does_not_fill_outage_or_unobserved_ends():
    left, right = time_cells([10., 10.05, 100.], duration=300.)
    assert np.sum(right-left) == pytest.approx(.25)
    assert support_in_window(left, right, 20., 90.).sum() == 0
    assert np.all(right[:-1] <= left[1:])


@pytest.mark.parametrize("times", [[1., 1.], [2., 1.], [np.nan], [-1.]])
def test_invalid_clock_rejected(times):
    with pytest.raises(ValueError):
        time_cells(times)


def test_formal_tail_is_retained_without_adding_time_to_300s_window():
    left, right = time_cells([299.97, 300.02, 300.31])
    assert np.sum(right-left) == pytest.approx(.08)
    assert right[-1]-left[-1] == 0.
    assert np.all(right <= 300.)


def test_spatial_repeat_does_not_pool_frames_or_accept_overlap():
    assert distinct_triplet([[1., 5.], [7., 11.]], [60., 60.]) == []
    triples = distinct_triplet([[1., 5.], [7., 11.], [15., 19.]], [61., 60., 62.])
    assert triples[0]["low_um"] == 60.
    assert triples[0]["high_um"] == 62.
    assert distinct_triplet([[1., 5.], [7., 11.], [15., 19.]], [60., 60., 62.01]) == []
    with pytest.raises(ValueError, match="overlaps"):
        distinct_triplet([[1., 5.], [4., 11.], [15., 19.]], [60., 60., 60.])


def test_sampling_bursts_do_not_dominate_size_or_coverage():
    # First half 100Hz vs second half 20Hz, with the same physical duration.
    times = np.r_[np.arange(.005, 150., .01), np.arange(150.025, 300., .05)]
    rows = []
    for t in times:
        pair = [[10., 50.]] if t < 150 else [[10., 90.]]
        rows.append(dict(time_s=float(t), **{m:pair for m in ("rules", "shadow", "conservative", "context", "verified")}))
    result = summarize(rows, 1.)["methods"]["verified"]
    from backend.vision.plug_geometry import equivalent_sphere_diameter_px
    expected = np.mean([equivalent_sphere_diameter_px(x, 50., 50.) for x in (40., 80.)])
    assert result["conditional_mean_um"] == pytest.approx(expected, abs=.002)
    assert result["time_coverage"] == pytest.approx(1.)
    assert result["independent_droplet_count"] is None
    assert result["repeat_low"] is None


def test_missing_candidate_run_is_not_generation_failure():
    rows = [dict(time_s=t, **{m:[] for m in ("rules", "shadow", "conservative", "context", "verified")})
            for t in np.arange(.025, 2., .05)]
    result = summarize(rows, 1.)
    assert result["methods"]["verified"]["missing_candidate_runs_ge_1s"][0] == pytest.approx([0., 2.025])
    assert result["mpc_control_range_um"] is None
    assert result["methods"]["verified"]["physical_generated_count"] is None


def test_candidates_only_in_formal_tail_do_not_make_up_a_mean():
    rows = [dict(time_s=301., **{m:[[10., 50.]] for m in ("rules", "shadow", "conservative", "context", "verified")})]
    result = summarize(rows, 1.)
    assert result["frames_after_300s"] == 1
    assert result["methods"]["verified"]["time_coverage"] == 0.
    assert "conditional_mean_um" not in result["methods"]["verified"]


def test_dark_ridge_translation_width_diagnostic():
    image = np.full((100, 150), 150., dtype=float)
    ys = np.arange(100)[:, None]
    image -= 90*np.exp(-.5*((ys-33)/1.)**2)
    image -= 90*np.exp(-.5*((ys-64)/1.)**2)
    walls = [dict(x1=.1, x2=.9, y1=y, y2=y) for y in (.3, .6)]
    result = ridge_diagnostic(image, walls)
    assert result["status"] == "diagnostic_supported"
    assert result["translation_endpoint_px"] == pytest.approx([3.5, 3.5], abs=.02)
    assert result["width_change_endpoint_px"] == pytest.approx([1., 1.], abs=.02)
    assert result["alignment_changed"] is False
    assert ridge_diagnostic(np.full((100, 150), 150.), walls)["status"] == "unresolved"


def test_batched_predictions_split_at_each_image_and_keep_empty_frames(monkeypatch):
    import tools.full_vision_replay as replay

    class Learned:
        def predict(self, features):
            assert len(features) == 180
            return features[:, 0]

    class Shadow:
        def predict(self, image, pairs):
            return pairs

    class Verifier:
        def assess(self, image, pairs):
            return [dict(interval=p, status="complete_candidate") for p in pairs]

    monkeypatch.setattr(replay, "phase_features", lambda image: image[0, :, None].astype(np.float32)/255)
    monkeypatch.setattr(replay, "detect_rectified_generation_plugs", lambda image, detector:
        (None, dict(selected_intervals=[(20., 50.)] if image.any() else [])))
    first = np.zeros((30, 100), np.uint8); first[:, 20:51] = 255
    second = np.zeros((30, 80), np.uint8)
    rows = replay.infer_batch([first, second], object(), Learned(), Shadow(), Verifier(), .5)
    assert len(rows) == 2
    assert len(rows[0]["verified"]) == 1
    for method in ("rules", "shadow", "conservative", "context", "verified"):
        assert rows[1][method] == []
