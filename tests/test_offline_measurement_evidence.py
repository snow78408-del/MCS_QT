from __future__ import annotations

import numpy as np
import pytest

from backend.vision.measurement_budget import diameter_bounds, sensitivity_budget
from backend.vision.plug_geometry import equivalent_sphere_diameter_px
from backend.vision.temporal_support import associate_intervals, fuse_temporal_candidates
from tools.complete_vision_evidence import weighted_diameters, zero_run


def test_conditional_diameter_enclosure_contains_independent_geometry_samples():
    box = dict(length_px=(40., 60.), scale_um_per_px=(1.5, 1.8), height_um=(49., 51.),
               width_um=(49., 51.), correction=(.95, 1.05))
    lo, hi = diameter_bounds(**box)
    rng = np.random.default_rng(7)
    for _ in range(300):
        length, scale, h, w, correction = [rng.uniform(*v) for v in box.values()]
        d = equivalent_sphere_diameter_px(length*scale, h, w, correction)
        assert lo <= d <= hi


def test_zero_uncertainty_matches_shared_volume_formula_and_does_not_certify_scale():
    b = sensitivity_budget(70., 1.7)
    d = equivalent_sphere_diameter_px(119., 50., 50.)
    assert b["combined_scenario_range_um"] == pytest.approx([d, d])
    assert not b["confidence_interval"] and not b["physical_scale_certified"]
    assert sensitivity_budget(70., 1.7, length_error_px=5.)["combined_scenario_range_um"][1] > d


@pytest.mark.parametrize("kw", [dict(length_error_px=80.), dict(scale_relative_error=-.1),
                                dict(height_error_um=60.), dict(correction_relative_error=1.)])
def test_invalid_uncertainty_is_not_silently_clipped(kw):
    with pytest.raises(ValueError):
        sensitivity_budget(70., 1.7, **kw)


def test_periodic_appearance_without_independent_motion_bound_never_confirms_identity():
    pairs = [(10, 40), (60, 90), (110, 140)]
    result = associate_intervals(pairs, [(15, 45), (65, 95), (115, 145)])
    assert not result["qualified"] and result["matches"] == []


def test_motion_ambiguity_rejects_addition_but_unique_two_sided_support_is_retained():
    a = fuse_temporal_candidates([], [(20, 50)], [(10, 40)], [(30, 60)], width=150, maximum_forward_shift_px=15)
    assert a["temporal_research_additions"] == [(20., 50.)]
    assert not a["control_authorized"] and a["independent_drop_count"] is None
    b = fuse_temporal_candidates([], [(20, 50)], [(10, 40), (15, 45)], [(30, 60)],
                                  width=150, maximum_forward_shift_px=15)
    assert b["temporal_research_additions"] == [] and len(b["pending_additions"]) == 1


def test_unknown_motion_preserves_anchors_and_leaves_new_proposals_pending():
    result = fuse_temporal_candidates([(20, 50)], [(21, 51), (80, 110)], [], [], width=150)
    assert result["conservative_measurements"] == [(20., 50.)]
    assert result["pending_additions"] == [(80., 110.)]
    assert not result["temporal_research_additions"]


def test_distribution_weights_frames_instead_of_number_of_candidates():
    result = weighted_diameters([dict(conditional_diameters_um=[60.]*20), dict(conditional_diameters_um=[80.])])
    assert result["mean_um"] == pytest.approx(70.)
    assert zero_run([False, False, True, False, False, False]) == 3
    assert weighted_diameters([])["mean_um"] is None
