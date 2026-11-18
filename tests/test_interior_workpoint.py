from __future__ import annotations

import pytest

from backend.optimization.interior_workpoint import rank_interior_workpoints
from tools.range_noisy_search_lab import config


def test_selects_interior_of_same_target_band_instead_of_a_boundary_point():
    cfg = config()
    points = [[x, y] for x in range(50, 76, 5) for y in range(15, 26, 5)]
    labels = ["model_supported"] * len(points)
    values = [70.0] * len(points)
    result = rank_interior_workpoints(
        cfg, points, labels, values, perturbation_ul_min=(1.0, 1.0), grid_step_ul_min=(5.0, 5.0)
    )
    assert result["selected"]["perturbation_margin"] >= 5
    assert result["selected"]["q2"] == 20
    assert result["selected"]["q1"] not in (50.0, 75.0)
    assert not result["mpc_authorized"] and not result["real_regime_boundary_verified"]


def test_unknown_holes_and_missing_grid_cells_reduce_margin_without_being_filled():
    cfg = config()
    points = [[x, y] for x in range(50, 76, 5) for y in range(15, 26, 5)]
    a = rank_interior_workpoints(
        cfg,
        points,
        ["model_supported"] * len(points),
        [70.0] * len(points),
        perturbation_ul_min=(1.0, 1.0),
        grid_step_ul_min=(5.0, 5.0),
    )
    removed = [p for p in points if p != [60, 20]]
    b = rank_interior_workpoints(
        cfg,
        removed,
        ["model_supported"] * len(removed),
        [70.0] * len(removed),
        perturbation_ul_min=(1.0, 1.0),
        grid_step_ul_min=(5.0, 5.0),
    )
    assert b["ranked"][0]["perturbation_margin"] <= a["ranked"][0]["perturbation_margin"]
    assert all([r["q1"], r["q2"]] != [60, 20] for r in b["ranked"])


def test_no_support_or_too_large_perturbation_does_not_select_an_unsafe_fallback():
    cfg = config()
    for label, perturbation in (("unresolved", (1.0, 1.0)), ("model_supported", (50.0, 50.0))):
        result = rank_interior_workpoints(
            cfg, [[60.0, 20.0]], [label], [70.0], perturbation_ul_min=perturbation, grid_step_ul_min=(5.0, 5.0)
        )
        assert result["selected"] is None


def test_rejects_irregular_duplicate_or_unbounded_grids():
    cfg = config()
    for points, step in (
        ([[60.0, 20.0], [60.0, 20.0]], (5.0, 5.0)),
        ([[60.0, 20.0], [61.0, 20.0]], (5.0, 5.0)),
        ([[40.0, 10.0], [100.0, 25.0]], (0.0001, 0.0001)),
    ):
        with pytest.raises(ValueError):
            rank_interior_workpoints(
                cfg,
                points,
                ["model_supported"] * len(points),
                [70.0] * len(points),
                perturbation_ul_min=(1.0, 1.0),
                grid_step_ul_min=step,
            )


def test_current_two_phase_gap_is_enforced_even_for_a_supported_model_label():
    from dataclasses import replace

    cfg = replace(config(), q1_min=20.0)
    result = rank_interior_workpoints(
        cfg,
        [[25.1, 25.0], [30.1, 25.0]],
        ["model_supported", "model_supported"],
        [70.0, 70.0],
        perturbation_ul_min=(1.0, 1.0),
        grid_step_ul_min=(5.0, 5.0),
    )
    assert result["selected"] is None
    assert all(r["q1"] != 25.1 for r in result["ranked"])
    assert any(r["q1"] == 30.1 for r in result["ranked"])


def test_interior_search_includes_the_current_thirty_twenty_region():
    from dataclasses import replace

    cfg = replace(config(), q1_min=25.0)
    points = [[x, y] for x in (25.0, 30.0, 35.0) for y in (15.0, 20.0, 25.0)]
    values = [70.0 if point == [30.0, 20.0] else 70.05 for point in points]
    result = rank_interior_workpoints(
        cfg,
        points,
        ["model_supported"] * len(points),
        values,
        perturbation_ul_min=(1.0, 1.0),
        grid_step_ul_min=(5.0, 5.0),
    )
    assert result["selected"]["q1"] == 30.0 and result["selected"]["q2"] == 20.0
