from __future__ import annotations

import numpy as np
import pytest

from backend.optimization.interior_workpoint import rank_interior_workpoints
from tools.range_noisy_search_lab import config


def test_selects_interior_of_same_target_band_instead_of_a_boundary_point():
    cfg = config()
    points = [[x, y] for x in range(50, 76, 5) for y in range(15, 26, 5)]
    labels = ["model_supported"] * len(points)
    values = [70.] * len(points)
    result = rank_interior_workpoints(cfg, points, labels, values,
        perturbation_ul_min=(1., 1.), grid_step_ul_min=(5., 5.))
    assert result["selected"]["perturbation_margin"] >= 5
    assert result["selected"]["q2"] == 20
    assert result["selected"]["q1"] not in (50., 75.)
    assert not result["mpc_authorized"] and not result["real_regime_boundary_verified"]


def test_unknown_holes_and_missing_grid_cells_reduce_margin_without_being_filled():
    cfg = config()
    points = [[x, y] for x in range(50, 76, 5) for y in range(15, 26, 5)]
    a = rank_interior_workpoints(cfg, points, ["model_supported"] * len(points), [70.] * len(points),
        perturbation_ul_min=(1., 1.), grid_step_ul_min=(5., 5.))
    removed = [p for p in points if p != [60, 20]]
    b = rank_interior_workpoints(cfg, removed, ["model_supported"] * len(removed), [70.] * len(removed),
        perturbation_ul_min=(1., 1.), grid_step_ul_min=(5., 5.))
    assert b["ranked"][0]["perturbation_margin"] <= a["ranked"][0]["perturbation_margin"]
    assert all([r['q1'], r['q2']] != [60, 20] for r in b["ranked"])


def test_no_support_or_too_large_perturbation_does_not_select_an_unsafe_fallback():
    cfg = config()
    for label, perturbation in (("unresolved", (1., 1.)), ("model_supported", (50., 50.))):
        result = rank_interior_workpoints(cfg, [[60., 20.]], [label], [70.],
            perturbation_ul_min=perturbation, grid_step_ul_min=(5., 5.))
        assert result["selected"] is None


def test_rejects_irregular_duplicate_or_unbounded_grids():
    cfg = config()
    for points, step in (([[60., 20.], [60., 20.]], (5., 5.)),
                         ([[60., 20.], [61., 20.]], (5., 5.)),
                         ([[40., 10.], [100., 25.]], (.0001, .0001))):
        with pytest.raises(ValueError):
            rank_interior_workpoints(cfg, points, ["model_supported"] * len(points), [70.] * len(points),
                perturbation_ul_min=(1., 1.), grid_step_ul_min=step)


def test_fixed_two_phase_ratio_boundary_is_not_relaxed_by_a_model_label():
    result = rank_interior_workpoints(config(), [[40., 25.], [50., 25.]],
        ["model_supported", "model_supported"], [70., 70.],
        perturbation_ul_min=(1., 1.), grid_step_ul_min=(10., 5.))
    assert result["selected"] is None
    assert all(r["q1"] != 40. for r in result["ranked"])
