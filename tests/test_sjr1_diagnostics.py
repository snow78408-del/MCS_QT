from __future__ import annotations

import math

import numpy as np

from backend.pid_control.model_library.goal_calibration_design import initial_belief
from backend.pid_control.model_library.steady_specialization import SteadyNode
from tools.benchmark_quality_calibration import GRID
from tools.benchmark_target_range import START_FLOW
from tools.diagnose_sjr1_four_arm_replay import (
    FIVE_METHODS,
    SEVEN_METHODS,
    decomposed_range_scores,
    paired_same_state_mpc,
)
from tools.diagnose_sjr1_vision_mechanisms import _iou_1d, _roc_auc, diagnose_endpoint_signed_bias


def test_diagnostic_helpers_and_arm_names() -> None:
    assert _iou_1d([10.0, 20.0], [15.0, 25.0]) == 5.0 / 15.0
    assert _iou_1d([0.0, 5.0], [10.0, 15.0]) == 0.0
    assert _roc_auc([0.9, 0.8], [0.2, 0.1]) == 1.0
    assert _roc_auc([0.1, 0.2], [0.8, 0.9]) == 0.0
    assert _roc_auc([0.5], [0.5]) == 0.5
    assert "shared_quality_only" in FIVE_METHODS
    assert "quality_explore_only" in SEVEN_METHODS
    assert "quality_target_only" in SEVEN_METHODS
    assert "fixed_private" in SEVEN_METHODS
    assert callable(paired_same_state_mpc)
    assert callable(diagnose_endpoint_signed_bias)


def test_decomposed_range_scores_matches_product_and_ranking() -> None:
    grid = tuple(q for q in GRID if q[0] <= 70.5)
    anchor = SteadyNode(
        chip="chip_synth",
        domain="unit_test",
        flow=START_FLOW,
        mean_ratio=2.4,
        standard_error=0.02,
        source_sha256=("a" * 64,),
        quality_scope="synthetic",
    )
    belief = initial_belief(anchor, grid, None)
    quality = np.asarray([0.25, 0.95, 0.85, 0.80, 0.70], dtype=float)
    eligible = [0, 2, 3]
    scores, breakdown = decomposed_range_scores(
        belief=belief,
        known=[(70.0, 72.0)],
        eligible=eligible,
        quality=quality,
        relative_tolerance=0.01,
        grid=grid,
    )
    assert len(scores) == len(eligible) == len(breakdown)
    assert [row["rank"] for row in breakdown] == [1, 2, 3]
    # Ranks are descending by combined_score and combined == gain * prior_quality.
    for row in breakdown:
        assert math.isclose(
            row["combined_score"],
            row["expected_bandwidth_gain_um"] * row["prior_quality"],
            rel_tol=1e-9,
            abs_tol=1e-12,
        )
    assert breakdown[0]["combined_score"] >= breakdown[1]["combined_score"] >= breakdown[2]["combined_score"]
    # Low quality at index 0 (30/20) must drop it behind higher-quality candidates.
    assert breakdown[-1]["flow_oil_ul_min"] == round(float(grid[0][0]), 2)
