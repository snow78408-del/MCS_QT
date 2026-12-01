from __future__ import annotations

from tools.diagnose_sjr1_vision_mechanisms import _iou_1d, _roc_auc
from tools.diagnose_sjr1_four_arm_replay import FIVE_METHODS


def test_diagnostic_helpers_and_arm_names() -> None:
    assert _iou_1d([10.0, 20.0], [15.0, 25.0]) == 5.0 / 15.0
    assert _iou_1d([0.0, 5.0], [10.0, 15.0]) == 0.0
    assert _roc_auc([0.9, 0.8], [0.2, 0.1]) == 1.0
    assert _roc_auc([0.1, 0.2], [0.8, 0.9]) == 0.0
    assert _roc_auc([0.5], [0.5]) == 0.5
    assert "shared_quality_only" in FIVE_METHODS
    assert "fixed_private" in FIVE_METHODS
