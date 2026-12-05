from __future__ import annotations

import numpy as np

from backend.vision import per_chip_anomaly_dino as route


def test_dino_only_encodes_revisable_candidates(monkeypatch) -> None:
    records = [
        dict(interval=[10, 30], category="unbroken_filament", invoke_deep_reviewer=True,
             hard_filament_evidence=True),
        dict(interval=[45, 70], category="gray_zone_disputed", invoke_deep_reviewer=True,
             hard_filament_evidence=False),
        dict(interval=[80, 110], category="clean_intact_droplet", invoke_deep_reviewer=False,
             hard_filament_evidence=False),
    ]
    monkeypatch.setattr(route, "evaluate_special_case_gate", lambda *a, **k: dict(
        decisions=records, frame_phase_evidence={}, unclosed_ribbons=[], empty_channel_bright_core_baseline=0,
        clean_bypass_count=1, bootstrap_eligible_count=1,
    ))

    class Score:
        def to_dict(self):
            return {"is_anomalous": False}

    class Bank:
        is_ready = True
        encoded = []

        def score_candidates(self, encoder, gray, intervals):
            self.encoded.extend(intervals)
            return [Score() for _ in intervals]

    bank = Bank()
    result = route.route1_review_frame(np.zeros((26, 120), np.uint8), [], dino_bank=bank, dino_encoder=object())
    assert bank.encoded == [[45, 70]]
    assert result["dino_wakeup_count"] == 1
    assert result["size_feedback_eligible_intervals"] == [[45, 70], [80, 110]]

    out_of_range = route.route1_review_frame(
        np.zeros((60, 120), np.uint8), [], dino_bank=bank, dino_encoder=object()
    )
    assert bank.encoded == [[45, 70]]
    assert out_of_range["dino_wakeup_count"] == 0
    assert out_of_range["size_feedback_eligible_intervals"] == []
