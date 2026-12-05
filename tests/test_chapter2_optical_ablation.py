from dataclasses import replace

import numpy as np

from backend.vision import special_case_gate as gate
from backend.vision.route1_recognition import Route1Optics, route1_proposal_inputs


def test_cnn_adds_a_disjoint_closed_candidate_and_can_be_ablated():
    def row(source, pair, score, thresholds):
        return dict(
            interval=pair, origins=[[source, "raw"]], yolo_confidence=score,
            cnn_thresholds=thresholds, cnn_body_probability=0.8,
        )

    prepared = dict(
        native_shape=(26, 225), matrix=[[1.0]], normalized_cnn_probability=np.full(225, 0.8),
        ignored_ranges=[], candidates=[
            row("yolo", [25, 65], 0.9, []),
            row("cnn", [26, 66], 0.0, [0.5, 0.7]),
            row("cnn", [92, 132], 0.0, [0.5]),
            row("cnn", [94, 130], 0.0, [0.7]),
            row("cnn", [155, 198], 0.0, [0.5]),
        ],
    )
    optics = Route1Optics(refine_endpoints=False)
    rows, probability = route1_proposal_inputs(prepared, "raw", 0.1, optics=optics)
    assert [(r["proposal_source"], r["anchor_interval"]) for r in rows] == [
        ("yolo", [25, 65]), ("cnn", [92, 132]),
    ]
    assert rows[-1]["yolo_confidence"] is None
    assert probability.shape == (225,)
    without_supplements, _ = route1_proposal_inputs(
        prepared, "raw", 0.1, optics=replace(optics, cnn_supplements=False),
    )
    assert [r["interval"] for r in without_supplements] == [[25, 65]]
    without_cnn, probability = route1_proposal_inputs(prepared, "raw", 0.1, optics=replace(optics, cnn=False))
    assert probability is None and "cnn_agreement" not in without_cnn[0]


def test_ribbon_conflict_needs_yolo_closed_body_and_independent_oil_gap(monkeypatch):
    monkeypatch.setattr(gate, "unclosed_axial_ranges", lambda gray: [[0, 100]])
    monkeypatch.setattr(gate, "multiband_phase_evidence", lambda *a, **k: {"sufficient": True})
    monkeypatch.setattr(gate, "_neck_metrics", lambda *a, **k: (0.01, 0.15, -1.0))
    image = np.zeros((26, 180), np.uint8)
    candidate = dict(interval=[40, 88], yolo_confidence=0.9, cnn_body_probability=0.8,
                     cnn_agreement=0.8, proposal_source="yolo")
    rows = [candidate, dict(candidate, proposal_source="cnn")]
    result = gate.evaluate_special_case_gate(image, rows, resolve_ribbon_conflict=True)["decisions"]
    assert "ribbon_conflicting_with_closed_body" in result[0]["triggers"]
    assert result[0]["invoke_deep_reviewer"] and not result[0]["hard_filament_evidence"]
    assert not result[0]["size_feedback_eligible"]
    assert result[1]["hard_filament_evidence"]
    legacy = gate.evaluate_special_case_gate(image, rows)["decisions"]
    assert all(d["hard_filament_evidence"] for d in legacy)
    blocked = gate.evaluate_special_case_gate(
        image, rows[:1], ignored_ranges=[(45, 65)], resolve_ribbon_conflict=True,
    )["decisions"][0]
    assert blocked["category"] == "occlusion_or_low_snr" and not blocked["invoke_deep_reviewer"]


def test_endpoint_refinement_does_not_change_span_when_phase_and_model_disagree():
    prepared = dict(native_shape=(26, 120), matrix=[[1.0]], normalized_cnn_probability=np.full(120, 0.8),
                    ignored_ranges=[], candidates=[
                        dict(interval=[35, 75], origins=[["yolo", "raw"]], yolo_confidence=0.9),
                        dict(interval=[38, 74], origins=[["yolo", "local_mlp"]], yolo_confidence=0.9),
                    ])
    optics = Route1Optics(cnn=False)
    adjusted, _ = route1_proposal_inputs(prepared, "local_mlp", 0.1, optics=optics)
    assert adjusted[0]["interval"] == [35.5, 75.5]
    prepared["ignored_ranges"] = [[75.25, 90.0]]
    bounded, _ = route1_proposal_inputs(prepared, "local_mlp", 0.1, optics=optics)
    assert bounded[0]["interval"] == [35, 75]
