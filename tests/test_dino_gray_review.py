from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import numpy as np

from backend.vision.dino_gray_review import DinoGrayReviewer, SCHEMA
from backend.vision import per_chip_anomaly_dino as route
from backend.vision.route1_recognition import Route1RecognitionSession


def test_trained_head_separates_neck_and_crop_veto(tmp_path) -> None:
    path = tmp_path / "gray_head.npz"
    np.savez(
        path, neck_coef=[4, 0], body_coef=[0, 0, -5, 0], intercepts=[0, 2],
        metadata=json.dumps(dict(
            schema=SCHEMA, backbone_sha256="checked", encoder_image_size=112, production_authorized=False,
            thresholds={"connected": 0.65, "roi_truncated": 0.65},
        )),
    )
    head = DinoGrayReviewer(path, backbone_sha256="checked", image_size=112)
    opinions = head.predict(np.ones((3, 2)), np.array([[1, 0], [-1, 0], [-1, 0]]),
                            (21, 200), [[50, 80], [1, 25], [65, 90]])
    local = SimpleNamespace(neck_anomalous=False, body_anomalous=True)
    assert [head.decide(local, opinion) for opinion in opinions] == [
        ["learned_connected"], ["learned_roi_truncated"], [],
    ]
    assert head.decide(SimpleNamespace(neck_anomalous=True), opinions[-1]) == ["local_neck_anomaly"]

    corroborated = DinoGrayReviewer(path, backbone_sha256="checked", image_size=112, corroborate=True)
    assert corroborated.decide(local, opinions[0], decision={"clear_upstream_oil_gap": True}) == []
    assert corroborated.decide(local, opinions[0], decision={"clear_upstream_oil_gap": False}) == [
        "learned_connected",
    ]
    assert corroborated.decide(local, opinions[1], edge_only=True) == ["learned_roi_truncated"]
    assert corroborated.needs_edge_review(
        {"category": "clean_intact_droplet", "interval": [10, 48]}, (21, 200),
    )
    assert not corroborated.needs_edge_review(
        {"category": "clean_intact_droplet", "interval": [11, 48]}, (21, 200),
    )
    unusual = SimpleNamespace(body_anomalous=True, neck_anomalous=True)
    context = {"clear_upstream_oil_gap": True, "isolated_neck_disagreement": True}
    assert corroborated.decide(unusual, opinions[-1], decision=context) == []
    assert "local_neck_anomaly" in corroborated.decide(unusual, opinions[0], decision=context)
    assert "learned_connected" in corroborated.decide(
        local, opinions[0], decision={"clear_upstream_oil_gap": True, "ribbon_conflict": True},
    )
    assert corroborated.decide(
        unusual, opinions[-1], edge_only=True, decision={"check_local_edge_anomaly": True},
    ) == ["local_edge_body_and_neck_anomaly"]

def test_trained_route_and_local_bank_share_encoder(monkeypatch) -> None:
    decisions = [
        dict(interval=[10, 30], category="unbroken_filament", invoke_deep_reviewer=True,
             hard_filament_evidence=True),
        dict(interval=[45, 70], category="gray_zone_disputed", invoke_deep_reviewer=True,
             hard_filament_evidence=False),
    ]
    monkeypatch.setattr(route, "evaluate_special_case_gate", lambda *a, **k: dict(
        decisions=decisions, frame_phase_evidence={}, unclosed_ribbons=[], empty_channel_bright_core_baseline=0,
        clean_bypass_count=0, bootstrap_eligible_count=0,
    ))
    calls = []

    class Encoder:
        def encode_many(self, images):
            calls.append(len(images))
            return np.ones((len(images), 2))

    class Reviewer:
        def predict(self, body, neck, shape, intervals):
            assert body.shape == neck.shape == (1, 2)
            return [dict(connected=0., roi_truncated=0.)]

        def decide(self, local, learned):
            return []

    image = np.zeros((26, 120), np.uint8)
    encoder = Encoder()
    bank = route.PerChipAnomalyDinoBank(chip_id="fixed")
    bank.fit_from_clean_samples(encoder, [(image, (40, 60))] * 5)
    calls.clear()
    scored = route.route1_review_frame(image, [], dino_bank=bank, dino_encoder=encoder,
                                       dino_gray_reviewer=Reviewer())
    assert calls == [2]
    assert scored["size_feedback_eligible_intervals"] == [[45, 70]]
    assert scored["records"][0]["dino_gray_review"] is None
    assert scored["records"][1]["dino_gray_review"]["held_reasons"] == []


def test_ordered_optical_session_resets_temporal_history_on_gap(monkeypatch) -> None:
    from backend.vision import route1_recognition as online

    monkeypatch.setattr(online, "route1_review_frame", lambda gray, candidates, **kw: {
        "size_feedback_eligible_intervals": [c["interval"] for c in candidates],
        "dino_wakeup_count": 0,
        "records": [],
    })
    detector = SimpleNamespace(
        metadata={"flow_direction": "left_to_right", "optical_error_model": {}},
        parameters={"confidence": 0.75, "variant": "raw"},
        _review_lock=threading.RLock(), _validate_prepared=lambda *a: None,
        reset_feedback=lambda **kw: None,
        classifier=SimpleNamespace(encoder=object()),
    )
    bank = SimpleNamespace(flow_direction="left_to_right", is_ready=True, bank_size=8, chip_id="test")
    session = Route1RecognitionSession(detector, bank, object(), native_shape=(26, 120), optics=None)
    assert "optical_error_model" not in session.metadata
    gray = np.zeros((26, 120), np.uint8)
    prepared = dict(
        native_shape=list(gray.shape), matrix=[[1.0]], normalized_cnn_probability=np.zeros(gray.shape[1]),
        candidates=[dict(interval=[35, 59], origins=[["yolo", "raw"]], yolo_confidence=.9)],
        ignored_ranges=[], model_calls={"yolo": 1, "cnn": 1},
    )
    for frame in range(4):
        result = session.review_ordered(gray, prepared, capture_id="A", frame_number=frame)
    assert result["temporal_guard"]["rejected_stationary_intervals"] == [[35, 59]]
    assert not result["intervals"]
    after_gap = session.review_ordered(gray, prepared, capture_id="A", frame_number=6)
    assert after_gap["temporal_guard"]["buffer_depth"] == 1
    assert after_gap["intervals"] == [[35, 59]]
    session.reset_feedback(keep_parameters=True)
    assert session.review(gray, prepared)["intervals"] == [[35, 59]]
    session.reset_feedback()
    result = session.review(gray, prepared)
    assert result["frame_status"] == "route1_reference_invalidated"
    assert result["route1_trace"]["size_feedback_eligible_intervals"] == result["intervals"] == []
