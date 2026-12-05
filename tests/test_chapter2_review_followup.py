from types import SimpleNamespace
import threading

import numpy as np

from backend.vision.dino_gray_review import DinoGrayReviewer
from backend.vision.per_chip_anomaly_dino import TemporalBackgroundEstimator, route1_dino_context
from backend.vision import route1_recognition
from backend.vision import per_chip_anomaly_dino
from backend.vision.special_case_gate import _longest_oil_run, supplemental_endcap_evidence
from tools.benchmark_chapter2_route1_dino import score_fixed_dino_pool
from tools.chapter2_review_metrics import paired_submissions, strict_metrics


def test_corroboration_rejects_one_column_or_cnn_self_corroboration():
    reviewer = SimpleNamespace(oil_gap_evidence="corroborated")
    decision = dict(upstream_neck_min_cnn_prob=.01, upstream_neck_mean_cnn_prob=.19,
                    upstream_bright_core_snr=-.1, upstream_neck_oil_run_px=1,
                    category="gray_zone_disputed", triggers=["weak_yolo_confidence"])

    def evidence(source):
        return route1_dino_context(decision, {"proposal_source": source}, reviewer,
                                   resolve_conflicts=True, ceiling=.25, channel_span=30)

    assert _longest_oil_run(np.array([.1, .2, .5, .1, .1, .1]), (0, 6), .25) == 3
    assert not evidence("yolo")["clear_upstream_oil_gap"]
    decision["upstream_neck_oil_run_px"] = 9
    assert evidence("yolo")["clear_upstream_oil_gap"]
    assert not evidence("cnn")["clear_upstream_oil_gap"]
    decision["upstream_bright_core_snr"] = 1
    assert not evidence("yolo")["clear_upstream_oil_gap"]


def test_body_anomaly_gate_is_limited_to_weak_or_supplemental_candidates():
    reviewer = object.__new__(DinoGrayReviewer)
    reviewer.corroborate = True
    reviewer.guard_weak_body = True
    reviewer.thresholds = dict(connected=.25, roi_truncated=.9)
    local = SimpleNamespace(body_anomalous=True, neck_anomalous=False)
    score = dict(connected=.2, roi_truncated=.1)
    assert reviewer.decide(local, score, decision={"weak_or_supplemental_candidate": True}) == ["local_body_anomaly"]
    assert not reviewer.decide(local, score, decision={"weak_or_supplemental_candidate": False})


def test_dual_endcaps_override_brightness_only_with_independent_gap_evidence():
    reviewer = SimpleNamespace(oil_gap_evidence="dual_endcaps")
    row = dict(upstream_neck_min_cnn_prob=.01, upstream_neck_mean_cnn_prob=.03,
               upstream_bright_core_snr=2., upstream_neck_oil_run_px=18,
               category="gray_zone_disputed", triggers=["weak_yolo_confidence"])

    def corroborated(source, caps):
        return route1_dino_context(row, {"proposal_source": source}, reviewer, resolve_conflicts=True,
                                   ceiling=.25, channel_span=30, endcaps={"supported": caps})["dual_endcaps_with_oil"]

    assert corroborated("yolo", True)
    assert not corroborated("yolo", False)
    assert not corroborated("cnn", True)
    row["overlaps_unclosed_ribbon"] = True
    assert not corroborated("yolo", True)


def test_rolling_background_expires_when_the_view_resets():
    window = TemporalBackgroundEstimator(window_frames=5, min_frames=3)
    for v in (10, 10, 90):
        window.update(np.full((8, 12), v))
    assert np.all(window.background == 10)
    window.reset()
    assert not window.is_ready and window.background is None


def test_static_foreground_hold_applies_to_yolo_and_cnn(monkeypatch):
    gray = np.full((25, 140), 80, dtype=np.uint8)
    candidates = [dict(interval=[10, 28], proposal_source="yolo"),
                  dict(interval=[33, 51], proposal_source="cnn"),
                  dict(interval=[56, 75], proposal_source="yolo")]
    decisions = [dict(interval=row["interval"], category="clean_intact_droplet", invoke_deep_reviewer=False,
                      foreground_residual_snr=snr) for row, snr in zip(candidates, (1., 1., 8.), strict=True)]
    monkeypatch.setattr(per_chip_anomaly_dino, "evaluate_special_case_gate", lambda *args, **kwargs: dict(
        decisions=decisions, frame_phase_evidence={}, unclosed_ribbons=[], empty_channel_bright_core_baseline=0.,
        clean_bypass_count=3, bootstrap_eligible_count=1,
    ))
    result = per_chip_anomaly_dino.route1_review_frame(gray, candidates, foreground_background_gray=gray)
    assert result["size_feedback_eligible_intervals"] == [[56, 75]]
    assert [row["final_status"] for row in result["records"][:2]] == ["held_insufficient_transient_foreground"] * 2


def test_dino_fixed_pool_includes_weak_caps_and_treats_edges_symmetrically():
    trace = [
        dict(interval=[10, 35], final_size_feedback_eligible=True, dino_invoked=False),
        dict(interval=[50, 75], final_size_feedback_eligible=True, dino_invoked=True,
             supplemental_endcap_corroborated=True),
        dict(interval=[142, 168], final_size_feedback_eligible=False, dino_invoked=True,
             dino_revisable_gray=False, dino_edge_review=True, final_status="held_for_edge_review"),
        dict(interval=[95, 120], final_size_feedback_eligible=False, dino_invoked=False,
             hard_filament_evidence=True),
    ]
    row = dict(references=[[10, 35], [50, 75]], ignored_ranges=[], scoring_excluded_ranges=[])
    arms = score_fixed_dino_pool(row, 175, trace)
    assert arms["physics_hold_gray"]["proposals"] == [[10, 35]]
    assert arms["physics_open_gray"]["proposals"] == [[10, 35], [50, 75]]
    assert arms["physics_chip_dino_and_trained_head"]["proposals"] == [[10, 35], [50, 75]]
    assert arms["physics_hold_gray"]["bad"] == arms["physics_chip_dino_and_trained_head"]["bad"] == 0
    assert arms["physics_open_gray"]["bad"] == 0


def test_supplement_requires_two_supported_endcaps():
    image = np.full((30, 220), 40, dtype=np.uint8)
    image[:, 45:90] = 170
    good, single = supplemental_endcap_evidence(image, [[45, 90], [45, 120]])
    assert good["supported"]
    assert not single["supported"] and single["right_snr"] == 0


def test_ordered_session_uses_preceding_sparse_frames_and_resets_on_new_capture(monkeypatch):
    detector = SimpleNamespace(
        metadata={"flow_direction": "left_to_right"}, parameters={"confidence": .75, "variant": "raw"},
        classifier=SimpleNamespace(encoder=None), _review_lock=threading.RLock(),
        _validate_prepared=lambda *_: None,
    )
    bank = SimpleNamespace(flow_direction="left_to_right", is_ready=True, bank_size=5, chip_id="test")
    session = route1_recognition.Route1RecognitionSession(
        detector, bank, None, optics=route1_recognition.Route1Optics(temporal_background=True),
    )
    monkeypatch.setattr(route1_recognition, "route1_proposal_inputs", lambda *_a, **_kw: ([], None))
    observed = []

    def fake_review(*_args, **kwargs):
        observed.append(kwargs["foreground_background_gray"])
        return dict(records=[], size_feedback_eligible_intervals=[], dino_wakeup_count=0)

    monkeypatch.setattr(route1_recognition, "route1_review_frame", fake_review)
    prepared = {"ignored_ranges": [], "model_calls": {}}
    for idx in range(10, 16):
        gray = np.full((26, 80), idx, dtype=np.uint8)
        session.review_ordered(gray, prepared, capture_id="same", frame_number=idx * 3)
    assert all(b is None for b in observed[:5])
    assert np.all(observed[-1] == 12)
    session.review_ordered(gray, prepared, capture_id="different", frame_number=60)
    assert observed[-1] is None


def test_strict_metrics_detect_lost_drops_and_unresolved_zero_reference_submission():
    match = dict(reference=[4, 44], endpoint_mae_px=0, signed_relative_length_error=0)
    partial = dict(score=dict(reference_count=3, matches=[match]), proposals=[[4, 44]],
                   bad=0, unknown=0, zero_reference_scope=False, length_relative_error=0)
    zero = dict(score=dict(reference_count=0, matches=[]), proposals=[[8, 19]],
                bad=0, unknown=1, zero_reference_scope=False, length_relative_error=None)
    outcome = strict_metrics([(partial, True), (zero, False)])
    assert outcome["strict_clean_frames"] == 0
    assert outcome["measurement_recall"] == 1 / 3
    assert outcome["zero_reference_submitted_frames"] == 1
    assert outcome["fully_scoped_zero_reference_submitted_frames"] == 0
    assert outcome["bad_or_unknown_frames"] == 1
    new = dict(partial, score=dict(reference_count=3, matches=[
        match, dict(match, reference=[54, 94], signed_relative_length_error=.2),
    ]))
    parts = paired_submissions([dict(arms=dict(old=partial, new=new))], "old", "new")
    assert parts["common"]["old"]["matched"] == 1
    assert parts["new_only"]["new"]["within_10pct"] == 0
