from __future__ import annotations

from tools.benchmark_chapter2_recognition import endpoint_pairs, score_frame


def test_identical_candidate_labels_survive_gray_filtering() -> None:
    row = dict(references=[[20, 50]], ignored_ranges=[], scoring_excluded_ranges=[[65, 95]],
               chapter2_phase_regions=[[65, 95, "unbroken_filament"]])
    candidate = [[20, 50], [70, 91]]
    before = score_frame(row, 100, candidate, None)
    assert before["score"]["extra"] == 0
    assert before["labels"] == ["complete", "unbroken_filament"]
    assert before["bad"] == 1
    assert not before["clean_length"]
    after = score_frame(row, 100, candidate[:1], None, fixed_labels={(20, 50): "complete"})
    assert after["bad"] == 0
    assert after["clean_length"]


def test_partial_positive_does_not_establish_false_positives_or_frame_feedback() -> None:
    row = dict(references=[[20, 50]], ignored_ranges=[], scoring_excluded_ranges=[], partial_positive=True)
    scored = score_frame(row, 100, [[20, 50], [70, 90]], None)
    assert scored["score"]["matched"] == 1
    assert scored["score"]["extra"] == 0
    assert scored["unknown"] == 1
    assert not scored["frame_reference"]


def test_endpoint_error_keeps_the_original_detection_association() -> None:
    row = dict(references=[[20, 50]], ignored_ranges=[], scoring_excluded_ranges=[])
    scored = score_frame(row, 110, [[10, 80]], None, association_intervals=[[18, 53]])
    assert scored["labels"] == ["complete"]
    assert scored["bad"] == 0
    assert scored["score"]["matches"][0]["prediction"] == [10, 80]
    assert scored["score"]["matches"][0]["endpoint_mae_px"] == 20
    assert not scored["clean_length"]


def test_multi_threshold_endpoint_uses_only_bounded_contours() -> None:
    def cnn(pair, threshold):
        return dict(interval=pair, origins=[["cnn", "raw"]], cnn_thresholds=[threshold])

    anchor = [30, 72]
    prepared = dict(native_shape=[31, 100], ignored_ranges=[], candidates=[
        dict(interval=anchor, origins=[["yolo", "raw"]], yolo_confidence=0.8),
        cnn([18, 70], 0.3), cnn([33, 74], 0.5), cnn([38, 68], 0.7),
    ])
    result = endpoint_pairs(anchor, prepared)
    assert result["supported_thresholds"] == [0.5, 0.7]
    assert result["single"] == [33, 74]
    assert result["multi"] == [35.5, 71]
