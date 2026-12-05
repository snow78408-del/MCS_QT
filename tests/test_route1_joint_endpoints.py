from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from backend.vision.recognition_observation import observation_summary
from backend.vision.route1_endpoint_model import FEATURE_COUNT, OPTICAL_SCHEMA, SCHEMA, JointEndpointRefiner, endpoint_measurement_features
from backend.vision.route1_endpoint_model import PHYSICAL_SCHEMA, bound_length_change
from backend.vision.route1_endpoint_model import (
    SOFT_PHYSICAL_SCHEMA, damp_outward_length_change, physical_endpoint_risk, soft_endpoint_geometry,
)
from backend.vision.route1_recognition import Route1RecognitionSession


def test_joint_features_align_menisci_and_support_missing_phase():
    gray = np.full((33, 101), 160, np.uint8)
    gray[:, 25:76] = 60
    phase = np.zeros(101)
    phase[25:76] = 1
    pair = [[24.5, 75.5]]
    features = endpoint_measurement_features(gray, phase, pair, pair)
    assert features.shape == (1, 2, FEATURE_COUNT)
    np.testing.assert_allclose(features[:, 0], features[:, 1], atol=1e-6)
    without_phase = endpoint_measurement_features(gray, None, pair, pair)
    assert not np.array_equal(features, without_phase)
    assert endpoint_measurement_features(gray, phase, [], []).shape == (0, 2, FEATURE_COUNT)


def test_residual_model_is_bound_to_the_upstream_weights(tmp_path):
    path = tmp_path / "joint.npz"
    metadata = dict(schema=SCHEMA, yolo_sha256="yolo", cnn_sha256="cnn", maximum_measurable_risk=.2)
    np.savez(path, metadata=json.dumps(metadata), hidden=np.zeros((1, FEATURE_COUNT)), hidden_bias=[0.],
             output=np.zeros((2, 1)), output_bias=[.1, -.2])
    with pytest.raises(ValueError, match="match the frozen YOLO and CNN"):
        JointEndpointRefiner(path, yolo_sha256="other", cnn_sha256="cnn")

    model = JointEndpointRefiner(path, yolo_sha256="yolo", cnn_sha256="cnn")
    pair, risk = model.predict(np.zeros((33, 100), np.uint8), np.zeros(100), [[20., 60.]], [[20., 60.]])
    assert 20 < pair[0, 0] < pair[0, 1] < 60
    assert risk[0] == pytest.approx(1 / (1 + np.exp(.2)))


def test_measurement_keeps_pending_complete_objects_and_cannot_restore_rejected_phase():
    candidates = [dict(interval=pair, proposal_source="cnn") for pair in ([20., 60.], [75., 110.], [130., 160.])]
    rows = [dict(interval=c["interval"], final_size_feedback_eligible=i != 2) for i, c in enumerate(candidates)]
    result = dict(records=rows, size_feedback_eligible_intervals=[[20., 60.], [75., 110.]])
    refiner = SimpleNamespace(maximum_measurable_risk=.2, predict=lambda *args: (
        np.asarray([[22., 58.], [74., 111.]], np.float32), np.asarray([.1, .5])))
    session = SimpleNamespace(endpoint_refiner=refiner)

    Route1RecognitionSession._qualify_measurements(
        session, np.zeros((33, 200), np.uint8), np.zeros(200), dict(ignored_ranges=[]), candidates, result,
    )

    assert result["detected_intervals"] == [[22., 58.], [75., 110.]]
    assert result["size_pending_intervals"] == [[75., 110.]]
    assert result["size_feedback_eligible_intervals"] == [[22., 58.]]
    assert rows[0]["detection_interval"] == [20., 60.]
    assert rows[1]["measurement_status"] == "size_pending"
    assert rows[2]["final_size_feedback_eligible"] is False
    result["intervals"] = result["size_feedback_eligible_intervals"]
    assert [o["size_status"] for o in observation_summary(result)["objects"]] == ["optical_geometry_only", "unavailable"]


def test_optical_risk_and_positions_do_not_use_the_installed_mlp(tmp_path):
    path = tmp_path / "optical.npz"
    meta = dict(schema=OPTICAL_SCHEMA, yolo_sha256="yolo", cnn_sha256="cnn", maximum_measurable_risk=.5,
                quality_mode="optical_calibrated", risk_coefficients=[0., 0., 1., 1., 0., 0., 0., 0., 0.], risk_offset=-1.)
    np.savez(path, metadata=json.dumps(meta), hidden=np.ones((1, FEATURE_COUNT)) * .03, hidden_bias=[0.],
             output=np.array([[1.], [.5]]), output_bias=[.1, -.2])
    model = JointEndpointRefiner(path, yolo_sha256="yolo", cnn_sha256="cnn")
    image, phase = np.zeros((31, 150), np.uint8), np.zeros(150)
    image[:, 35:81] = 125
    phase[35:81] = 1
    raw = [[35., 80.]]
    baseline = model.predict(image, phase, raw, raw)
    biased = model.predict(image, phase, raw, [[24., 95.]])
    np.testing.assert_allclose(baseline[0], biased[0])
    np.testing.assert_allclose(baseline[1], biased[1])
    assert model.predict(np.zeros_like(image), np.zeros_like(phase), raw, raw)[1][0] > baseline[1][0]


def test_physical_gate_is_independent_of_contrast_and_legacy_mlp(tmp_path):
    path = tmp_path / "physical.npz"
    metadata = dict(schema=PHYSICAL_SCHEMA, yolo_sha256="yolo", cnn_sha256="cnn",
                    maximum_measurable_risk=1., quality_mode="physical", residual_base="anchor_phase")
    np.savez(path, metadata=json.dumps(metadata), hidden=np.zeros((1, FEATURE_COUNT)), hidden_bias=[0.],
             output=np.zeros((2, 1)), output_bias=[-.1, 100.])
    model = JointEndpointRefiner(path, yolo_sha256="yolo", cnn_sha256="cnn")
    phase = np.zeros(100)
    phase[30:70] = 1.
    raw = [[29.5, 69.5]]
    for contrast in (5, 120):
        image = np.full((31, 100), 128, np.uint8)
        image[:, 30:70] -= contrast
        proposed, risk = model.predict(image, phase, raw, [[24., 75.]])
        np.testing.assert_allclose(proposed, raw, atol=1e-6)
        assert risk[0] <= 1.
        assert model.predict(np.zeros_like(image), np.zeros(100), raw, raw)[1][0] > 1.


def test_gradient_limits_length_without_discarding_translation():
    raw = np.array([[20., 50.], [70., 100.]])
    proposed = np.array([[19., 53.], [69., 103.]])
    sides = np.array([[0., 1.], [1., 0.]])
    np.testing.assert_allclose(bound_length_change(raw, proposed, sides), [[20.5, 51.5], [71., 101.]])


def test_soft_expansion_preserves_supported_changes_and_translation():
    raw = np.array([[10., 40.], [55., 85.], [100., 130.]])
    proposed = np.array([[9., 45.], [55., 89.], [103., 127.]])
    peaks = np.array([[-2., 5.], [1., -1.], [-2., 3.]])

    result = damp_outward_length_change(raw, proposed, peaks, retention=.4)

    np.testing.assert_allclose(result.mean(axis=1), proposed.mean(axis=1))
    np.testing.assert_allclose(result[[0, 2]], proposed[[0, 2]])
    assert np.ptp(result[1]) == pytest.approx(31.6)


def test_weaker_phase_cap_dampens_expansion_only():
    image = np.zeros((31, 100), dtype=np.uint8)
    phase = np.zeros(100)
    phase[30:70] = .55
    raw = np.array([[29.5, 69.5]])
    weak = endpoint_measurement_features(image, phase, raw, raw)
    image_only = endpoint_measurement_features(image, None, raw, raw)
    peaks = np.zeros_like(raw)
    outward = raw + [-1., 3.]
    damped = soft_endpoint_geometry(raw, outward, peaks, weak, retention=.5)
    optical_only = soft_endpoint_geometry(raw, outward, peaks, image_only, retention=.5)
    assert 40 < np.ptp(damped) < np.ptp(optical_only)
    assert damped.mean() == pytest.approx(outward.mean())
    inward = raw + [1., -2.]
    np.testing.assert_allclose(soft_endpoint_geometry(raw, inward, peaks, weak, retention=.5), inward)


def test_soft_quality_accepts_weak_supported_caps_and_rejects_large_drift(tmp_path):
    path = tmp_path / "soft.npz"
    metadata = dict(schema=SOFT_PHYSICAL_SCHEMA, yolo_sha256="yolo", cnn_sha256="cnn",
                    maximum_measurable_risk=1., quality_mode="physical", residual_base="anchor_phase",
                    outward_retention=.4)
    np.savez(path, metadata=json.dumps(metadata), hidden=np.zeros((1, FEATURE_COUNT)), hidden_bias=[0.],
             output=np.zeros((2, 1)), output_bias=[-.1, 100.])
    model = JointEndpointRefiner(path, yolo_sha256="yolo", cnn_sha256="cnn")
    image = np.zeros((31, 100), dtype=np.uint8)
    phase = np.zeros(100)
    phase[30:50] = .12
    phase[50:70] = .8
    raw = np.array([[29.5, 69.5]])
    measured, risk = model.predict(image, phase, raw, raw)
    assert risk[0] <= 1.
    assert model.predict(image, phase * .5, raw, raw)[1][0] > 1.
    both_weak = np.where(phase > 0, .12, 0.)
    assert model.predict(image, both_weak, raw, raw)[1][0] > 1.
    features = endpoint_measurement_features(image, phase, raw, raw)
    assert physical_endpoint_risk(features, measured, [measured - 15, measured + 15], relaxed=True)[0] > 1.


@pytest.mark.parametrize("pair,masks", [([0., 60.], []), ([18., 67.], [[62., 66.]])])
def test_endpoint_measurement_cannot_cross_truncation_or_mask(pair, masks):
    candidate = dict(interval=[20., 60.], proposal_source="cnn")
    row = dict(interval=candidate["interval"], final_size_feedback_eligible=True)
    result = dict(records=[row])
    refiner = SimpleNamespace(maximum_measurable_risk=.2, predict=lambda *args: (np.array([pair]), [.05]))
    Route1RecognitionSession._qualify_measurements(
        SimpleNamespace(endpoint_refiner=refiner), np.zeros((33, 100), np.uint8), np.ones(100),
        dict(ignored_ranges=masks), [candidate], result,
    )
    assert result["size_pending_intervals"] == [[20., 60.]]
    assert result["size_feedback_eligible_intervals"] == []
