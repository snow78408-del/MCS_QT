from __future__ import annotations

import numpy as np
import pytest

from backend.pid_control.historical_adapter import HistoricalResponseAdapter, MeasurementAnchor, flow_features
from backend.vision.plug_geometry import plug_length_px_from_equivalent_diameter
from tools.post_pump_unified_model import flow_basis


def setup_adapter():
    model = dict(
        output_unit="candidate_axial_strip_px",
        quadratic=True,
        coefficients=[-0.4, 0.2, 0.01, 0.02, 0.03],
        tau_s=30.0,
        delay_s=5.0,
    )
    adapter = HistoricalResponseAdapter(model, [[50, 20], [70, 20], [50, 25], [70, 25]], "test")
    anchor = MeasurementAnchor(
        60.0,
        22.0,
        plug_length_px_from_equivalent_diameter(75.0, 50.0, 50.0) / 1.5,
        1.5,
        50.0,
        50.0,
        "test",
        "synthetic",
    )
    return adapter, anchor


def test_features_match_original_historical_model_without_refitting():
    for q in ([50.0, 20.0], [70.0, 25.0]):
        np.testing.assert_allclose(flow_features(q, True), flow_basis(q, True))


def test_exact_physical_conversion_and_inverse_include_end_caps():
    adapter, a = setup_adapter()
    assert a.diameter(a.length_px) == pytest.approx(75.0)
    assert a.length_for_target(75.0) == pytest.approx(a.length_px)
    # Cube-root ratio alone is not the detector's cap-corrected transformation.
    p = adapter.predict(a, [65.0, 22.0])
    assert p["conditional_diameter_um"] != pytest.approx(
        75.0 * (p["predicted_length_px"] / a.length_px) ** (1 / 3), abs=1e-4
    )
    assert not p["control_authorized"]


def test_local_log_diameter_mapping_agrees_with_finite_difference():
    adapter, a = setup_adapter()
    m = adapter.local_mapping(a)
    for axis, key in [(0, "q1_log_diameter_sensitivity"), (1, "q2_log_diameter_sensitivity")]:
        q = np.array([a.q1, a.q2])
        q[axis] *= np.exp(1e-6)
        d = adapter.predict(a, q)["conditional_diameter_um"]
        assert np.log(d / 75.0) / 1e-6 == pytest.approx(m[key], abs=1e-6)
    assert not m["validated_for_mpc"]


def test_delayed_prediction_and_steady_limit():
    adapter, a = setup_adapter()
    assert adapter.predict(a, [65, 22], 5.0)["predicted_length_px"] == pytest.approx(a.length_px)
    assert adapter.predict(a, [65, 22], 10000.0)["predicted_length_px"] == pytest.approx(
        adapter.predict(a, [65, 22])["predicted_length_px"]
    )
    with pytest.raises(ValueError):
        adapter.predict(a, [65, 22], -1.0)


def test_domain_and_joint_support_do_not_silently_extrapolate():
    adapter, a = setup_adapter()
    with pytest.raises(ValueError):
        adapter.predict(a, [80, 22])
    other = MeasurementAnchor(a.q1, a.q2, a.length_px, 1.5, 50.0, 50.0, "another-view", "synthetic")
    with pytest.raises(ValueError, match="domain"):
        adapter.predict(other, [65, 22])
    triangle = HistoricalResponseAdapter(
        dict(output_unit="candidate_axial_strip_px", quadratic=False, coefficients=[1, 1], tau_s=1, delay_s=0),
        [[50, 20], [70, 20], [70, 25]],
        "test",
    )
    assert not triangle.supports([50, 25])  # In the box, outside the hull.


def test_single_input_support_does_not_authorize_second_input():
    model = dict(output_unit="candidate_axial_strip_px", quadratic=False, coefficients=[1, 1], tau_s=1, delay_s=0)
    adapter = HistoricalResponseAdapter(model, [[50, 20], [70, 20]], "test")
    assert adapter.supports([60, 20])
    assert not adapter.supports([60, 21])


def test_workpoint_hint_is_read_only_and_uses_existing_model():
    adapter, a = setup_adapter()
    hint = adapter.suggest_target(a, 74.0)
    assert not hint["execute"] and not hint["control_authorized"]
    assert adapter.supports([hint["q1"], hint["q2"]])
    assert abs(hint["model_residual_um"]) < 0.05


def test_local_mapping_cannot_be_loaded_as_formal_mpc_calibration():
    from backend.pid_control.calibration import PlantCalibrationRecord

    adapter, a = setup_adapter()
    with pytest.raises(ValueError, match="unknown"):
        PlantCalibrationRecord.from_mapping(adapter.local_mapping(a))
    assert not adapter.local_mapping(a)["delay_is_measured_device_response"]


def test_historical_support_matches_current_pump_gap_and_retains_input_hull():
    model = dict(output_unit="candidate_axial_strip_px", quadratic=False, coefficients=[1, 1], tau_s=1, delay_s=0)
    adapter = HistoricalResponseAdapter(model, [[20.0, 20.0], [50.0, 20.0]], "test")
    assert adapter.supports([30.0, 20.0])
    assert adapter.supports([20.2, 20.0])
    assert not adapter.supports([20.1, 20.0])
    assert not adapter.supports([20.0, 20.0])
    assert not adapter.supports([30.0, 21.0])
