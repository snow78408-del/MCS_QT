from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from backend.campaign.live_gateway import LiveOrchestratorGateway, MockTSPumpPlant
from backend.campaign.models import FlowPair
from backend.campaign.tier1_supervision import FaultTolerantSupervisoryGate, Tier1Metrology
from backend.vision.plug_geometry import (
    confined_oblate_equivalent_sphere_diameter_um,
    confined_oblate_projected_diameter_um,
    confined_oblate_volume_um3,
    confined_pancake_equivalent_sphere_diameter_um,
    confined_pancake_projected_diameter_um,
    confined_pancake_volume_um3,
    motion_blur_compensated_plug_length_um,
)
from backend.vision.special_case_gate import evaluate_special_case_gate
from tools.chip2_pancake_calibration import ARCHIVE, write_recommended_archive
from tools.offline_sprint_io import seal


@pytest.mark.parametrize("height", [45., 48., 50., 52., 55.])
def test_pancake_round_trip_and_crossover(height):
    diameters = [1., height - 1e-8, height, height + 1e-8, height + .5, 60., 95., 200.]
    volumes = [confined_pancake_volume_um3(diameter, height) for diameter in diameters]
    assert all(a < b for a, b in zip(volumes, volumes[1:]))
    assert volumes[2] == pytest.approx(math.pi * height**3 / 6., abs=1e-9)
    assert volumes[1] == pytest.approx(volumes[3], rel=2e-9)
    assert [confined_pancake_projected_diameter_um(value, height) for value in volumes] == pytest.approx(
        diameters, abs=1e-9)
    assert confined_pancake_equivalent_sphere_diameter_um(height, height) == pytest.approx(height)
    oblate_volumes = [confined_oblate_volume_um3(diameter, height) for diameter in diameters]
    assert all(a < b for a, b in zip(oblate_volumes, oblate_volumes[1:]))
    assert oblate_volumes[1] == pytest.approx(oblate_volumes[3], rel=2e-9)
    assert [confined_oblate_projected_diameter_um(value, height) for value in oblate_volumes] == pytest.approx(
        diameters, abs=1e-9)
    assert confined_oblate_equivalent_sphere_diameter_um(height, height) == pytest.approx(height)
    for diameter in diameters[4:]:
        assert confined_oblate_volume_um3(diameter, height) < confined_pancake_volume_um3(diameter, height)
        assert confined_pancake_volume_um3(diameter, height) < math.pi * diameter**3 / 6.
    for diameter, value in zip(diameters[3:], volumes[3:]):
        dimer = confined_pancake_projected_diameter_um(2. * value, height)
        assert math.cbrt(2.) < dimer / diameter < math.sqrt(2.)


@pytest.mark.parametrize("value", [-1., 0., float("nan"), float("inf")])
def test_invalid_pancake_measurements_fail_closed(value):
    with pytest.raises(ValueError):
        confined_pancake_volume_um3(value)
    with pytest.raises(ValueError):
        confined_pancake_projected_diameter_um(value)
    with pytest.raises(ValueError):
        confined_pancake_equivalent_sphere_diameter_um(70., value)


def _payload(**updates):
    return dict(dict(schema_version=2, acceptance_status="pending_architect_review",
                     physical_diameter_validated=False, observation_geometry="confined_pancake_50um",
                     scale_um_per_px=1.6246665, manifest_sha256=None,
                     applicability=dict(exposure_us=80, channel_um=[50, 50], q2_ul_min=20, q1_range=[30, 70]),
                     recommended_model=dict(name="M4_exposure_anchored_offset", c_film=.77, kappa=.55,
                                            endpoint_offset_um=17.)), **updates)


def test_recommended_archive_uses_g1_m2_and_keeps_pending_gate(tmp_path):
    error = dict(signed_um=4.34, relative_percent=7.68, volume_relative_percent=24.87)
    m2 = dict(parameters=dict(kappa=.932450934, c_film=.847869989, endpoint_offset_um=0.),
              by_case={"40_80": error, "1204": error})
    m4 = dict(parameters=dict(kappa=.47676, c_film=1.05, endpoint_offset_um=27.99937), by_case=m2["by_case"])
    g2 = dict(m2, parameters=dict(kappa=.81715, c_film=.72727, endpoint_offset_um=0.))
    write_recommended_archive(tmp_path, dict(scale_um_per_px=1.6246665, geometries={
        "G1": {"models": {"M2_joint_blur_film": m2, "M4_80_40_20": m4}},
        "G2": {"models": {"M2_joint_blur_film": g2}},
    }))
    path = tmp_path / ARCHIVE
    seal(tmp_path, code=[], inputs={}, linked_archive=path)
    with pytest.raises(ValueError, match="awaiting"):
        Tier1Metrology.from_calibration_file(path)
    candidate = Tier1Metrology.from_calibration_file(path, allow_unaccepted=True)
    assert candidate.model_name == "M2_joint_blur_film"
    assert candidate.slip_ratio_kappa == .932450934
    assert candidate.volume_correction_factor == .847869989
    assert candidate.endpoint_offset_um == 0.
    assert candidate.acceptance_status == "pending_architect_review"
    assert candidate.physical_diameter_validated is False


def test_m4_candidate_uses_offset_and_verifies_manifest(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(_payload()))
    with pytest.raises(ValueError, match="awaiting"):
        Tier1Metrology.from_calibration_file(path)
    seal(tmp_path, code=[], inputs={}, linked_archive=path)
    metrology = Tier1Metrology.from_calibration_file(path, allow_unaccepted=True)
    assert not metrology.physical_diameter_validated
    assert not Tier1Metrology().physical_diameter_validated
    assert metrology.diameter_um(110., FlowPair(50., 20.)) < Tier1Metrology(
        volume_correction_factor=.77, slip_ratio_kappa=.55).diameter_um(110., FlowPair(50., 20.))
    baseline = motion_blur_compensated_plug_length_um(110., 70., 50., 50., 80e-6, .55)
    assert motion_blur_compensated_plug_length_um(110., 70., 50., 50., 80e-6, .55, 17.) == pytest.approx(baseline-17.)
    path.with_name("manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest hash mismatch"):
        Tier1Metrology.from_calibration_file(path, allow_unaccepted=True)


@pytest.mark.parametrize(("field", "value"), [
    ("kappa", .24), ("kappa", 1.51), ("endpoint_offset_um", 41.), ("endpoint_offset_um", -11.),
    ("endpoint_offset_um", True), ("endpoint_offset_um", float("inf")), ("c_film", 1.06),
])
def test_m4_rejects_outside_physical_bounds(tmp_path, field, value):
    path = tmp_path / "calibration.json"
    data = _payload()
    data["recommended_model"][field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="outside its supported physical domain"):
        Tier1Metrology.from_calibration_file(path, allow_unaccepted=True)


def test_gateway_suppresses_jet_size_and_supervises_mock_anchor_and_stop(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(_payload()))
    metrology = Tier1Metrology.from_calibration_file(path, allow_unaccepted=True)
    jet, anchor = FlowPair(69.93, 20.), FlowPair(50., 20.)
    pump = MockTSPumpPlant(initial_flow=jet)
    image = np.full((31, 275), 125, dtype=np.uint8)
    image[14:17, 110:] = 73
    checked = evaluate_special_case_gate(image, [{"interval": [100, 227], "yolo_confidence": 1.}])
    assert checked["unclosed_ribbons"]
    assert checked["category_counts"]["unbroken_filament"]

    class RecordedMock:
        def get_snapshot(self):
            now = pump.clock_s
            frame = round(now * 1000) + 1
            return SimpleNamespace(
                pump_state=SimpleNamespace(connected=True, comm_established=True, running=not pump.stopped,
                                           q1_actual=pump.current_flow.q1_ul_min, q2_actual=20.),
                recognition=SimpleNamespace(frame_id=frame, capture_monotonic=now,
                                            processing_completed_monotonic=now, session_id="jet-offline",
                                            run_generation=1, measurement_sample_start=None,
                                            measurement_quality_valid=True, generation_measurement=dict(
                    valid=True, frame=dict(frame_id=frame, capture_monotonic=now, hardware_frame_id=frame),
                    plug_lengths_px=[77.], complete_plug_flags=[True], wall_status="centered", exposure_us=80.,
                    special_case_gate=dict(regime_label="unbroken_filament", optical_fault=False,
                                           phase_sufficient=False, upstream_ribbons=checked["unclosed_ribbons"],
                                           source_sha256="a" * 64,
                                           static_artifact=False, category_counts=checked["category_counts"]))),
                safety={"stop_verified": pump.stopped}, error=None, message="",
            )

        def stop(self):
            pump.verify_stop()

    gateway = LiveOrchestratorGateway(RecordedMock(), initial_oil_ul=1000., initial_water_ul=1000.,
                                      flow_executor=lambda *args, **kwargs: {},
                                      window_duration_s=2., poll_interval_s=.5,
                                      clock_fn=lambda: pump.clock_s, sleep_fn=pump.advance_time,
                                      tier1_metrology=metrology)
    gate = FaultTolerantSupervisoryGate()
    states = []
    for i in range(4):
        window = gateway.observe_window()
        assert window.regime_label == "unbroken_filament"
        assert window.valid_frames == 0
        verdict = gate.evaluate(window, restarting=False, exploring=False, safe_anchor=anchor)
        assert not verdict.allow_measurement
        states.append(verdict.state)
        if i == 1:
            assert verdict.fallback == anchor
            assert pump.apply_flow(anchor, kind="feedback_correction").readback.matches(anchor)
    assert states == ["filament_confirmation_hold", "filament_safe_anchor_probe",
                      "filament_confirmation_hold", "safe_stop_required"]
    assert gateway.verify_stop()["verified"]
