from __future__ import annotations

import numpy as np
import pytest

from backend.campaign.live_gateway import tier1_frame_diameters
from backend.campaign.models import FlowPair
from backend.campaign.tier1_supervision import Tier1Metrology
from backend.orchestrator.vision_adapter import PipelineVisionService
from backend.vision.camera_profiles import HIKROBOT_CS_DEFAULT_PARAMETERS, HIKROBOT_TIER1_GENERATION_PARAMETERS
from backend.vision.recognition_preprocess import endpoint_reference_weight
from backend.vision.special_case_gate import generation_gate_evidence
from tools.analyze_chip2_pancake_metrology import OUTPUT as CHIP2, capture
from tools.offline_sprint_io import DEFAULT_REGISTRY, read
from tools.tier1_real_adapter_drill import run_drill


def test_micrometer_lock_allows_width_diagnostic_but_no_overwrite():
    adapter = PipelineVisionService(recognition_backend="legacy")
    adapter.configure_detection_scale(0., 1.8)
    adapter.set_calibration_metadata(dict(calibration_id="micrometer", pixel_to_micron=1.624667,
                                          uncertainty_um_per_px=.002859))
    adapter.set_recognition_roi(dict(enabled=True, channel_calibration_enabled=True, wall_lines=[
        dict(x1=.1,x2=.9,y1=.38,y2=.38),dict(x1=.1,x2=.9,y1=.44,y2=.44)]))
    adapter._try_channel_calibration(np.zeros((540,720),np.uint8))
    scale = adapter.generation_measurement_scale()
    assert scale["um_per_px"] == 1.624667
    assert scale["source"] == "calibration_file"
    assert scale["calibration_id"] == "micrometer"
    assert scale["uncertainty_um_per_px"] == .002859
    assert adapter._channel_calibration_status == "diagnostic_only"
    assert adapter._channel_width_px == 32.
    adapter._reset_channel_calibration()
    assert adapter.generation_measurement_scale()["um_per_px"] == 1.624667
    assert HIKROBOT_TIER1_GENERATION_PARAMETERS["exposure"] == 80.
    assert HIKROBOT_TIER1_GENERATION_PARAMETERS["frame_rate"] == 100.
    assert HIKROBOT_CS_DEFAULT_PARAMETERS["exposure"] == 3000.


@pytest.mark.parametrize("q1", [30.,60.])
def test_snapshot_deblur_uses_locked_source_scale_and_current_readback(q1):
    adapter = PipelineVisionService(recognition_backend="legacy")
    pending = Tier1Metrology(scale_um_per_px=1.624666518,volume_correction_factor=.84787,slip_ratio_kappa=.93245)
    flow = FlowPair(q1,20.)
    adapter.set_tier1_metrology(pending,flow_reader=lambda:flow)
    apparent = [71.*1.624667,75.*1.624667]
    payload = dict(valid=True,wall_status="centered",exposure_us=80.,plug_lengths_px=[71.,75.],
                   apparent_plug_lengths_um=apparent,complete_plug_flags=[True,False],
                   scale=dict(source="calibration_file",um_per_px=1.624667),
                   special_case_gate=dict(regime_label="complete_droplet",optical_fault=False,static_artifact=False))
    adapter._publish_deblurred_diameters(payload)
    assert payload["apparent_plug_lengths_um"]==apparent
    assert payload["diameter_metrology_mode"]=="deblurred_tier1_sphere"
    assert payload["deblurred_equivalent_diameters_um"]==pytest.approx([pending.diameter_um(apparent[0],flow)],abs=1e-9)
    assert tier1_frame_diameters(payload,pending,flow)==payload["deblurred_equivalent_diameters_um"]
    assert pending.matches_exposure(None) is False
    assert pending.matches_exposure(40.) is False
    assert pending.matches_exposure(80.) is True


@pytest.mark.parametrize("label", ["assistant optical", "manual approximate"])
def test_approximate_metadata_is_excluded_from_endpoint_regression(label):
    example = dict(annotation_source=label)
    assert endpoint_reference_weight(example) == 0.
    assert endpoint_reference_weight(example,.25) == .25
    assert endpoint_reference_weight(dict(annotation_source="operator exact")) == 1.


def test_occlusion_evidence_comes_from_raw_intensity():
    dark = np.full((31,270),128,np.uint8)
    checked = generation_gate_evidence(dark,source_sha256="a"*64)
    assert checked["optical_fault"] is True
    assert checked["regime_label"] == "occluded"
    assert checked["phase_sufficient"] is False


@pytest.mark.skipif(not (DEFAULT_REGISTRY.is_file() and (CHIP2/"generation_audit.json").is_file()
                         and capture("70_80","generation").is_dir()), reason="Local frozen camera evidence unavailable")
def test_real_vision_adapter_to_live_gateway_with_recorded_frames(tmp_path):
    run_drill(tmp_path)
    folder = tmp_path/"real_adapter_live_bridge_drill"
    normal, optical, jet = [read(folder/f"{name}.json") for name in ("normal","occlusion","jet")]
    assert all(row["gate"]["state"]=="accepted" and not row["window"]["metrology"]["gate_evidence_missing"]
               for row in normal["windows"])
    assert all(row["window"]["median_um"] is not None for row in normal["windows"])
    assert [row["gate"]["state"] for row in optical["windows"]].count("occlusion_hold")==2
    assert optical["windows"][-1]["gate"]["state"]=="accepted"
    assert not any("transaction" in row for row in optical["windows"])
    assert [row["gate"]["state"] for row in jet["windows"]]==[
        "filament_confirmation_hold","filament_safe_anchor_probe","filament_confirmation_hold","safe_stop_required"]
    assert all(row["window"]["valid_frames"]==0 for row in jet["windows"])
    assert jet["windows"][1]["anchor_verified"]
    assert all(case["stop"]["verified"] for case in (normal,optical,jet))
