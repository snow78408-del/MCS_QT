from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from backend.campaign.live_gateway import LiveOrchestratorGateway, MockTSPumpPlant
from backend.campaign.models import FlowPair
from backend.campaign.tier1_control import HistoricalPrior, PriorGuidedRestartMPCController
from backend.campaign.tier1_runtime import ReferenceSchedule, run_tier1_campaign
from backend.campaign.tier1_supervision import Tier1LivePreflight, Tier1Metrology
from backend.campaign.decoupled_controller import TargetAuthority
from backend.pid_control.restart_response import RestartResidualModel
from tools import analyze_batch1_paired_metrology as batch
from tools import batch1_metrology_observation as observation
from tools.batch1_metrology_observation import fit_mixture
from tools.batch1_metrology_report import write_calibration_archive
from tools.offline_sprint_io import digest, json_sha256, read, seal


@pytest.mark.parametrize("fraction", [0., .42])
def test_volume_conserving_mixture_recovers_monomer(fraction):
    rng = np.random.default_rng(1207)
    monomer = rng.normal(58., 1.3, round(1500 * (1 - fraction)))
    dimer = rng.normal(58., 1.3, round(1500 * fraction)) * np.cbrt(2)
    fit = fit_mixture(np.r_[monomer, dimer])
    assert fit["monomer_supported"]
    assert fit["d1_um"] == pytest.approx(58., abs=.2)
    assert fit["d2_theory_um"] == pytest.approx(fit["d1_um"] * np.cbrt(2))
    assert fit["coalesced_fraction"] == pytest.approx(fraction, abs=.025)


def test_minority_harmonic_cannot_silently_become_monomer():
    rng = np.random.default_rng(5)
    values = np.r_[rng.normal(43.5, .7, 10), rng.normal(54.81, 1.0, 600), rng.normal(62.74, 1.4, 340)]
    fit = fit_mixture(values)
    assert fit["unconstrained_optimum"]["weights"][0] < .15
    assert fit["monomer_supported"] and fit["d1_um"] > 51


def _archive(tmp_path, *, accepted=False):
    path = tmp_path / "calibration.json"
    data = dict(schema_version=1, acceptance_status="accepted" if accepted else "pending_architect_review",
                physical_diameter_validated=accepted, scale_um_per_px=1.6246665,
                applicability=dict(exposure_us=80, channel_um=[50, 50], q2_ul_min=20, q1_range=[30, 70]),
                recommended_model=dict(name="M2_joint_blur_film", c_film=.75, kappa=1.10))
    path.write_text(json.dumps(data), encoding="utf-8")
    return path, data


def test_archive_cannot_promote_a_pending_model(tmp_path):
    path, data = _archive(tmp_path)
    with pytest.raises(ValueError, match="awaiting"):
        Tier1Metrology.from_calibration_file(path)
    m = Tier1Metrology.from_calibration_file(path, allow_unaccepted=True)
    assert Tier1Metrology().physical_diameter_validated is False
    assert m.physical_diameter_validated is False
    with pytest.raises(ValueError, match="outside"):
        m.diameter_um(105., FlowPair(72., 20.))
    data["physical_diameter_validated"] = True
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Inconsistent"):
        Tier1Metrology.from_calibration_file(path, allow_unaccepted=True)


@pytest.mark.parametrize("accepted", [False, True])
def test_m1_archive_uses_fixed_average_velocity(tmp_path, accepted):
    path, data = _archive(tmp_path, accepted=accepted)
    data["recommended_model"] = dict(name="M1_mean_velocity", c_film=.788, kappa=1.)
    path.write_text(json.dumps(data), encoding="utf-8")
    if not accepted:
        with pytest.raises(ValueError, match="awaiting"):
            Tier1Metrology.from_calibration_file(path)
    metrology = Tier1Metrology.from_calibration_file(path, allow_unaccepted=not accepted)
    assert metrology.slip_ratio_kappa == 1.
    assert metrology.volume_correction_factor == .788
    assert metrology.physical_diameter_validated is accepted
    data["recommended_model"]["kappa"] = 1.10
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        Tier1Metrology.from_calibration_file(path, allow_unaccepted=True)


@pytest.mark.parametrize(("section", "field", "value"), [
    ("applicability", "exposure_us", 20), ("applicability", "channel_um", [50, 430]),
    ("applicability", "q1_range", [20, 70]), ("recommended_model", "c_film", .4),
    ("recommended_model", "kappa", float("nan")), ("recommended_model", "kappa", True),
    ("recommended_model", "name", "M3_measured_width"),
])
def test_out_of_scope_calibration_fails_closed(tmp_path, section, field, value):
    path, data = _archive(tmp_path, accepted=True)
    data[section][field] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        Tier1Metrology.from_calibration_file(path)


def test_lightweight_candidate_seal_binds_manifest_and_archive(tmp_path):
    model = "M2_joint_blur_film"
    report = dict(scale_um_per_px=1.6246665, scale_uncertainty_um_per_px=.00286,
                  main={model: dict(parameters=dict(c_film=.95, kappa=1.22),
                                    train=["30", "50", "70"], test=["40"], training_mae_um=.04,
                                    by_case={"40": dict(absolute_um=3.08, relative_percent=5.2,
                                                       volume_relative_percent=16.4)})})
    write_calibration_archive(tmp_path, report, model)
    path = tmp_path / "calibrated_metrology_v1.json"
    draft = read(path)
    assert draft["manifest_sha256"] is None
    assert not Tier1Metrology.from_calibration_file(path, allow_unaccepted=True).physical_diameter_validated
    inputs = {f"raw_{i:05}.png": "a" * 64 for i in range(1000)}
    evidence = tmp_path / "other_output.json"
    evidence.write_text("{}", encoding="utf-8")
    sha = seal(tmp_path, code=[], inputs=inputs, linked_archive=path)
    manifest_path = tmp_path / "manifest.json"
    manifest = read(manifest_path)
    candidate = read(path)
    assert manifest["inputs"] == inputs and manifest["outputs"][evidence.name] == digest(evidence)
    assert candidate.pop("manifest_sha256") == digest(manifest_path) == sha
    assert set(candidate).isdisjoint({"source_sha256", "error_by_model"})
    assert path.stat().st_size < 2048
    assert manifest["manifest_linked_outputs"][path.name]["canonical_sha256_without_manifest_sha256"] == json_sha256(candidate)
    assert not Tier1Metrology.from_calibration_file(path, allow_unaccepted=True).physical_diameter_validated
    with pytest.raises(FileExistsError):
        seal(tmp_path, code=[], inputs=inputs, linked_archive=path)
    manifest_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest hash mismatch"):
        Tier1Metrology.from_calibration_file(path, allow_unaccepted=True)


@pytest.mark.parametrize(("start", "bounds", "sample_count"), [
    (None, [100., 180.], 4), (120., [120., 180.], 2),
])
def test_70_observation_steady_window_keeps_washout_denominator(monkeypatch, tmp_path, start, bounds, sample_count):
    frames = [
        dict(elapsed_s=t, circles=[dict(radius=17., x=90., status="accepted")], side_split_x=100.)
        for t in (60., 98., 100., 110., 120., 179., 180.)
    ]
    monkeypatch.setattr(observation, "steady_samples", lambda *a: frames)
    cache = dict(roi_polygon=[[0, 0], [200, 0], [200, 200], [0, 200]],
                 geometry={"straight_wall_span_px": 265.}, frame_candidates=frames)
    result = observation.analyze_observation(tmp_path, tmp_path, 70, 1.62, cached=cache, steady_start_s=start)
    assert result["steady_interval_s"] == bounds
    assert result["steady"]["frames"] == sample_count
    assert result["washout_30s"][2]["all"]["frames"] == 1
    assert len(result["frame_candidates"]) == len(frames)


def test_batch_cli_rejects_a_sealed_analysis_before_writing(monkeypatch, tmp_path):
    output = tmp_path / "sealed"
    output.mkdir()
    manifest = output / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(batch, "ANALYSIS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["batch", "observation", "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        batch.main()
    assert error.value.code == 2
    assert list(output.iterdir()) == [manifest]


class MockOrchestrator:
    def __init__(self):
        self.pump = MockTSPumpPlant(initial_flow=FlowPair(50., 20.))
        self.stop_calls = 0
        self.force = None
        self.bound = True

    def get_snapshot(self):
        t = self.pump.clock_s
        f = int(t * 1000) + 1
        fault = self.force or ("occluded" if 20 <= t < 30 else
                               "filament" if 30 <= t < 40 else "wall" if 40 <= t < 50 else "none")
        regime = {"occluded": "occluded", "filament": "unbroken_filament"}.get(fault, "complete_droplet")
        status = SimpleNamespace(connected=True, comm_established=True, running=not self.pump.stopped,
                                 q1_actual=self.pump.current_flow.q1_ul_min, q2_actual=20.)
        rec = SimpleNamespace(frame_id=f, session_id="mock", run_generation=1, capture_monotonic=t,
                              processing_completed_monotonic=t + .014, measurement_sample_start=None,
                              avg_diameter=1234., measurement_quality_valid=True,
                              generation_measurement=dict(
                                  valid=True, frame=dict(frame_id=f if self.bound else f - 1,
                                                         capture_monotonic=t, hardware_frame_id=f + 11),
                                  plug_lengths_px=[65., 300.], complete_plug_flags=[True, False],
                                  exposure_us=80.,
                                  length_coordinates="source_pixels",
                                  wall_status="geometry_offset_unresolved" if fault == "wall" else "centered",
                                  special_case_gate=dict(regime_label=regime, static_artifact=False,
                                                         phase_sufficient=True, upstream_ribbons=[], category_counts={},
                                                         source_sha256="a" * 64,
                                                         optical_fault=fault == "occluded")))
        return SimpleNamespace(pump_state=status, recognition=rec, error=None, message="",
                               safety={"stop_verified": self.pump.stopped})

    def stop(self):
        self.stop_calls += 1
        self.pump.verify_stop()

    def execute(self, q1, q2, *, kind):
        tx = self.pump.apply_flow(FlowPair(q1, q2), kind=kind)
        return dict(tx.to_dict(), readback=tx.readback.as_tuple())


def _gateway(mock, m, *, authorized=True):
    return LiveOrchestratorGateway(mock, initial_oil_ul=1000., initial_water_ul=1000.,
                                  flow_executor=mock.execute, tier1_metrology=m, poll_interval_s=1.,
                                  clock_fn=lambda: mock.pump.clock_s, sleep_fn=mock.pump.advance_time,
                                  tier1_live_preflight=Tier1LivePreflight(*([authorized] * 5)))


def _controller(m):
    grid = (FlowPair(40., 20.), FlowPair(50., 20.), FlowPair(60., 20.))
    authority = TargetAuthority((52., 65.), tuple((flow, (52., 65.)) for flow in grid))
    prior = HistoricalPrior(-16., 2., (.9,) * 3, (62., 56., 52.),
                             slope_unit="diameter_um_per_log_flow_ratio")
    return PriorGuidedRestartMPCController(grid_flows=grid, authority=authority, prior=prior,
                                          restart_model=RestartResidualModel(2., 12.), metrology=m)


def test_live_gateway_uses_same_frame_raw_lengths_and_guards(tmp_path):
    path, _ = _archive(tmp_path, accepted=True)
    m = Tier1Metrology.from_calibration_file(path)
    mock = MockOrchestrator()
    gateway = _gateway(mock, m)
    for fault, regime, wall in (("none", "complete_droplet", "centered"), ("occluded", "occluded", "centered"),
                                ("filament", "unbroken_filament", "centered"),
                                ("wall", "undetermined", "geometry_offset_unresolved")):
        mock.force = fault
        window = gateway.observe_window()
        assert window.regime_label == regime and window.metrology["wall_status"] == wall
        assert window.filament_frame_fraction == int(fault == "filament")
        assert all(x == pytest.approx(14.) for x in window.latency_ms["capture_to_recognition_ms"])
        assert window.latency_ms["window_aggregate_ms"] > 0.
        if fault == "none":
            assert window.is_valid()
            assert window.median_um == pytest.approx(m.diameter_um(65 * m.scale_um_per_px, FlowPair(50., 20.)))
        else:
            assert window.center_um is None
    mock.force, mock.bound = "none", False
    assert gateway.observe_window().valid_frames == 0
    assert gateway.verify_stop()["verified"]
    assert gateway.remaining_volume_ul()[0] < 1000


def test_mock_live_campaign_preflight_rejection_occlusion_and_verified_stop(tmp_path):
    path, _ = _archive(tmp_path, accepted=True)
    m = Tier1Metrology.from_calibration_file(path)
    mock = MockOrchestrator()
    schedule = ReferenceSchedule(((0., 56.), (40., 90.), (50., 60.)))
    with pytest.raises(ValueError, match="preflight"):
        run_tier1_campaign(_gateway(mock, m, authorized=False), _controller(m), schedule,
                           chip_id="mock", mode="live", windows=8)
    result = run_tier1_campaign(_gateway(mock, m), _controller(m), schedule, chip_id="mock", mode="live", windows=8)
    assert result["completed_windows"] == 8 and result["status"] == "completed"
    assert result["stop"]["verified"] and mock.stop_calls == 1
    assert any(row["target_status"] == "out_of_domain_rejected" for row in result["trace"])
    assert "occluded" in {row["window"]["regime_label"] for row in result["trace"]}
    assert all("controller_solve_ms" in row["latency_ms"] for row in result["trace"])
    assert any(len(row["latency_ms"].get("transaction_ms", {})) == 5 for row in result["trace"])


def test_live_setup_failure_still_verifies_stop(tmp_path):
    path, _ = _archive(tmp_path, accepted=True)
    m = Tier1Metrology.from_calibration_file(path)
    mock = MockOrchestrator()
    mock.pump.stopped = True
    with pytest.raises(RuntimeError, match="readback"):
        run_tier1_campaign(_gateway(mock, m), _controller(m), ReferenceSchedule(((0., 56.),)),
                           chip_id="mock", mode="live", windows=1)
    assert mock.stop_calls == 1
