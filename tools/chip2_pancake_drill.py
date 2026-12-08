"""Run the Tier 1 gateway over saved frames with an in-memory pump."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from backend.campaign.decoupled_controller import TargetAuthority
from backend.campaign.live_gateway import ChronologicalFrameStream, LiveOrchestratorGateway, MockTSPumpPlant
from backend.campaign.models import FlowPair
from backend.campaign.tier1_control import HistoricalPrior, PriorGuidedRestartMPCController
from backend.campaign.tier1_runtime import ReferenceSchedule, run_tier1_campaign
from backend.campaign.tier1_supervision import FaultTolerantSupervisoryGate, Tier1Metrology
from backend.pid_control.restart_response import RestartResidualModel
from backend.vision.default_recognition import load_yolo_bundle
from backend.vision.special_case_gate import evaluate_special_case_gate
from tools.analyze_chip2_pancake_metrology import capture
from tools.batch1_recorded_readiness import RecordedFrameOrchestrator, latency_summary
from tools.chip2_pancake_calibration import ARCHIVE
from tools.offline_sprint_io import DEFAULT_REGISTRY, offline_models, read, write


class Chip2RecordedOrchestrator(RecordedFrameOrchestrator):
    def __init__(self, *args, inject_occlusion=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.inject_occlusion = inject_occlusion

    def _recognize(self, now):
        started = perf_counter()
        frame = self.stream.next_frame(wrap=False)
        decoded = perf_counter()
        raw = frame.gray_rectified
        occlusion = self.inject_occlusion and 30. <= now < 40.
        image = np.full_like(raw, 128) if occlusion else raw
        prepared = self.recognizer.prepare(image)
        result = self.recognizer.review(image, prepared)
        inferred = perf_counter()
        width = image.shape[1]
        native = np.interp(np.arange(width) * prepared["matrix"][0][0],
                           np.arange(len(prepared["normalized_cnn_probability"])),
                           prepared["normalized_cnn_probability"])
        candidates = [row for row in prepared["candidates"] if row["yolo_confidence"] >= .10]
        guard = evaluate_special_case_gate(image, candidates, cnn_prob_native=native)
        phase = guard["frame_phase_evidence"]
        upstream = [ribbon for ribbon in guard["unclosed_ribbons"] if ribbon[1] >= .92 * width]
        intervals = [[a, b] for a, b in result["intervals"] if 2. < a < b < width - 3]
        qualified = bool(intervals and phase["sufficient"] and not upstream and not occlusion)
        regime = ("occluded" if occlusion else "unbroken_filament" if upstream else
                  "complete_droplet" if qualified else "undetermined")
        completed = perf_counter()
        identity = dict(frame_id=frame.seq_index + 1, capture_monotonic=now,
                        hardware_frame_id=frame.hardware_frame_id)
        measurement = dict(valid=bool(intervals), plug_lengths_px=[(b - a) * self.axial_scale for a, b in intervals],
                           complete_plug_flags=[True] * len(intervals), wall_status=frame.geometry_status,
                           exposure_us=self.exposure_us, frame=identity,
                           special_case_gate=dict(source_sha256=frame.source_sha256, regime_label=regime,
                                                  optical_fault=occlusion, static_artifact=False, upstream_ribbons=upstream,
                                                  phase_sufficient=bool(phase["sufficient"]),
                                                  category_counts=guard["category_counts"]))
        self.frames.append(dict(path=str(frame.path), sha256=frame.source_sha256, source_elapsed_relative_s=frame.timestamp_s,
                                mock_clock_s=now, regime=regime, raw_default_intervals=intervals, upstream_ribbons=upstream,
                                category_counts=guard["category_counts"], decode_and_rectify_ms=(decoded-started)*1000.,
                                inference_ms=(inferred-decoded)*1000., optical_gate_ms=(completed-inferred)*1000.))
        return SimpleNamespace(session_id="chip2-recorded", run_generation=1, frame_id=identity["frame_id"],
                               capture_monotonic=now, processing_completed_monotonic=now+completed-started,
                               measurement_sample_start=None, measurement_quality_valid=bool(intervals),
                               generation_measurement=measurement)


def _gateway(key, geometry, metrology, recognizer, pump, *, source_range, period, injection=False,
             separately_qualified_walls=False):
    stream = ChronologicalFrameStream(capture(key, "generation"), phase_filter=("generation",),
                                      phase_elapsed_range_s=source_range, stride=3,
                                      walls=geometry["walls"]["effective_walls"],
                                      expected_span_px_range=(29.5,31.5))
    recorded = Chip2RecordedOrchestrator(stream, pump, recognizer.new_session(),
                                         geometry["axial_source_px_per_view_px"], 80., inject_occlusion=injection)
    gateway = LiveOrchestratorGateway(recorded, initial_oil_ul=1000., initial_water_ul=1000.,
                                      flow_executor=recorded.execute, window_duration_s=period,
                                      poll_interval_s=1., clock_fn=lambda: pump.clock_s, sleep_fn=pump.advance_time,
                                      tier1_metrology=metrology,
                                      wall_status_provider=(lambda: geometry["walls"]["status"])
                                      if separately_qualified_walls else None)
    return recorded, gateway


def optical_audit(generation):
    scores = generation["frames"]
    # Review of full-time strips places the transition in the first 40 s.
    # Use all scheduled samples in the late interval, including unresolved ones.
    truth = [r for r in scores if r["elapsed_s"] >= 40.]
    phase = lambda r: bool(r["gate"]["upstream_ribbons"])
    accepted = lambda r: bool(r["intervals"]["default"]) and not phase(r) and r["gate"]["phase_sufficient"]
    batches = []
    for t in range(0,180,10):
        frames = [r for r in scores if t <= r["elapsed_s"] < t+10]
        batches.append(dict(bounds_s=[t,t+10], samples=len(frames), upstream_ribbons=sum(phase(r) for r in frames),
                            default_candidates=sum(bool(r["intervals"]["default"]) for r in frames),
                            route1_candidates=sum(bool(r["intervals"].get("route1")) for r in frames),
                            surviving_frame_measurements=sum(accepted(r) for r in frames)))
    invalid = sum(accepted(r) for r in truth)
    return dict(samples=len(scores), source_frames=generation["frames_total"], bounds_s=[40,180],
                late_frames=len(truth), upstream_ribbon_positive=sum(phase(r) for r in truth),
                default_nonempty_frames=sum(bool(r["intervals"]["default"]) for r in truth),
                route1_nonempty_frames=sum(bool(r["intervals"].get("route1")) for r in truth),
                surviving_measurement_frames=invalid, surviving_rate_percent=100.*invalid/len(truth),
                early_transition="0–40 s includes complete droplets and attached structures",
                time_windows=batches, ribbon_unresolved=[r["elapsed_s"] for r in truth if not phase(r)])


def _quantiles(frames):
    return {key: dict(n=len(frames), median=float(np.median([r[key] for r in frames])),
                      p95=float(np.quantile([r[key] for r in frames],.95)))
            for key in ("decode_and_rectify_ms", "inference_ms", "optical_gate_ms")}


def run_drill(output):
    folder = output / "recorded_live_readiness_drill_chip2"
    folder.mkdir(exist_ok=True)
    offline_models(output)
    metrology = Tier1Metrology.from_calibration_file(output / ARCHIVE, allow_unaccepted=True)
    recognizer, sources = load_yolo_bundle(Path(read(DEFAULT_REGISTRY)["bundle"]), flow_direction="right_to_left")
    generation = read(output / "generation_audit.json")["chip2"]
    observation = read(output / "observation_audit.json")["chip2"]
    anchor = FlowPair(50.,20.)
    grid = (FlowPair(40.,20.), anchor, FlowPair(59.880239520958085,20.))
    band = (56.,64.)
    controller = PriorGuidedRestartMPCController(
        grid_flows=grid, authority=TargetAuthority(band, tuple((f,band) for f in grid)),
        prior=HistoricalPrior(-.45,.12,(.72,.93,.74)), restart_model=RestartResidualModel(1.,19.),
        metrology=metrology)
    pump = MockTSPumpPlant(initial_flow=anchor)
    recorded, gateway = _gateway("50_80", generation["50_80"], metrology, recognizer, pump,
                                 source_range=(100.,170.), period=10., injection=True)
    reference = observation["50_80"]["steady"]["equivalent_um"]
    normal = run_tier1_campaign(gateway, controller, ReferenceSchedule(((0.,reference),(40.,90.),(70.,reference))),
                                chip_id="20261208-chip2-50_80", windows=11, mode="recorded")
    normal.update(observation_reference_um=reference, frames=recorded.frames, recognition_sources=sources,
                  geometry_precheck=recorded.stream.geometry_precheck, hardware_operations=0)
    normal["latency_ms"] = dict(latency_summary(normal), **_quantiles(recorded.frames))
    baseline = normal["baseline"][-1]["window"]["median_um"]
    normal["baseline_signed_um"] = None if baseline is None else baseline-reference
    normal["stop_verified"] = normal["stop"]["verified"]
    (folder / "normal.json").unlink(missing_ok=True)
    write(folder / "normal.json", normal)

    pump = MockTSPumpPlant(initial_flow=FlowPair(*generation["70_80"]["readback"]))
    raw_recorded, raw_gateway = _gateway("70_80", generation["70_80"], metrology, recognizer, pump,
                                         source_range=(140.,170.), period=10.)
    try:
        raw_window = raw_gateway.observe_window()
        raw_decision = FaultTolerantSupervisoryGate().evaluate(raw_window, restarting=False, exploring=False,
                                                              safe_anchor=anchor)
    finally:
        raw_stop = raw_gateway.verify_stop()

    pump = MockTSPumpPlant(initial_flow=FlowPair(*generation["70_80"]["readback"]))
    recorded, gateway = _gateway("70_80", generation["70_80"], metrology, recognizer, pump,
                                 source_range=(140.,170.), period=10., separately_qualified_walls=True)
    gate = FaultTolerantSupervisoryGate()
    transitions = []
    try:
        for _ in range(5):
            window = gateway.observe_window()
            decision = gate.evaluate(window, restarting=False, exploring=False, safe_anchor=anchor)
            entry = dict(window=window.to_dict(), gate=asdict(decision))
            transitions.append(entry)
            if decision.fallback is not None:
                dispatch = pump.clock_s
                receipt = gateway.apply_flow(decision.fallback, kind="feedback_correction")
                entry["transaction"] = receipt.to_dict()
                entry["verified_readback"] = receipt.ok and gateway.current_flow().matches(anchor)
                entry["transaction_latency_ms"] = {
                    "dispatch_to_stop_start": (receipt.stop_started_s-dispatch)*1000.,
                    "stop_verify": (receipt.stop_verified_s-receipt.stop_started_s)*1000.,
                    "parameter_verify": (receipt.params_verified_s-receipt.stop_verified_s)*1000.,
                    "start_call": (receipt.start_called_s-receipt.params_verified_s)*1000.,
                    "running_verify": (receipt.run_verified_s-receipt.start_called_s)*1000.,
                }
                if not entry["verified_readback"]:
                    break
                # This exercise checks persistent post-settle jet evidence.
                entry["restart_hold_s"] = 20.
                pump.advance_time(20.)
            if decision.state == "safe_stop_required":
                break
    finally:
        receipt = gateway.verify_stop()
    result = dict(windows=transitions, stop=receipt, stop_verified=receipt["verified"], hardware_operations=0,
                  geometry_precheck=recorded.stream.geometry_precheck, frames=recorded.frames,
                  independently_qualified_wall_precheck=generation["70_80"]["walls"],
                  raw_wall_only_run=dict(window=raw_window.to_dict(), gate=asdict(raw_decision), stop=raw_stop,
                                         geometry_precheck=raw_recorded.stream.geometry_precheck,
                                         frames=raw_recorded.frames),
                  latency_ms=_quantiles(recorded.frames),
                  assumption="After mock return to anchor, continued real 70/20 frames are injected as a persistent fault; "
                             "recorded imagery cannot establish the chip's physical response to a pump transaction.")
    (folder / "jet.json").unlink(missing_ok=True)
    write(folder / "jet.json", result)
    jet_path = output / "jet_audit.json"
    jet_path.unlink(missing_ok=True)
    write(jet_path, optical_audit(generation["70_80"]))
