"""Exercise the production-facing Tier 1 gateway with saved frames and a mock pump."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from backend.campaign.live_gateway import ChronologicalFrameStream, LiveOrchestratorGateway
from backend.campaign.tier1_runtime import ReferenceSchedule, run_tier1_campaign
from backend.vision.default_recognition import load_yolo_bundle
from backend.vision.special_case_gate import evaluate_special_case_gate
from tools.offline_sprint_io import digest, offline_models, read


def latency_summary(result):
    groups = defaultdict(list)
    windows = [r["window"] for r in result["baseline"]] + [r["window"] for r in result["trace"]]
    for window in windows:
        latency = window["latency_ms"] or {}
        groups["capture_to_recognition_ms"].extend(latency.get("capture_to_recognition_ms", []))
        if latency:
            groups["window_aggregate_ms"].append(latency["window_aggregate_ms"])
    for row in result["trace"]:
        groups["controller_solve_ms"].append(row["solve_ms"])
        for stage, duration in row["latency_ms"].get("transaction_ms", {}).items():
            if duration is not None:
                groups[stage].append(duration)
    return {name: dict(n=len(data), median=float(np.median(data)), p95=float(np.quantile(data, .95)))
            for name, data in groups.items() if data}


class RecordedFrameOrchestrator:
    """Only an in-memory clock and MockTSPumpPlant are reachable from the gateway."""

    def __init__(self, stream, pump, recognizer, axial_scale, exposure_us):
        self.stream = stream
        self.pump = pump
        self.recognizer = recognizer
        self.axial_scale = axial_scale
        self.exposure_us = exposure_us
        self.last_clock = None
        self.recognition = None
        self.stop_verified = False
        self.frames = []

    def _recognize(self, now):
        started = perf_counter()
        f = self.stream.next_frame(wrap=False)
        inject = 30. <= now < 40.
        image = np.full_like(f.gray_rectified, 128) if inject else f.gray_rectified
        prepared = self.recognizer.prepare(image)
        result = self.recognizer.review(image, prepared)
        intervals = [[float(a), float(b)] for a, b in result["intervals"]
                     if 2. < a < b < image.shape[1] - 3]
        reviewed = [{"interval": interval, "yolo_confidence": 1.0} for interval in intervals]
        guard = evaluate_special_case_gate(image, reviewed)
        phase = guard["frame_phase_evidence"]
        filament = bool(guard["unclosed_ribbons"]) and bool(guard["category_counts"].get("unbroken_filament"))
        # The frozen full chain has already screened the selected intervals.
        # A hard ribbon from the separate gate still vetoes the window.
        regime = ("occluded" if inject else "unbroken_filament" if filament
                  else "complete_droplet" if intervals and phase.get("sufficient") else "undetermined")
        measurements = dict(valid=bool(intervals), plug_lengths_px=[(b - a) * self.axial_scale for a, b in intervals],
                            complete_plug_flags=[True] * len(intervals), wall_status=f.geometry_status,
                            length_coordinates="source_pixels",
                            exposure_us=self.exposure_us,
                            frame=dict(frame_id=f.seq_index + 1, capture_monotonic=now,
                                       hardware_frame_id=f.hardware_frame_id),
                            special_case_gate=dict(regime_label=regime, optical_fault=inject, static_artifact=False,
                                                   source_sha256=f.source_sha256, phase_sufficient=bool(phase.get("sufficient")),
                                                   upstream_ribbons=guard["unclosed_ribbons"],
                                                   category_counts=guard["category_counts"]))
        latency = perf_counter() - started
        self.frames.append(dict(path=str(f.path), sha256=f.source_sha256, recorded_time_s=f.timestamp_s,
                                mock_url_time_s=now, actual_vision_ms=latency * 1000,
                                synthetic_occlusion=inject, regime=regime, model_calls=result.get("model_calls", {})))
        return SimpleNamespace(frame_id=f.seq_index + 1, capture_monotonic=now,
                               processing_completed_monotonic=now + latency,
                               measurement_sample_start=None, session_id="batch1-50-recorded",
                               run_generation=1, measurement_quality_valid=bool(intervals),
                               generation_measurement=measurements)

    def get_snapshot(self):
        now = self.pump.clock_s
        if now != self.last_clock and not self.pump.stopped:
            self.recognition = self._recognize(now)
            self.last_clock = now
        flow = self.pump.current_flow
        status = SimpleNamespace(connected=True, comm_established=True, running=not self.pump.stopped,
                                 q1_actual=flow.q1_ul_min, q2_actual=flow.q2_ul_min)
        return SimpleNamespace(pump_state=status, recognition=self.recognition,
                               safety={"stop_verified": self.stop_verified}, error="", message="mock")

    def execute(self, q1, q2, *, kind):
        from backend.campaign.models import FlowPair

        receipt = self.pump.apply_flow(FlowPair(q1, q2), kind=kind)
        return dict(receipt.to_dict(), readback=receipt.readback.as_tuple())

    def stop(self):
        self.stop_verified = self.pump.verify_stop()["verified"]


def run_batch1_drill(capture: Path, output: Path, bundle: Path, phase: str, audit: Path, pump, controller, *,
                     max_elapsed_s: float | None = None):
    geometry = read(audit)["results"]["50"]
    offline_models(output.parent)
    recognizer, hashes = load_yolo_bundle(bundle, flow_direction="right_to_left")
    stream = ChronologicalFrameStream(
        capture, phase_filter=(phase,), phase_elapsed_range_s=(137., 178.), stride=4,
        walls=geometry["wall"]["effective_walls"], expected_span_px_range=(22., 41.),
    )
    recorded = RecordedFrameOrchestrator(stream, pump, recognizer, geometry["axial_source_px_per_view_px"], 80.)
    gateway = LiveOrchestratorGateway(recorded, initial_oil_ul=1000., initial_water_ul=1000.,
                                      flow_executor=recorded.execute, window_duration_s=controller.settings.period_s,
                                      poll_interval_s=1., clock_fn=lambda: pump.clock_s, sleep_fn=pump.advance_time,
                                      tier1_metrology=controller.metrology)
    result = run_tier1_campaign(gateway, controller, ReferenceSchedule(((0., 57.), (40., 90.), (70., 54.))),
                                chip_id="20261207-50-archived-only", windows=12, mode="recorded",
                                max_elapsed_s=max_elapsed_s)
    result["geometry_precheck"] = stream.geometry_precheck
    result["recognition_sources"] = hashes
    result["recorded_frames"] = recorded.frames
    result["frame_manifest_sha256"] = digest(capture / "frame_manifest.ndjson")
    result["latency_breakdown_ms"] = latency_summary(result)
    result["stop_verified"] = result["stop"]["verified"]
    result["hardware_operations"] = 0
    result["replay_assumption"] = ("Original imagery at fixed 50/20; after mock transactions the image stream "
                                   "cannot reproduce a real flow response. Capture-to-recognition is replay "
                                   "decode/rectification/inference; transaction durations are simulated.")
    return result
