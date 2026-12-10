"""Drive production vision snapshots with recorded acquisition metadata and a mock pump."""
from __future__ import annotations

from dataclasses import asdict, replace
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from backend.campaign.live_gateway import LiveOrchestratorGateway, MockTSPumpPlant
from backend.campaign.models import FlowPair
from backend.campaign.tier1_supervision import FaultTolerantSupervisoryGate, Tier1Metrology
from backend.orchestrator.vision_adapter import PipelineVisionService
from tools.analyze_chip2_pancake_metrology import OUTPUT as CHIP2_OUTPUT, capture
from tools.chip2_pancake_calibration import ARCHIVE
from tools.offline_sprint_io import digest, evenly_spaced, grayscale, manifest_rows, offline_models, read, write


class RecordedBench:
    """Supply camera packets and pump readback, with recognition entirely owned by vision."""

    def __init__(self, source, walls, initial_flow, scale, *, onset=100., occlusion=None):
        self.source = source
        self.pump = MockTSPumpPlant(initial_flow=initial_flow)
        self.vision = PipelineVisionService()
        self.vision.configure_detection_scale(0., scale)
        self.vision.set_recognition_roi(dict(enabled=True, wall_lines=walls, generation_measurement_enabled=True,
                                             chip_depth_um=50., scale_validated=True, flow_direction="negative"))
        self.vision.set_run_context(source.parent.name, 1)
        self.exposure = read(source / "session_summary.json")["camera"]["exposure_us"]
        self.occlusion = occlusion
        self.frames = []
        self.latest = None
        self.last_time = None
        rows = manifest_rows(source)
        warmup = evenly_spaced([row for row in rows if onset - 29 <= row["elapsed_s"] < onset], 21)
        self.rows = iter(evenly_spaced([row for row in rows if onset <= row["elapsed_s"] < 179.5], 124))
        for i, row in enumerate(warmup, start=1):
            self.vision.process_recorded_frame(grayscale(source / row["image"]), frame_id=i,
                                               hardware_frame_id=row["hardware_frame_id"],
                                               capture_monotonic=i / 10., exposure_us=self.exposure)
        self.last_id = len(warmup)
        self.pump.advance_time(3.)

    def get_snapshot(self):
        clock = self.pump.clock_s
        if not self.pump.stopped and clock != self.last_time:
            started = perf_counter()
            row = next(self.rows)
            path = self.source / row["image"]
            raw = grayscale(path)
            obscured = self.occlusion is not None and self.occlusion[0] <= clock < self.occlusion[1]
            frame = np.full_like(raw, 128) if obscured else raw
            self.last_id += 1
            self.latest = self.vision.process_recorded_frame(frame, frame_id=self.last_id,
                                                              hardware_frame_id=row["hardware_frame_id"],
                                                              capture_monotonic=clock, exposure_us=self.exposure)
            measured_ms = (perf_counter() - started) * 1000.
            # Replay processing uses a simulated acquisition clock. Convert only
            # the actually measured elapsed duration into that same time domain.
            self.latest = replace(self.latest, processing_completed_monotonic=clock + measured_ms / 1000.)
            self.frames.append(dict(path=str(path), sha256=digest(path), source_time_s=row["elapsed_s"],
                                    simulated_elapsed_s=clock, processing_ms=measured_ms, occlusion_injected=obscured,
                                    measurement=self.latest.generation_measurement))
            self.last_time = clock
        flow = self.pump.current_flow
        pump_state = SimpleNamespace(connected=True, comm_established=True, running=not self.pump.stopped,
                                     q1_actual=flow.q1_ul_min, q2_actual=flow.q2_ul_min)
        return SimpleNamespace(recognition=self.latest, pump_state=pump_state, safety={"stop_verified": self.pump.stopped},
                               error=None, message="offline replay")

    def execute(self, q1, q2, *, kind):
        receipt = self.pump.apply_flow(FlowPair(q1, q2), kind=kind)
        return dict(receipt.to_dict(), readback=receipt.readback.as_tuple())

    def stop(self):
        self.pump.verify_stop()


def run_drill(output, *, min_upstream_ribbon_reach: float | None = None,
              cases: tuple[str, ...] = ("normal", "occlusion", "jet")):
    folder = output / "real_adapter_live_bridge_drill"
    folder.mkdir(exist_ok=True)
    offline_models(output)
    prior = CHIP2_OUTPUT.with_name(CHIP2_OUTPUT.name + "_m2_review") / ARCHIVE
    metrology = Tier1Metrology.from_calibration_file(prior, allow_unaccepted=True)
    audited = read(CHIP2_OUTPUT / "generation_audit.json")["chip2"]
    for case, key, count, occlusion, onset in (("normal", "50_80", 2, None, 100.),
                                                ("occlusion", "50_80", 5, (13., 33.), 100.),
                                                ("jet", "70_80", 5, None, 145.)):
        if case not in cases:
            continue
        geometry = audited[key]
        bench = RecordedBench(capture(key, "generation"), geometry["walls"]["effective_walls"],
                              FlowPair(*geometry["readback"]), metrology.scale_um_per_px,
                              onset=onset, occlusion=occlusion)
        gateway = LiveOrchestratorGateway(bench, initial_oil_ul=1000., initial_water_ul=1000.,
                                          flow_executor=bench.execute, window_duration_s=10., poll_interval_s=1.,
                                          clock_fn=lambda: bench.pump.clock_s, sleep_fn=bench.pump.advance_time,
                                          tier1_metrology=metrology,
                                          min_upstream_ribbon_reach=min_upstream_ribbon_reach)
        gate = FaultTolerantSupervisoryGate(min_coverage=.8)
        windows = []
        try:
            for _ in range(count):
                current = gateway.observe_window()
                verdict = gate.evaluate(current, restarting=False, exploring=False, safe_anchor=FlowPair(50.,20.))
                entry = dict(window=current.to_dict(), gate=asdict(verdict))
                windows.append(entry)
                if verdict.fallback is not None:
                    receipt = gateway.apply_flow(verdict.fallback, kind="feedback_correction")
                    entry["transaction"] = receipt.to_dict()
                    entry["anchor_verified"] = receipt.ok and gateway.current_flow().matches(verdict.fallback)
                    if not entry["anchor_verified"]:
                        break
                    bench.pump.advance_time(20.)
                if verdict.state == "safe_stop_required":
                    break
        finally:
            receipt = gateway.verify_stop()
        result = dict(hardware_operations=0, windows=windows, stop=receipt, frames=bench.frames,
                      calibration=str(prior), assumption="Actual recorded 70/20 frames continue after mock fallback.")
        write(folder / f"{case}.json", result)
        print(case, [(r["gate"]["state"], r["window"]["valid_frames"],
                      r["window"]["median_um"], r["window"]["metrology"]["wall_status"]) for r in windows],
              receipt["verified"], flush=True)
