"""Run Tier 1 simulation, recorded replay, or an explicitly authorized live campaign."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import threading
import time

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.campaign.chapter3_runtime import encoded_flow
from backend.campaign.decoupled_controller import TargetAuthority
from backend.campaign.live_gateway import ChronologicalFrameStream, LiveOrchestratorGateway, MockTSPumpPlant, ReplayFrameBenchGateway
from backend.campaign.models import FlowPair, WindowObservation
from backend.campaign.tier1_control import ARMS, PriorGuidedRestartMPCController, Tier1Settings
from backend.campaign.tier1_runtime import OIL_RESERVE_UL, ReferenceSchedule, run_tier1_campaign
from backend.campaign.tier1_supervision import Tier1LivePreflight, Tier1Metrology
from backend.pid_control.restart_response import RestartResidualModel
from tools.benchmark_control_tier1_sim import COHORT
from tools.offline_sprint_io import DEFAULT_REGISTRY, digest, grayscale, read, write
from tools.tier1_historical_prior import fit_historical_prior


class _DryGatewayAdapter:
    """Simple interface example. The benchmark has a separate independent plant."""
    def __init__(self, pump: MockTSPumpPlant, metrology: Tier1Metrology) -> None:
        self.pump = pump
        self.metrology = metrology
        self.index = 0

    def current_flow(self):
        return self.pump.current_flow

    def remaining_volume_ul(self):
        return self.pump.remaining_volume_ul()

    def apply_flow(self, flow, *, kind):
        return self.pump.apply_flow(flow, kind=kind)

    def verify_stop(self):
        return self.pump.verify_stop()

    def observe_window(self) -> WindowObservation:
        start = self.pump.clock_s
        self.pump.advance_time(10.0)
        self.index += 1
        flow = self.current_flow()
        occluded = self.index in (9, 10)
        self.last_truth_um = 61.0 - .38 * (flow.q1_ul_min - 40.0)
        value = None if occluded else self.last_truth_um
        return WindowObservation(self.pump.epoch_id, self.index, start, self.pump.clock_s,
                                 0 if occluded else 10, 10, value, value,
                                 regime_label="occluded" if occluded else "complete_droplet",
                                 measurement_quality="rejected" if occluded else "accepted", flow_readback=flow,
                                 metrology=self.metrology.evidence(wall_status="centered", optical_fault=occluded))


def _prior(chip_id, metrology, grid):
    archived = tuple(encoded_flow(FlowPair(q, 20.0)) for q in (30,40,50,60,70))
    return fit_historical_prior(read(COHORT), chip_id, metrology, grid, archived)


def parse_reference_schedule(spec: str | None, default_target_um: float) -> ReferenceSchedule:
    """Parse 't0:d0,t1:d1,...' (seconds:micrometres) into a validated ReferenceSchedule."""
    if not spec or not spec.strip():
        return ReferenceSchedule(((0.0, float(default_target_um)),))
    steps: list[tuple[float, float]] = []
    for raw_item in spec.split(","):
        item = raw_item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid schedule entry {item!r}; expected 'seconds:diameter_um'")
        steps.append((float(parts[0].strip()), float(parts[1].strip())))
    return ReferenceSchedule(tuple(steps))


class RawFrameArchiver:
    """Background throttled PNG raw-frame archiver that never blocks control loops."""

    def __init__(self, frame_reader, output_dir: Path, *, interval_s: float = 2.0) -> None:
        if interval_s <= 0.0:
            raise ValueError("Raw frame archive interval must be positive")
        self._frame_reader = frame_reader
        self._output_dir = Path(output_dir)
        self._interval_s = float(interval_s)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._saved = 0
        self._last_frame_id = -1
        self._errors: list[str] = []
        self._manifest_path = self._output_dir / "raw_frames.ndjson"

    def start(self) -> None:
        self._output_dir.mkdir(parents=True, exist_ok=False)
        self._thread = threading.Thread(target=self._run, name="tier1-raw-frame-archiver", daemon=True)
        self._thread.start()

    def _capture_once(self, stream) -> None:
        frame_id, capture_monotonic, image = self._frame_reader()
        if image is None or frame_id <= 0 or frame_id == self._last_frame_id:
            return
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            self._errors.append(f"png encode failed at frame_id={frame_id}")
            return
        raw_bytes = encoded.tobytes()
        name = f"raw_{self._saved:05d}_f{frame_id:06d}.png"
        (self._output_dir / name).write_bytes(raw_bytes)
        record = dict(
            seq=self._saved,
            frame_id=int(frame_id),
            capture_monotonic=float(capture_monotonic),
            file=name,
            sha256=hashlib.sha256(raw_bytes).hexdigest(),
        )
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
        self._last_frame_id = frame_id
        self._saved += 1

    def _run(self) -> None:
        with self._manifest_path.open("x", encoding="utf-8") as stream:
            while not self._stop_event.is_set():
                try:
                    self._capture_once(stream)
                except Exception as exc:
                    self._errors.append(str(exc))
                self._stop_event.wait(self._interval_s)

    def stop(self) -> dict:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        return dict(
            directory=str(self._output_dir),
            manifest=str(self._manifest_path),
            saved_frames=self._saved,
            interval_s=self._interval_s,
            errors=list(self._errors),
        )


def _live_entry(args, parser):
    from backend.vision.camera_profiles import HIKROBOT_TIER1_GENERATION_PARAMETERS
    from backend.vision.rectified_measurement import precheck_wall_centering

    required = ("calibration", "optical_calibration", "wall_geometry", "wall_frame", "wall_metadata",
                "pump_port", "camera", "camera_backend", "chip_id", "oil_ul", "water_ul")
    missing = ["--" + name.replace("_", "-") for name in required if getattr(args,name) is None]
    if missing:
        parser.error("Live preflight requires " + ", ".join(missing))
    if not args.preflight_only and (not args.confirm_live_hardware or not args.confirmed_band or not args.safe_q1):
        parser.error("Live operation requires --confirm-live-hardware, --confirmed-band and --safe-q1")
    schedule = parse_reference_schedule(args.schedule, args.target_um)
    table = read(args.wall_geometry)
    walls = table if isinstance(table,list) else table.get("effective_walls",table.get("walls"))
    if isinstance(walls,dict):
        walls = walls.get("effective_walls")
    if not isinstance(walls,list) or len(walls)!=2:
        parser.error("Provide two registered normalized inner walls")
    allow_in_chip = bool(args.allow_in_chip_calibrated_live)
    candidate = Tier1Metrology.from_calibration_file(
        args.calibration,
        allow_unaccepted=args.preflight_only,
        allow_in_chip_bias_observed=allow_in_chip,
    )
    optical = read(args.optical_calibration)
    factor = optical.get("pixel_to_micron")
    meta = read(args.wall_metadata)
    camera = meta.get("camera",meta)
    exposure = camera.get("exposure_us")
    raw = grayscale(args.wall_frame)
    walls_check = precheck_wall_centering([raw],walls) if raw.ndim == 2 else {"status":"wall_evidence_unresolved"}
    initial = FlowPair(args.q1,args.q2)
    encoded = encoded_flow(initial)
    period_s = float(args.period_s)
    response_wait_s = float(args.response_wait_s)
    poll_interval_s = float(args.poll_interval_s)
    settings = Tier1Settings.fast_live(
        period_s=period_s,
        response_wait_s=response_wait_s,
        tolerance_um=float(args.tolerance_um),
        immediate_nominal=not args.no_fast_nominal,
    )
    hardware_and_reserve = (args.oil_ul >= OIL_RESERVE_UL + encoded.q1_ul_min * period_s / 60.
                            and args.water_ul >= encoded.q2_ul_min * period_s / 60.
                            and candidate.covers_flow(initial) and candidate.covers_flow(encoded))
    optical_verified = (type(factor) in (float,int) and candidate.scale_um_per_px is not None
                        and abs(factor / candidate.scale_um_per_px - 1.) <= .005
                        and bool(optical.get("calibration_id")))
    calibration_authorized = candidate.live_hardware_authorized(allow_in_chip_bias_observed=allow_in_chip)
    checks = dict(reserve_and_flows=hardware_and_reserve,optical_scale=optical_verified,
                  wall_centered=walls_check["status"]=="centered",exposure_matches=candidate.matches_exposure(exposure),
                  accepted_calibration=calibration_authorized)
    result = dict(preflight_only=args.preflight_only, checks=checks, exposure_us=exposure, walls=walls_check,
                  acceptance_status=candidate.acceptance_status,
                  physical_diameter_validated=candidate.physical_diameter_validated,
                  allow_in_chip_calibrated_live=allow_in_chip,
                  control_period_s=settings.period_s,
                  response_wait_s=settings.response_wait_s,
                  horizon_windows=settings.horizon_windows,
                  poll_interval_s=poll_interval_s,
                  immediate_nominal_on_target_change=settings.immediate_nominal_on_target_change,
                  schedule=list(schedule.steps),
                  recommended_camera_parameters=HIKROBOT_TIER1_GENERATION_PARAMETERS,
                  sources={str(path):digest(path) for path in (args.wall_frame,args.wall_metadata,args.wall_geometry,
                                                              args.calibration,args.optical_calibration)},
                  ready_for_hardware=all(checks.values()), hardware_operations=0)
    if args.preflight_only:
        write(args.output,result)
        return 0 if all(value for key,value in checks.items() if key!="accepted_calibration") else 2
    if not all(checks.values()) or not args.confirm_raw_review or not args.confirm_stop_path:
        parser.error("Live operation requires passing preflight with explicit raw-phase and stop-path review")

    from backend.orchestrator.models import SystemConfig
    from backend.orchestrator.service import OrchestratorService

    support = tuple(sorted({encoded_flow(FlowPair(q,args.q2)) for q in args.safe_q1}, key=lambda f:f.q1_ul_min))
    if len(support)<2 or encoded not in support or any(not candidate.covers_flow(flow) for flow in support):
        parser.error("Confirmed safe flows must include the initial setting and remain inside calibration applicability")
    lower,upper = args.confirmed_band
    authority = TargetAuthority((lower,upper),tuple((f,(lower,upper)) for f in support))
    prior = _prior(args.chip_id,candidate,support)
    controller = PriorGuidedRestartMPCController(grid_flows=support, authority=authority, prior=prior,
                                                restart_model=RestartResidualModel(2.,12.,rebound_amplitude_um=-1.2),
                                                metrology=candidate,settings=settings,arm=args.arm)
    gates = Tier1LivePreflight(True,True,True,True,True)
    orchestrator = OrchestratorService()
    orchestrator.configure_tier1_metrology(candidate)
    configuration = SystemConfig(target_diameter=schedule.steps[0][1],pixel_to_micron=factor,
                                 video_source_type="industrial_camera",video_source=args.camera,
                                 pump_port=args.pump_port,pump_address=args.pump_address,camera_backend=args.camera_backend,
                                 initial_q1=initial.q1_ul_min,initial_q2=initial.q2_ul_min,control_interval_ms=10000,
                                 recognition_roi=dict(enabled=True,wall_lines=walls,generation_measurement_enabled=True,
                                                      chip_depth_um=50.,scale_validated=True),
                                 calibration=optical,camera_parameters=HIKROBOT_TIER1_GENERATION_PARAMETERS)
    orchestrator.configure(configuration)
    archiver = None
    archive_summary = None
    if not args.no_save_raw_frames:
        frames_dir = args.raw_frames_dir or args.output.with_suffix(".raw_frames")
        archiver = RawFrameArchiver(
            orchestrator.vision_service.latest_raw_frame_copy,
            frames_dir,
            interval_s=args.raw_frame_interval_s,
        )
    try:
        orchestrator.prepare_video()
        deadline = time.monotonic()+5.
        while time.monotonic()<deadline:
            camera_check = orchestrator.vision_service.tier1_camera_preflight()
            if camera_check["wall_status"]=="centered" and candidate.matches_exposure(camera_check["exposure_us"]):
                break
            time.sleep(.1)
        else:
            raise RuntimeError("Actual camera wall or 80 µs exposure could not be verified")
        orchestrator.initialize_system()
        if archiver is not None:
            archiver.start()
        orchestrator.start_external_tier1(
            candidate,
            gates,
            allow_in_chip_bias_observed=allow_in_chip,
        )
        gateway = LiveOrchestratorGateway(orchestrator,initial_oil_ul=args.oil_ul,initial_water_ul=args.water_ul,
                                          flow_executor=orchestrator.execute_external_tier1,
                                          window_duration_s=settings.period_s,
                                          poll_interval_s=poll_interval_s,
                                          tier1_metrology=candidate,
                                          tier1_live_preflight=gates)
        result = run_tier1_campaign(gateway,controller,schedule,
                                    chip_id=args.chip_id,windows=args.windows,mode="live",
                                    baseline_attempts=args.baseline_attempts,
                                    allow_in_chip_bias_observed=allow_in_chip)
        if archiver is not None:
            archive_summary = archiver.stop()
            archiver = None
            result["raw_frame_archive"] = archive_summary
        write(args.output,result)
        return 0 if result["status"]=="completed" else 2
    finally:
        if archiver is not None:
            archive_summary = archiver.stop()
        if not orchestrator.get_shutdown_status()["ready"]:
            orchestrator.stop()
        if not orchestrator.get_shutdown_status()["ready"]:
            raise RuntimeError("External Tier 1 stop could not be verified")
        orchestrator.pump_service.disconnect()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arm", choices=ARMS, default="proposed")
    parser.add_argument("--capture", type=Path, help="Archived frame directory")
    parser.add_argument("--bundle", type=Path, help="Frozen local recognition bundle for a recorded run")
    parser.add_argument("--phase", help="Restrict the recording to a single uninterrupted phase")
    parser.add_argument("--calibration", type=Path, help="Versioned Tier 1 metrology for recorded replay")
    parser.add_argument("--generation-audit", type=Path, help="Recorded batch wall audit and native axial scale")
    parser.add_argument("--mode", choices=("simulation","recorded","live"))
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--confirm-live-hardware", action="store_true")
    parser.add_argument("--confirm-raw-review", action="store_true")
    parser.add_argument("--confirm-stop-path", action="store_true")
    parser.add_argument("--allow-in-chip-calibrated-live", action="store_true",
                        help="Authorize live runs with an explicitly signed in-chip bias-observed calibration archive")
    for name in ("optical-calibration","wall-geometry","wall-frame","wall-metadata","raw-frames-dir"):
        parser.add_argument("--"+name,type=Path)
    for name in ("pump-port","camera","camera-backend","chip-id"):
        parser.add_argument("--"+name)
    parser.add_argument("--pump-address",type=int,default=1)
    parser.add_argument("--oil-ul",type=float)
    parser.add_argument("--water-ul",type=float)
    parser.add_argument("--q1",type=float,default=50.)
    parser.add_argument("--q2",type=float,default=20.)
    parser.add_argument("--target-um",type=float,default=58.)
    parser.add_argument("--schedule", type=str, default=None,
                        help="Multi-step reference schedule 't0:d0,t1:d1,...' (seconds:micrometres)")
    parser.add_argument("--windows",type=int,default=12)
    parser.add_argument("--period-s",type=float,default=3.0,
                        help="Live control/observation window period in seconds (default 3.0)")
    parser.add_argument("--response-wait-s",type=float,default=12.0,
                        help="Live post-restart transient hold in seconds (default 12.0)")
    parser.add_argument("--poll-interval-s",type=float,default=0.25,
                        help="Live gateway snapshot polling interval in seconds (default 0.25)")
    parser.add_argument("--tolerance-um",type=float,default=1.0,
                        help="Live tracking deadband tolerance in micrometres (default 1.0)")
    parser.add_argument("--no-fast-nominal",action="store_true",
                        help="Disable immediate single-window nominal feedforward on target change")
    parser.add_argument("--baseline-attempts",type=int,default=10)
    parser.add_argument("--raw-frame-interval-s",type=float,default=2.0)
    parser.add_argument("--no-save-raw-frames",action="store_true")
    parser.add_argument("--confirmed-band",type=float,nargs=2)
    parser.add_argument("--safe-q1",type=float,nargs="+")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.output.resolve() == DEFAULT_REGISTRY.resolve():
        raise ValueError("The default registry is protected")
    if args.mode == "live" or args.preflight_only:
        return _live_entry(args,parser)
    if ((args.mode == "recorded" and args.capture is None)
            or (args.mode == "simulation" and args.capture is not None)):
        parser.error("Mode must match the supplied recording inputs")
    if bool(args.capture) != bool(args.bundle) or (args.capture is not None and not args.phase):
        parser.error("A recorded run requires --capture, --phase and --bundle")
    if args.calibration and not args.capture:
        parser.error("Calibration candidates are exercised using recorded imagery")
    if args.generation_audit and not args.calibration:
        parser.error("The production-facing replay requires --calibration")
    m = (Tier1Metrology.from_calibration_file(args.calibration, allow_unaccepted=True)
         if args.calibration else Tier1Metrology())
    grid = tuple(flow for q in range(30,71,2) if m.covers_flow(flow := encoded_flow(FlowPair(q,20.))))
    authority = TargetAuthority((53.0, 65.0), tuple((f, (53.0, 65.0)) for f in grid))
    pump = MockTSPumpPlant(initial_flow=encoded_flow(FlowPair(50. if args.generation_audit else 40., 20.0)),
                           oil_volume_ul=1000.0)
    if args.capture is None:
        gateway = _DryGatewayAdapter(pump, m)
        mode = "simulation"
        windows = 30
    elif not args.generation_audit:
        from tools.dry_run_sjr1_frame_sequence import build_real_vision_analyzer

        stream = ChronologicalFrameStream(args.capture, phase_filter=(args.phase,))
        gateway = ReplayFrameBenchGateway(stream, pump, build_real_vision_analyzer(args.bundle),
                                          frames_per_window=5, tier1_metrology=m)
        mode = "recorded"
        windows = min(30, stream.total_frames // 5 - 3)
    chip_id = args.chip_id or (args.capture.parent.name if args.capture else "dry-example")
    priors = _prior(chip_id,m,grid)
    controller = PriorGuidedRestartMPCController(grid_flows=grid, authority=authority, prior=priors,
                                                 restart_model=RestartResidualModel(2.0, 12.0, rebound_amplitude_um=-1.2),
                                                 metrology=m, arm=args.arm)
    if args.generation_audit:
        from tools.batch1_recorded_readiness import run_batch1_drill

        args.output.mkdir()
        result = run_batch1_drill(args.capture, args.output, args.bundle, args.phase,
                                  args.generation_audit, pump, controller)
        write(args.output / "result.json", result)
        print(f"{result['status']}: {result['completed_windows']}/{result['planned_windows']} windows, "
              f"{result['confirmed_restarts']} restarts, stop_verified={result['stop_verified']}")
        return 0 if result["status"] == "completed" else 2
    offline_schedule = (
        parse_reference_schedule(args.schedule, args.target_um)
        if args.schedule
        else ReferenceSchedule(((0, 58.0), (120, 90.0), (150, 54.0)))
    )
    result = run_tier1_campaign(gateway, controller, offline_schedule,
                               chip_id=chip_id, windows=windows, mode=mode)
    if args.capture:
        result["recorded_frames"] = gateway.frame_audit_log
        result["frame_manifest_sha256"] = digest(args.capture / "frame_manifest.ndjson")
    write(args.output, result)
    print(f"{result['status']}: {result['completed_windows']}/{windows} windows, {result['confirmed_restarts']} restarts")
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
