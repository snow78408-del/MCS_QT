"""Run Tier 1 simulation, recorded replay, or an explicitly authorized live campaign."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.campaign.chapter3_runtime import encoded_flow
from backend.campaign.decoupled_controller import TargetAuthority
from backend.campaign.live_gateway import ChronologicalFrameStream, LiveOrchestratorGateway, MockTSPumpPlant, ReplayFrameBenchGateway
from backend.campaign.models import FlowPair, WindowObservation
from backend.campaign.tier1_control import ARMS, PriorGuidedRestartMPCController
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
    table = read(args.wall_geometry)
    walls = table if isinstance(table,list) else table.get("effective_walls",table.get("walls"))
    if isinstance(walls,dict):
        walls = walls.get("effective_walls")
    if not isinstance(walls,list) or len(walls)!=2:
        parser.error("Provide two registered normalized inner walls")
    candidate = Tier1Metrology.from_calibration_file(args.calibration, allow_unaccepted=args.preflight_only)
    optical = read(args.optical_calibration)
    factor = optical.get("pixel_to_micron")
    meta = read(args.wall_metadata)
    camera = meta.get("camera",meta)
    exposure = camera.get("exposure_us")
    raw = grayscale(args.wall_frame)
    walls_check = precheck_wall_centering([raw],walls) if raw.ndim == 2 else {"status":"wall_evidence_unresolved"}
    initial = FlowPair(args.q1,args.q2)
    encoded = encoded_flow(initial)
    hardware_and_reserve = (args.oil_ul >= OIL_RESERVE_UL + encoded.q1_ul_min * 10./60.
                            and args.water_ul >= encoded.q2_ul_min * 10./60.
                            and candidate.covers_flow(initial) and candidate.covers_flow(encoded))
    optical_verified = (type(factor) in (float,int) and candidate.scale_um_per_px is not None
                        and abs(factor / candidate.scale_um_per_px - 1.) <= .005
                        and bool(optical.get("calibration_id")))
    checks = dict(reserve_and_flows=hardware_and_reserve,optical_scale=optical_verified,
                  wall_centered=walls_check["status"]=="centered",exposure_matches=candidate.matches_exposure(exposure),
                  accepted_calibration=candidate.physical_diameter_validated)
    result = dict(preflight_only=args.preflight_only, checks=checks, exposure_us=exposure, walls=walls_check,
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
                                                metrology=candidate,arm=args.arm)
    gates = Tier1LivePreflight(True,True,True,True,True)
    orchestrator = OrchestratorService()
    orchestrator.configure_tier1_metrology(candidate)
    configuration = SystemConfig(target_diameter=args.target_um,pixel_to_micron=factor,
                                 video_source_type="industrial_camera",video_source=args.camera,
                                 pump_port=args.pump_port,pump_address=args.pump_address,camera_backend=args.camera_backend,
                                 initial_q1=initial.q1_ul_min,initial_q2=initial.q2_ul_min,control_interval_ms=10000,
                                 recognition_roi=dict(enabled=True,wall_lines=walls,generation_measurement_enabled=True,
                                                      chip_depth_um=50.,scale_validated=True),
                                 calibration=optical,camera_parameters=HIKROBOT_TIER1_GENERATION_PARAMETERS)
    orchestrator.configure(configuration)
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
        orchestrator.start_external_tier1(candidate,gates)
        gateway = LiveOrchestratorGateway(orchestrator,initial_oil_ul=args.oil_ul,initial_water_ul=args.water_ul,
                                          flow_executor=orchestrator.execute_external_tier1,tier1_metrology=candidate,
                                          tier1_live_preflight=gates)
        result = run_tier1_campaign(gateway,controller,ReferenceSchedule(((0.,args.target_um),)),
                                    chip_id=args.chip_id,windows=args.windows,mode="live")
        write(args.output,result)
        return 0 if result["status"]=="completed" else 2
    finally:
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
    for name in ("optical-calibration","wall-geometry","wall-frame","wall-metadata"):
        parser.add_argument("--"+name,type=Path)
    for name in ("pump-port","camera","camera-backend","chip-id"):
        parser.add_argument("--"+name)
    parser.add_argument("--pump-address",type=int,default=1)
    parser.add_argument("--oil-ul",type=float)
    parser.add_argument("--water-ul",type=float)
    parser.add_argument("--q1",type=float,default=50.)
    parser.add_argument("--q2",type=float,default=20.)
    parser.add_argument("--target-um",type=float,default=58.)
    parser.add_argument("--windows",type=int,default=12)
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
    result = run_tier1_campaign(gateway, controller, ReferenceSchedule(((0, 58.0), (120, 90.0), (150, 54.0))),
                               chip_id=chip_id, windows=windows, mode=mode)
    if args.capture:
        result["recorded_frames"] = gateway.frame_audit_log
        result["frame_manifest_sha256"] = digest(args.capture / "frame_manifest.ndjson")
    write(args.output, result)
    print(f"{result['status']}: {result['completed_windows']}/{windows} windows, {result['confirmed_restarts']} restarts")
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
