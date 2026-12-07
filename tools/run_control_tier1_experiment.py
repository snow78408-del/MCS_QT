"""Control Tier 1 entry point. Runs only dry simulations or saved frames."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.campaign.chapter3_runtime import encoded_flow
from backend.campaign.decoupled_controller import TargetAuthority
from backend.campaign.live_gateway import ChronologicalFrameStream, MockTSPumpPlant, ReplayFrameBenchGateway
from backend.campaign.models import FlowPair, WindowObservation
from backend.campaign.tier1_control import ARMS, HistoricalPrior, PriorGuidedRestartMPCController
from backend.campaign.tier1_runtime import ReferenceSchedule, run_tier1_campaign
from backend.campaign.tier1_supervision import Tier1Metrology
from backend.pid_control.restart_response import RestartResidualModel
from tools.offline_sprint_io import DEFAULT_REGISTRY, digest, write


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arm", choices=ARMS, default="proposed")
    parser.add_argument("--capture", type=Path, help="Archived frame directory")
    parser.add_argument("--bundle", type=Path, help="Frozen local recognition bundle for a recorded run")
    parser.add_argument("--phase", help="Restrict the recording to a single uninterrupted phase")
    parser.add_argument("--calibration", type=Path, help="Versioned Tier 1 metrology for recorded replay")
    parser.add_argument("--generation-audit", type=Path, help="Recorded batch wall audit and native axial scale")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.output.resolve() == DEFAULT_REGISTRY.resolve():
        raise ValueError("The default registry is protected")
    if bool(args.capture) != bool(args.bundle) or (args.capture is not None and not args.phase):
        parser.error("A recorded run requires --capture, --phase and --bundle")
    if args.calibration and not args.capture:
        parser.error("Calibration candidates are exercised using recorded imagery")
    if args.generation_audit and not args.calibration:
        parser.error("The production-facing replay requires --calibration")
    m = (Tier1Metrology.from_calibration_file(args.calibration, allow_unaccepted=True)
         if args.calibration else Tier1Metrology())
    grid = tuple(encoded_flow(FlowPair(q, 20.0)) for q in range(30, 71, 2))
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
    example_mapping = tuple(map(float, np.interp([f.q1_ul_min for f in grid], [30, 40, 50, 60, 70],
                                                [64.0, 61.0, 57.0, 54.0, 50.0])))
    priors = HistoricalPrior(-16.0, 3.0, (.7,) * len(grid), example_mapping,
                             slope_unit="diameter_um_per_log_flow_ratio")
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
                               chip_id="recorded" if args.capture else "dry-example", windows=windows, mode=mode)
    if args.capture:
        result["recorded_frames"] = gateway.frame_audit_log
        result["frame_manifest_sha256"] = digest(args.capture / "frame_manifest.ndjson")
    write(args.output, result)
    print(f"{result['status']}: {result['completed_windows']}/{windows} windows, {result['confirmed_restarts']} restarts")
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
