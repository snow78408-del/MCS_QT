"""One live Chapter 3 arm using the existing verified camera/pump capture lifecycle."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.campaign import CampaignProtocol, FlowPair, PumpTransactionRecord, WindowObservation, write_campaign_bundle
from backend.campaign.chapter3_controllers import (
    AdaptiveSparseMPCController, CalibratedPIController, FixedModelMPCController,
)
from backend.campaign.chapter3_runtime import Chapter3Timing, encoded_flow, run_timeline
from backend.campaign.decoupled_controller import diameter_um_to_log_ratio
from backend.pid_control.model_library.steady_specialization import SteadyNode
from backend.vision.default_recognition import load_default_recognition
from backend.vision.measurement_readiness import readiness_errors
from backend.vision.review_coordinates import bounded_channel_view
from tools import run_r1_front4_live as live
from tools.plant_flow_transient_capture import CaptureLifecycleError, declared, live_effective_config
from tools.run_fixed_q2_survey import FixedQ2SurveySession, OnlineSurveyRecorder
from tools.run_q1_response import registration_patch

ARMS = ("pi", "fixed_mpc", "adaptive_mpc")
OFFLINE_ONLY_ARM = "decoupled_physics_quality_mpc"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_arm_identity(name: str, output: Path, *, controller_name: str | None = None) -> None:
    if name == OFFLINE_ONLY_ARM:
        raise ValueError(f"{name} is reserved for offline use, not authorized by this entry point")
    if name not in ARMS or (controller_name is not None and controller_name != name):
        raise ValueError(f"Conflicting Chapter 3 arm identity: {name!r}, {controller_name!r}")
    named_arms = {arm for arm in (*ARMS, OFFLINE_ONLY_ARM)
                  if output.name.casefold() in (arm, f"run_{arm}")}
    if named_arms and named_arms != {name}:
        raise ValueError(f"Output directory {output.name!r} contradicts arm {name!r}")


def prepare(plan: dict[str, Any]):
    config = plan["chapter3_live"]
    name = config["arm"]
    output = Path(plan["capture_plan"]["output_directory"])
    validate_arm_identity(name, output)
    errors = live.validate_session_plan(plan) + readiness_errors(plan)
    flow = plan["flow_plan"]
    baseline = FlowPair(float(flow["baseline_q1_ul_min"]), float(flow["baseline_q2_ul_min"]))
    preplanned = config.get("preplanned_start")
    reference_flow = FlowPair(*preplanned["reference_flow"]) if preplanned else baseline
    lower, upper = map(float, flow["q1_allowed_range_ul_min"])
    if not (30.0 <= lower <= baseline.q1_ul_min <= upper <= 80.0 and baseline.q2_ul_min == 20.0):
        errors.append("Require an approved low-oil Q1 range and fixed Q2=20")
    if preplanned and (not encoded_flow(FlowPair(*preplanned["startup_flow"])).matches(encoded_flow(baseline))
                       or reference_flow.q2_ul_min != baseline.q2_ul_min
                       or abs(reference_flow.q1_ul_min - baseline.q1_ul_min) > float(flow["max_step_ul_min"]) + 1e-9
                       or reference_flow.matches(baseline)):
        errors.append("Preplanned startup must be a distinct legal single step from the archived reference")
    maximum = float(flow["max_cumulative_delivery_each_ul"])
    hold_windows = int(config.get("hold_windows", 6))
    adjustment_wait = float(config.get("min_post_adjustment_s", 0.0))
    deadline_s = float(config.get("max_acquisition_s", 300.0))
    reserves = tuple(float(flow["usable_confirmed_ul"][phase]) for phase in ("oil", "water"))
    if not all(math.isfinite(value) and value > 0 for value in (*reserves, maximum)):
        errors.append("A finite available liquid volume and delivery cap are required")
    if maximum > min(reserves) - 150.0 or maximum > 950.0:
        errors.append("Delivery cap would consume the confirmed shutdown reserve")
    initial_coverage_s = 40.0 + adjustment_wait if adjustment_wait else 330.0 + 10.0 * hold_windows
    if maximum < (upper + 0.5) * initial_coverage_s / 60.0:
        errors.append("Delivery cap cannot cover one arm and a 30-second shutdown allowance")
    if errors:
        raise ValueError("; ".join(errors))
    calibration = Path(config["calibration"])
    survey_path = Path(config["survey_review"])
    step_path = Path(config["step_candidate"])
    survey = json.loads(survey_path.read_text(encoding="utf-8"))
    step = json.loads(step_path.read_text(encoding="utf-8"))
    if survey["chip_id"] != plan["apparatus"]["chip_id"] or not step["verified_stop"]:
        raise ValueError("Current-chip survey or verified calibration identity does not match")
    target = float(config["target_um"])
    epsilon = float(config["tolerance_um"])
    delay = float(config["effective_delay_s"])
    tau = float(step["tau_candidate_s"])
    gain = float(step["local_gain_um_per_ul_min"])
    maximum_step = float(flow["max_step_ul_min"])
    grid = tuple(sorted(
        {encoded_flow(FlowPair(float(q1), 20.0))
         for q1 in range(math.ceil(lower), math.floor(upper) + 1)}, key=lambda item: item.q1_ul_min
    ))
    nodes = tuple(
        SteadyNode(
            chip=survey["chip_id"], domain="source axial L/W",
            flow=encoded_flow(FlowPair(*row["readback"])).as_tuple(),
            mean_ratio=math.exp(diameter_um_to_log_ratio(row["conditional_tail_measured_median_um"])),
            standard_error=0.02, source_sha256=(survey["session_summary_sha256"][row["batch"]],),
            quality_scope="unvalidated_optical_candidate",
        ) for row in survey["attempts"]
        if row["label"] != "target_0" and row["qualified_tail_windows"] == 6
        and lower <= row["readback"][0] <= upper
    )
    if len(nodes) < 3:
        raise ValueError("At least three current-chip nodes are needed for the common model")
    if name == "pi":
        controller = CalibratedPIController(grid_flows=grid, local_gain_um_per_ul_min=gain,
                                            delay_s=delay, tau_s=tau, max_step_ul_min=maximum_step)
    else:
        cls = FixedModelMPCController if name == "fixed_mpc" else AdaptiveSparseMPCController
        controller = cls(grid_flows=grid, calibration_nodes=nodes, delay_s=delay, max_step_ul_min=maximum_step)
    validate_arm_identity(name, output, controller_name=controller.name)
    registry = Path(config["recognition_bundle"])
    protocol = CampaignProtocol(
        protocol_id=plan["session_id"], paper_track="sjr1", mode="multi_arm_closed_loop",
        chip_id=survey["chip_id"], fluid_system="water in fluorinated oil", baseline_flow=reference_flow,
        target_diameter_um=target, tolerance_um=epsilon, hold_windows=hold_windows,
        max_acquisition_s=deadline_s, fixed_q2_ul_min=20.0,
        calibration_sha256=_digest(calibration), model_bundle_sha256=_digest(registry),
        metadata={"chapter3": {"max_transaction_s": flow["transaction_budget_s"],
                                "max_step_ul_min": maximum_step,
                                "max_adjustments": int(config.get("max_adjustments", 6)),
                                "min_post_adjustment_s": float(config.get("min_post_adjustment_s", 0.0)),
                                "post_adjustment_stable_windows": int(config.get("post_adjustment_stable_windows", 0)),
                                "end_after_confirmed_hold": bool(config.get("end_after_confirmed_hold", False)),
                                "effective_delay_s": delay, "fitted_tau_candidate_s": tau,
                                "local_gain_candidate": gain, "distinct_fill": True,
                                "preplanned_start": preplanned,
                                "dedicated_baseline": False, "survey_sha256": _digest(survey_path),
                                "step_sha256": _digest(step_path), "arm": name}},
    )
    return protocol, controller, reserves


class SingleArmSession(FixedQ2SurveySession):
    """Wrap real acquisition and TS transactions in the same arm timeline used offline."""

    def __init__(self, *, protocol: CampaignProtocol, controller, reserves: tuple[float, float], **kw):
        super().__init__(**kw)
        self.protocol = protocol
        self.controller = controller
        self.reserves = reserves
        self._current: FlowPair | None = None
        self._epoch = 0
        self._window_index = 0
        self._next_start = 0.0
        self._tx_count = 0
        self.preview_frames = []

    def _write_pump_parameters(self) -> None:
        self._register_geometry()
        self.sink.set_phase("storage_pilot", self._clock())
        self._wait_segment(10.0)
        if self.sink.saved_by_phase.get("storage_pilot", 0) < 20:
            raise CaptureLifecycleError("Insufficient persisted storage pilot frames")
        self._record("storage_pilot_finished")
        live.R1FrontFourSession._write_pump_parameters(self)

    def current_flow(self) -> FlowPair:
        if self._current is None:
            raise CaptureLifecycleError("No confirmed current pump flow")
        return self._current

    def remaining_volume_ul(self) -> tuple[float, float]:
        self._update_delivery()
        return tuple(max(0.0, reserve - used) for reserve, used in zip(self.reserves, self._delivery_ul))

    def _activate(self, phase: str) -> None:
        self._next_start = self._clock()
        flow = self.current_flow()
        self.sink.set_phase(phase, self._next_start)
        self.sink.observer.set_workpoint(*flow.as_tuple(), self._next_start)

    def _preview(self, name: str, eligible_s: float | None = None) -> None:
        frame = self.sink.guard_frame()
        if frame is None or (eligible_s is not None and frame[1] < eligible_s):
            return
        image, captured = frame
        filename = f"{name}.png"
        ok, packet = cv2.imencode(".png", image)
        if not ok:
            return
        with (self.output_dir / filename).open("xb") as handle:
            handle.write(packet.tobytes())
        self.preview_frames.append({"file": filename, "capture_monotonic_s": captured,
                                    "arm": self.controller.name, "readback": self.current_flow().to_dict()})

    def observe_window(self) -> WindowObservation:
        start = self._next_start
        end = start + self.protocol.window_period_s
        self._wait_segment(max(0.0, end - self._clock()))
        self._next_start = end
        self._window_index += 1
        run = self.pump.read_run_state()
        if not run.ok or not run.parsed_reply.system_running or not all(run.parsed_reply.channel_running[i] for i in (0, 1)):
            raise CaptureLifecycleError("Live pump run state unavailable during a control window")
        rows = [r for r in self.sink.observer.periods() if abs(r["window_start"] - start) < .2]
        period = rows[-1] if rows else {}
        valid_frames = int(period.get("valid_frames", 0))
        expected_frames = max(1, int(period.get("frames", 5)))
        health = self.sink.observer.health_snapshot() or {}
        monitor = health.get("continuous_candidate_monitor") or {}
        valid = period.get("complete") is True and not monitor.get("review_required")
        mean = period.get("mean_um") if valid else None
        if self._window_index == 1:
            self._preview("first_control_window", start)
        if self._epoch and not any(row["file"] == "first_confirmed_move_response.png" for row in self.preview_frames):
            self._preview("first_confirmed_move_response", start)
        if (mean is not None and valid_frames >= .9 * expected_frames and
                abs(mean - self.protocol.target_diameter_um) <= self.protocol.tolerance_um and
                not any(row["file"] == "first_in_band_window.png" for row in self.preview_frames)):
            self._preview("first_in_band_window", start)
        return WindowObservation(
            self._epoch, self._window_index, start, end, valid_frames, expected_frames, mean, mean,
            cv_percent=period.get("cv_percent"), flow_readback=self.current_flow(),
            regime_label="complete_droplet" if mean is not None else "undetermined",
            measurement_quality="accepted" if mean is not None else "unresolved",
        )

    def apply_flow(self, requested: FlowPair, *, kind: str) -> PumpTransactionRecord:
        self._raise_reader_error()
        self.sink.check()
        self._check_geometry()
        if (self.output_dir / "STOP").exists():
            raise CaptureLifecycleError("Operator STOP before a pump transaction")
        before = self.current_flow()
        encoded = encoded_flow(requested)
        self.sink.observer.suspend_feedback()
        self.sink.set_phase("transition", self._clock())
        self._update_delivery()
        self._upper_rates = tuple(max(a, b) + .5 for a, b in zip(before.as_tuple(), encoded.as_tuple()))
        receipt = self.pump.update_flow_while_running(*requested.as_tuple())
        self._update_delivery()
        ok = bool(receipt.ok and receipt.still_running and receipt.stop_verified_before_write and receipt.restart_verified)
        actual = FlowPair(*self.pump.get_current_q_state()) if ok else before
        self._tx_count += 1
        tx = PumpTransactionRecord(
            f"live-{self._tx_count:04d}", kind, requested, encoded, actual, ok,
            stop_started_s=receipt.command_started_monotonic or None,
            stop_verified_s=receipt.stop_verified_monotonic or None,
            params_verified_s=receipt.parameters_verified_monotonic or None,
            start_called_s=receipt.restart_call_started_monotonic or None,
            run_verified_s=receipt.readback_completed_monotonic or None,
            error=None if ok else receipt.reason or "flow transaction unconfirmed",
        )
        if tx.ok:
            self._current = actual
            self._epoch += 1
            self._upper_rates = tuple(value + .5 for value in actual.as_tuple())
            self._activate(self.controller.name)
        self._record_command("chapter3-flow", {"kind": kind, **requested.to_dict()},
                             sent_monotonic=tx.stop_started_s, readback_monotonic=tx.run_verified_s,
                             ok=tx.ok, detail=tx.error)
        print(json.dumps({"confirmed_transaction": tx.to_dict()}), flush=True)
        return tx

    def _run_segments(self) -> None:
        result = {"status": "arm_not_started"}
        stopped = False
        try:
            self._current = FlowPair(*self.pump.get_current_q_state())
            flow = self.plan["flow_plan"]
            expected_initial = encoded_flow(FlowPair(flow["baseline_q1_ul_min"], flow["baseline_q2_ul_min"]))
            if not self._current.matches(expected_initial):
                raise CaptureLifecycleError("Initial flow differs from frozen starting point")
            preplanned = self.plan["chapter3_live"].get("preplanned_start")
            reference = self.protocol.baseline_flow if preplanned else self._current
            self.controller.reset({"protocol": self.protocol.to_dict(), "baseline_flow": reference.to_dict(),
                                   "baseline_um": self.plan["chapter3_live"]["archived_start_um"]})
            self._activate(self.controller.name)
            timing = Chapter3Timing.from_protocol(self.protocol)
            result = run_timeline(self, self.protocol, self.controller, timing, self._next_start,
                                  startup_adjustment=bool(preplanned))
            first = next((w["median_um"] for w in result["windows"] if w["measurement_quality"] == "accepted"), None)
            result["first_observed_diameter_um"] = first
            result["startup_flow"] = expected_initial.to_dict()
            result["preplanned_start"] = preplanned
            result["active_arrival_proven"] = bool(not preplanned and result["active_arrival_proven"] and first is not None
                 and abs(first - self.protocol.target_diameter_um) > self.protocol.tolerance_um)
            self._preview("arm_end")
        finally:
            self.stop_outcome = self._stop_pump_with_retries()
            stopped = self.stop_outcome.verified
            self.pump_may_be_running = not stopped
            result.update(arm=self.controller.name, stop_verified=stopped, stop=asdict(self.stop_outcome),
                          preview_frames=self.preview_frames, paired_same_fill_comparison=False)
            git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                                              text=True).strip()
            write_campaign_bundle(self.output_dir / "campaign", self.protocol, result, git_sha=git_sha)
        self.run_finished = stopped and not result.get("safety_abort")
        if not self.run_finished:
            raise CaptureLifecycleError(result.get("status", "Unverified arm completion"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    protocol, controller, reserves = prepare(plan)
    output = Path(plan["capture_plan"]["output_directory"])
    if output.exists():
        raise FileExistsError(output)
    if shutil.disk_usage(output.parent).free < 5_000_000_000:
        raise ValueError("Less than 5 GB of available storage")
    reference = cv2.imread(plan["geometry_reference_image"], 0)
    if reference is None:
        raise ValueError("Generation-region reference unavailable")
    registration_patch(plan, reference)
    view, _, _ = bounded_channel_view(reference, plan["reference_walls"])
    model, sources = load_default_recognition(flow_direction=plan["flow_direction"])
    prepared = model.prepare(view)
    model.review_many([view], [prepared], encoder_batch_size=32)
    print(json.dumps({"preflight_passed": True, "arm": controller.name, "protocol": protocol.to_dict()}), flush=True)
    if not args.live:
        return 0

    output.mkdir(exist_ok=False)
    (output / "effective_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    apparatus = plan["apparatus"]
    serial = live.SerialConfig(port=apparatus["pump_port"], address=apparatus["pump_address"],
                               baudrate=apparatus["pump_baudrate"], parity=apparatus["pump_parity"])
    pump = live.PumpHardwareService(serial_config=serial, logger=lambda msg: print(msg, flush=True))
    camera = live.HikrobotCameraAdapter(logger=lambda msg: print(msg, flush=True))
    locks = [live.DeviceLock(live.normalize_port_key(serial.port)),
             live.DeviceLock(live.camera_lock_key(apparatus["camera_unique_id"]))]
    sink = OnlineSurveyRecorder(directory=output, interval_s=1., walls=[])
    provenance = dict(directory=output / "provenance", effective=live_effective_config(
        plan=plan, strict_localization=declared(False, reason="reference-bound visual aperture"),
        wall_source="current_generation_region"))
    session = SingleArmSession(plan=plan, pump=pump, camera=camera, locks=locks, sink=sink,
                               output_dir=output, log=lambda msg: print(msg, flush=True), provenance=provenance,
                               protocol=protocol, controller=controller, reserves=reserves,
                               online_recognition=True, reviewed_model=model, model_sources=sources)
    return live.exit_code(session.run())


if __name__ == "__main__":
    raise SystemExit(main())
