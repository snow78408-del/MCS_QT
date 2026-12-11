"""Run Tier 1 simulation, recorded replay, or an explicitly authorized live campaign."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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


def parse_reference_schedule(
    spec: str | None, default_target_um: float, *, offset_from_um: float | None = None,
) -> ReferenceSchedule:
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
        target = float(parts[1].strip())
        if offset_from_um is not None:
            target = round(offset_from_um + target, 1)
        steps.append((float(parts[0].strip()), target))
    return ReferenceSchedule(tuple(steps))


def _live_reference_schedule(args, baseline_um: float | None) -> ReferenceSchedule:
    if args.schedule_offsets is not None:
        if baseline_um is None or args.confirmed_band is None or not args.schedule_offsets.strip():
            raise ValueError("--schedule-offsets requires an explicit shared baseline and --confirmed-band")
        schedule = parse_reference_schedule(args.schedule_offsets, args.target_um, offset_from_um=baseline_um)
        low, high = args.confirmed_band
        if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
            raise ValueError("--confirmed-band requires ordered finite positive diameter limits")
        if any(not low <= target <= high for _, target in schedule.steps):
            raise ValueError("Offset-derived targets must all lie in --confirmed-band")
    else:
        schedule = parse_reference_schedule(args.schedule, args.target_um)
    if (args.arm != "open_loop" and baseline_um is not None and not args.allow_hold_only_target
            and abs(schedule.steps[0][1] - baseline_um) < args.tolerance_um):
        raise ValueError("First live target must differ from the shared baseline by at least the tolerance. "
                         "Use --allow-hold-only-target for an intentional hold experiment")
    return schedule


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


def _error_details(exc: BaseException) -> dict[str, str]:
    return {"type": type(exc).__name__, "message": str(exc)}


def _shared_baseline(path: Path, chip: str, initial: FlowPair, sources: dict[str, str], *, last_valid: bool) -> float:
    baseline = read(path)
    allowed_status = {"completed", "baseline_rejected"} if last_valid else {"completed"}
    if (baseline.get("mode") != "live" or baseline.get("arm") != "open_loop"
            or baseline.get("chip") != chip or baseline.get("status") not in allowed_status
            or baseline.get("stop_verified") is not True or baseline.get("confirmed_restarts") != 0
            or any(baseline.get("sources", {}).get(name) != sha for name, sha in sources.items())):
        raise ValueError("Shared baseline requires a verified stopped fixed-flow live run from this chip and these inputs")
    for row in reversed(baseline.get("baseline", [])):
        if row.get("gate") != "accepted":
            continue
        audit = row.get("steady_anchor_audit") or {}
        window = row.get("window") or {}
        readback = window.get("flow_readback") or {}
        if readback.get("q1_ul_min") != initial.q1_ul_min or readback.get("q2_ul_min") != initial.q2_ul_min:
            continue
        if last_valid:
            diameter = window.get("median_um")
        elif audit.get("steady") is True and audit.get("valid_windows", 0) >= 5 and audit.get("duration_s", 0) >= 15:
            diameter = audit.get("median_um")
        else:
            continue
        if type(diameter) in (int, float) and math.isfinite(diameter) and diameter > 0:
            return diameter
    raise ValueError("Shared baseline lacks a valid measurement at the starting flow")


def _close_live_orchestrator(orchestrator, *, stop_pump: bool, campaign_stop_verified: bool) -> dict:
    cleanup_errors = {}
    if not stop_pump:
        # The vision adapter owns camera release. Full orchestrator stop would issue a pump stop.
        try:
            if orchestrator.vision_adapter is not None:
                orchestrator.vision_adapter.stop()
        except Exception as exc:
            cleanup_errors["vision_stop"] = _error_details(exc)
        return dict(stop_verified=None, stop_error=None, cleanup_errors=cleanup_errors)

    stop_problems = []
    already_ready = False
    if campaign_stop_verified:
        try:
            already_ready = orchestrator.get_shutdown_status()["ready"] is True
        except Exception as exc:
            stop_problems.append(f"{type(exc).__name__}: {exc}")
    if not already_ready:
        try:
            orchestrator.stop()
        except Exception as exc:
            stop_problems.append(f"{type(exc).__name__}: {exc}")
    verified = False
    try:
        shutdown = orchestrator.get_shutdown_status()
        verified = shutdown["ready"] is True
        if not verified:
            stop_problems.extend(shutdown.get("reasons") or ["External Tier 1 stop could not be verified"])
    except Exception as exc:
        stop_problems.append(f"{type(exc).__name__}: {exc}")
    finally:
        try:
            orchestrator.pump_service.disconnect()
        except Exception as exc:
            cleanup_errors["pump_disconnect"] = _error_details(exc)
    return dict(stop_verified=verified, stop_error=" | ".join(stop_problems) or None, cleanup_errors=cleanup_errors)


def _live_entry(args) -> int:
    from backend.vision.camera_profiles import HIKROBOT_TIER1_GENERATION_PARAMETERS
    from backend.vision.fixed_view import FixedDropletView
    from backend.vision.rectified_measurement import (
        check_generation_wall_frames, normalize_generation_wall_frame, precheck_wall_centering,
    )

    coverage_options = dict(fresh_frame_coverage=args.fresh_frame_coverage, min_fresh_frames=args.min_fresh_frames,
                            min_fresh_span_s=args.min_fresh_span_s, max_fresh_gap_s=args.max_fresh_gap_s,
                            min_fresh_valid_ratio=args.min_fresh_valid_ratio,
                            min_upstream_ribbon_reach=args.min_upstream_ribbon_reach)
    baseline_options = dict(steady_baseline_windows=args.steady_baseline_windows,
                            steady_baseline_min_duration_s=args.steady_baseline_min_duration_s,
                            steady_baseline_max_duration_s=args.steady_baseline_max_duration_s,
                            settle_after_start=args.settle_after_start)
    receipt = dict(chip=args.chip_id, arm=args.arm, mode="live", preflight_only=args.preflight_only,
                   lifecycle_stage="preflight", failed_stage=None, video_prepared=False, system_initialized=False,
                   pump_may_have_started=False, startup_error=None, stop_verified=None, stop_error=None,
                   raw_frame_archive=None, sources={}, max_elapsed_s=args.max_elapsed_s,
                   live_window_settings=coverage_options, live_baseline_settings=baseline_options)
    orchestrator = None
    archiver = None
    campaign = None
    next_stage = "preflight"
    try:
        source_fields = ("calibration", "optical_calibration", "wall_geometry", "wall_frame", "wall_metadata")
        required = (*source_fields, "pump_port", "camera", "camera_backend", "chip_id", "oil_ul", "water_ul")
        missing = ["--" + name.replace("_", "-") for name in required if getattr(args, name) is None]
        if missing:
            raise ValueError("Live preflight requires " + ", ".join(missing))
        for field in source_fields:
            path = getattr(args, field)
            receipt["sources"][str(path)] = digest(path)
        if not args.preflight_only and (not args.confirm_live_hardware or not args.confirmed_band or not args.safe_q1):
            raise ValueError("Live operation requires --confirm-live-hardware, --confirmed-band and --safe-q1")
        if (args.max_elapsed_s is not None
                and (not math.isfinite(args.max_elapsed_s) or args.max_elapsed_s <= 0)):
            raise ValueError("--max-elapsed-s must be finite and positive")
        if args.windows < 1 or not math.isfinite(args.poll_interval_s) or args.poll_interval_s <= 0:
            raise ValueError("Live windows and polling interval must be positive and finite")
        if not args.no_save_raw_frames and (not math.isfinite(args.raw_frame_interval_s) or args.raw_frame_interval_s <= 0):
            raise ValueError("Raw frame archive interval must be positive and finite")
        if (args.min_fresh_frames < 1 or not math.isfinite(args.min_fresh_span_s) or args.min_fresh_span_s < 0
                or not math.isfinite(args.max_fresh_gap_s) or args.max_fresh_gap_s <= 0
                or not 0 < args.min_fresh_valid_ratio <= 1
                or (args.min_upstream_ribbon_reach is not None and not 0 <= args.min_upstream_ribbon_reach <= 1)
                or args.baseline_attempts < 1 or args.steady_baseline_windows < 1
                or not math.isfinite(args.steady_baseline_min_duration_s) or args.steady_baseline_min_duration_s < 0
                or not math.isfinite(args.steady_baseline_max_duration_s) or args.steady_baseline_max_duration_s <= 0
                or args.steady_baseline_max_duration_s < args.steady_baseline_min_duration_s):
            raise ValueError("Invalid live fresh-frame, upstream ribbon or steady baseline limits")

        table = read(args.wall_geometry)
        walls = table if isinstance(table, list) else table.get("effective_walls", table.get("walls"))
        if isinstance(walls, dict):
            walls = walls.get("effective_walls")
        if not isinstance(walls, list) or len(walls) != 2:
            raise ValueError("Provide two registered normalized inner walls")
        allow_in_chip = bool(args.allow_in_chip_calibrated_live)
        candidate = Tier1Metrology.from_calibration_file(args.calibration, allow_unaccepted=args.preflight_only,
                                                        allow_in_chip_bias_observed=allow_in_chip)
        optical = read(args.optical_calibration)
        factor = optical.get("pixel_to_micron")
        meta = read(args.wall_metadata)
        exposure = meta.get("camera", meta).get("exposure_us")
        raw = grayscale(args.wall_frame)
        fixed_view = None
        walls_check = (precheck_wall_centering([raw], walls) if raw.ndim == 2
                       else {"status": "wall_evidence_unresolved"})
        if raw.ndim == 2 and walls_check["status"] == "wall_evidence_unresolved":
            live_check = check_generation_wall_frames([normalize_generation_wall_frame(raw)], walls)
            if live_check["status"] == "centered":
                walls_check = dict(live_check, verification_source="live_generation_wall_check")
        if args.fixed_view_patches is not None:
            if walls_check["status"] != "centered":
                raise ValueError("Fixed view requires a qualified reference frame")
            patches = [args.fixed_view_patches[:4], args.fixed_view_patches[4:]]
            fixed_view = FixedDropletView(raw, walls, patches)
            receipt["fixed_view_patches_px"] = patches
        initial = FlowPair(args.q1, args.q2)
        encoded = encoded_flow(initial)
        shared_baseline_um = args.shared_baseline_um
        if shared_baseline_um is not None:
            if not math.isfinite(shared_baseline_um) or shared_baseline_um <= 0:
                raise ValueError("--shared-baseline-um must be finite and positive")
            receipt["shared_baseline_source"] = "explicit_operator_value"
        if args.shared_baseline_last_valid and args.shared_baseline_receipt is None:
            raise ValueError("--shared-baseline-last-valid requires --shared-baseline-receipt")
        if args.shared_baseline_receipt is not None:
            shared_path = args.shared_baseline_receipt
            shared_baseline_um = _shared_baseline(shared_path, args.chip_id, encoded, receipt["sources"],
                                                  last_valid=args.shared_baseline_last_valid)
            receipt["shared_baseline_receipt"] = dict(path=str(shared_path), sha256=digest(shared_path),
                                                       median_um=shared_baseline_um, last_valid=args.shared_baseline_last_valid)
        schedule = _live_reference_schedule(args, shared_baseline_um)
        if shared_baseline_um is not None:
            receipt["shared_baseline_um"] = shared_baseline_um
        settings = Tier1Settings.fast_live(period_s=args.period_s, response_wait_s=args.response_wait_s,
                                           tolerance_um=args.tolerance_um, min_coverage=args.min_fresh_valid_ratio,
                                           immediate_nominal=not args.no_fast_nominal)
        hardware_and_reserve = (math.isfinite(args.oil_ul) and math.isfinite(args.water_ul)
                                and args.oil_ul >= OIL_RESERVE_UL + encoded.q1_ul_min * settings.period_s / 60.
                                and args.water_ul >= encoded.q2_ul_min * settings.period_s / 60.
                                and candidate.covers_flow(initial) and candidate.covers_flow(encoded))
        optical_verified = (type(factor) in (float, int) and candidate.scale_um_per_px is not None
                            and abs(factor / candidate.scale_um_per_px - 1.) <= .005
                            and bool(optical.get("calibration_id")))
        calibration_authorized = candidate.live_hardware_authorized(allow_in_chip_bias_observed=allow_in_chip)
        checks = dict(reserve_and_flows=hardware_and_reserve, optical_scale=optical_verified,
                      wall_centered=walls_check["status"] == "centered", exposure_matches=candidate.matches_exposure(exposure),
                      accepted_calibration=calibration_authorized)
        receipt.update(checks=checks, ready_for_hardware=all(checks.values()), schedule=list(schedule.steps),
                       control_period_s=settings.period_s, response_wait_s=settings.response_wait_s,
                       horizon_windows=settings.horizon_windows, min_window_coverage=settings.min_coverage)
        if args.preflight_only:
            if all(checks.values()):
                receipt["lifecycle_stage"] = "preflight_passed"
            write(args.output, dict(receipt, exposure_us=exposure, walls=walls_check,
                                    acceptance_status=candidate.acceptance_status,
                                    physical_diameter_validated=candidate.physical_diameter_validated,
                                    allow_in_chip_calibrated_live=allow_in_chip, poll_interval_s=args.poll_interval_s,
                                    immediate_nominal_on_target_change=settings.immediate_nominal_on_target_change,
                                    recommended_camera_parameters=HIKROBOT_TIER1_GENERATION_PARAMETERS,
                                    hardware_operations=0))
            return 0 if all(value for key, value in checks.items() if key != "accepted_calibration") else 2
        if not all(checks.values()) or not args.confirm_raw_review or not args.confirm_stop_path:
            raise ValueError("Live operation requires passing preflight with explicit raw-phase and stop-path review")
        support = tuple(sorted({encoded_flow(FlowPair(q, args.q2)) for q in args.safe_q1}, key=lambda f: f.q1_ul_min))
        if len(support) < 2 or encoded not in support or any(not candidate.covers_flow(flow) for flow in support):
            raise ValueError("Confirmed safe flows must include the initial setting and remain inside calibration applicability")
        lower, upper = args.confirmed_band
        authority = TargetAuthority((lower, upper), tuple((f, (lower, upper)) for f in support))
        receipt["lifecycle_stage"] = "preflight_passed"

        from backend.orchestrator.models import SystemConfig
        from backend.orchestrator.service import OrchestratorService

        next_stage = "video_prepared"
        prior = _prior(args.chip_id, candidate, support)
        controller = PriorGuidedRestartMPCController(grid_flows=support, authority=authority, prior=prior,
                                                     restart_model=RestartResidualModel(2., 12., rebound_amplitude_um=-1.2),
                                                     metrology=candidate, settings=settings, arm=args.arm)
        gates = Tier1LivePreflight(True, True, True, True, True)
        orchestrator = OrchestratorService()
        orchestrator.configure_tier1_metrology(candidate)
        if fixed_view is not None:
            orchestrator.vision_service.set_tier1_fixed_view(fixed_view)
        configuration = SystemConfig(target_diameter=schedule.steps[0][1], pixel_to_micron=factor,
                                     video_source_type="camera", video_source=args.camera,
                                     pump_port=args.pump_port, pump_address=args.pump_address, camera_backend=args.camera_backend,
                                     initial_q1=initial.q1_ul_min, initial_q2=initial.q2_ul_min, control_interval_ms=10000,
                                     recognition_roi=dict(enabled=True, wall_lines=walls, generation_measurement_enabled=True,
                                                          chip_depth_um=50., scale_validated=True),
                                     calibration=optical, camera_parameters=HIKROBOT_TIER1_GENERATION_PARAMETERS)
        orchestrator.configure(configuration)
        orchestrator.prepare_video()
        receipt.update(lifecycle_stage="video_prepared", video_prepared=True)
        next_stage = "camera_verified"
        deadline = time.monotonic() + 5.
        while time.monotonic() < deadline:
            camera_check = orchestrator.vision_service.tier1_camera_preflight()
            receipt["camera_preflight"] = camera_check
            if camera_check["wall_status"] == "centered" and candidate.matches_exposure(camera_check["exposure_us"]):
                break
            time.sleep(.1)
        else:
            raise RuntimeError("Actual camera wall or 80 µs exposure could not be verified")
        receipt["lifecycle_stage"] = "camera_verified"
        next_stage = "system_initialized"
        # Initialization can reach the pump and can fail after a partial transaction.
        receipt["pump_may_have_started"] = True
        orchestrator.initialize_system()
        receipt.update(lifecycle_stage="system_initialized", system_initialized=True)
        next_stage = "pump_started"
        if not args.no_save_raw_frames:
            frames_dir = args.raw_frames_dir or args.output.with_suffix(".raw_frames")
            archiver = RawFrameArchiver(orchestrator.vision_service.latest_raw_frame_copy, frames_dir,
                                        interval_s=args.raw_frame_interval_s)
            archiver.start()
        orchestrator.start_external_tier1(candidate, gates, allow_in_chip_bias_observed=allow_in_chip)
        receipt["lifecycle_stage"] = "pump_started"
        next_stage = "campaign_running"
        gateway = LiveOrchestratorGateway(orchestrator, initial_oil_ul=args.oil_ul, initial_water_ul=args.water_ul,
                                          flow_executor=orchestrator.execute_external_tier1,
                                          window_duration_s=settings.period_s, poll_interval_s=args.poll_interval_s,
                                          tier1_metrology=candidate,
                                          tier1_live_preflight=gates, **coverage_options)
        receipt["lifecycle_stage"] = "campaign_running"
        campaign = run_tier1_campaign(gateway, controller, schedule, chip_id=args.chip_id, windows=args.windows,
                                      mode="live", baseline_attempts=args.baseline_attempts,
                                      allow_in_chip_bias_observed=allow_in_chip,
                                      max_elapsed_s=args.max_elapsed_s, shared_baseline_um=shared_baseline_um,
                                      **baseline_options)
        receipt["lifecycle_stage"] = "completed"
    except (Exception, KeyboardInterrupt) as exc:
        receipt.update(failed_stage=next_stage, startup_error=_error_details(exc))
        print(f"Tier 1 {next_stage}: {type(exc).__name__}: {exc}", file=sys.stderr)
    finally:
        if orchestrator is not None:
            receipt.update(_close_live_orchestrator(
                orchestrator, stop_pump=receipt["system_initialized"] or receipt["pump_may_have_started"],
                campaign_stop_verified=bool(campaign and campaign.get("stop", {}).get("verified") is True),
            ))
        if archiver is not None:
            try:
                receipt["raw_frame_archive"] = archiver.stop()
            except Exception as exc:
                receipt["cleanup_errors"]["raw_frame_archive"] = _error_details(exc)

    if campaign is None:
        result = dict(receipt, status="startup_or_runtime_error", stop_reason="startup_or_runtime_error")
        # Rejected CLI values still need a valid JSON receipt, including nonfinite float tokens.
        for settings_dict in (result, coverage_options, baseline_options):
            for key, value in settings_dict.items():
                if isinstance(value, float) and not math.isfinite(value):
                    settings_dict[key] = str(value)
    else:
        result = {**campaign, **receipt}
        if receipt["stop_verified"] is not True or receipt["stop_error"] is not None:
            result.update(status="safe_stop_unverified", stop_reason="safe_stop_unverified", failed_stage="shutdown")
        elif receipt["cleanup_errors"]:
            result.update(status="startup_or_runtime_error", stop_reason="cleanup_error", failed_stage="shutdown")
    write(args.output, result)
    return 0 if result["status"] == "completed" else 2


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
    parser.add_argument("--fixed-view-patches", type=int, nargs=8, metavar="PX",
                        help="Two x y width height static patches outside the measurement band in --wall-frame")
    for name in ("pump-port","camera","camera-backend","chip-id"):
        parser.add_argument("--"+name)
    parser.add_argument("--pump-address",type=int,default=1)
    parser.add_argument("--oil-ul",type=float)
    parser.add_argument("--water-ul",type=float)
    parser.add_argument("--q1",type=float,default=50.)
    parser.add_argument("--q2",type=float,default=20.)
    parser.add_argument("--target-um",type=float,default=58.)
    schedule_args = parser.add_mutually_exclusive_group()
    schedule_args.add_argument("--schedule", type=str, default=None,
                        help="Multi-step reference schedule 't0:d0,t1:d1,...' (seconds:micrometres)")
    schedule_args.add_argument("--schedule-offsets",
                               help="Live schedule using offsets from the shared baseline, e.g. '0:+2,120:-2'")
    parser.add_argument("--allow-hold-only-target", action="store_true",
                        help="Allow an intentional first target within one tolerance of the shared baseline")
    parser.add_argument("--windows",type=int,default=12)
    parser.add_argument("--max-elapsed-s", type=float, default=None,
                        help="Stop before deciding on the first window starting at or beyond this elapsed time")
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
    parser.add_argument("--fresh-frame-coverage", action=argparse.BooleanOptionalAction, default=True,
                        help="Require qualified fresh recognition frame coverage in live mode")
    parser.add_argument("--min-fresh-frames", type=int, default=6)
    parser.add_argument("--min-fresh-span-s", type=float, default=1.5)
    parser.add_argument("--max-fresh-gap-s", type=float, default=0.8)
    parser.add_argument("--min-fresh-valid-ratio", type=float, default=0.75)
    parser.add_argument("--steady-baseline-windows", type=int, default=5)
    parser.add_argument("--steady-baseline-min-duration-s", type=float, default=15.0)
    parser.add_argument("--steady-baseline-max-duration-s", type=float, default=180.0)
    parser.add_argument("--settle-after-start", action="store_true",
                        help="Apply --response-wait-s to the first infusion before qualifying the live baseline")
    baseline_args = parser.add_mutually_exclusive_group()
    baseline_args.add_argument("--shared-baseline-receipt", type=Path,
                        help="Reuse the five-window anchor from this chip's completed live open-loop run")
    baseline_args.add_argument("--shared-baseline-um", type=float, help="Explicit shared baseline diameter in micrometres")
    parser.add_argument("--shared-baseline-last-valid", action="store_true",
                        help="Use the last accepted window in the shared baseline receipt when authorized")
    ribbon = parser.add_mutually_exclusive_group()
    ribbon.add_argument("--min-upstream-ribbon-reach", type=float, default=0.5)
    ribbon.add_argument("--no-upstream-ribbon-reach", dest="min_upstream_ribbon_reach",
                        action="store_const", const=None)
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
        return _live_entry(args)
    if (args.shared_baseline_receipt is not None or args.shared_baseline_last_valid
            or args.shared_baseline_um is not None or args.schedule_offsets is not None or args.allow_hold_only_target):
        parser.error("Shared baseline, offsets and hold authorization require --mode live")
    if args.max_elapsed_s is not None and (not math.isfinite(args.max_elapsed_s) or args.max_elapsed_s <= 0):
        parser.error("--max-elapsed-s must be finite and positive")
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
                                  args.generation_audit, pump, controller, max_elapsed_s=args.max_elapsed_s)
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
                               chip_id=chip_id, windows=windows, mode=mode, max_elapsed_s=args.max_elapsed_s)
    if args.capture:
        result["recorded_frames"] = gateway.frame_audit_log
        result["frame_manifest_sha256"] = digest(args.capture / "frame_manifest.ndjson")
    write(args.output, result)
    print(f"{result['status']}: {result['completed_windows']}/{windows} windows, {result['confirmed_restarts']} restarts")
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
