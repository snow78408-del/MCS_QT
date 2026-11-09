"""Headless live recognition/MPC validation through the production orchestrator.

Default check is device-free. --live --camera-only exercises the actual camera
and recognition workers without constructing a pump; --live requires a formal
MPC model and preserves all orchestrator measurement/transaction gates.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import hashlib
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.orchestrator.models import SystemConfig
from backend.orchestrator.service import OrchestratorService
from backend.orchestrator.vision_adapter import PipelineVisionService
from backend.pid_control.calibration import PlantCalibrationRecord
from backend.pid_control.config import PIDConfig
from backend.vision.rectified_roi import wall_separation_px
from frontend.vision_tuning_store import VisionTuningSettingsStore

PROFILE_KEYS = frozenset({"generation_phase_mode", "generation_phase_polarity",
                          "generation_phase_support_fraction", "generation_phase_intensity_scale"})


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_inputs(args) -> tuple[dict, dict, Any, Any, dict, float]:
    payload = read(args.settings)
    settings = payload.get("settings", payload.get("values", payload))
    wall_record = read(args.walls)
    walls = wall_record.get("walls", [])
    if len(walls) != 2:
        raise ValueError("exactly two reviewed wall lines required")
    for wall in walls:
        if any(not math.isfinite(float(wall[k])) or not 0 <= float(wall[k]) <= 1
               for k in ("x1", "x2", "y1", "y2")):
            raise ValueError("wall coordinates must be finite normalized coordinates")
    source = args.walls.parent / str(wall_record.get("source_image", ""))
    import cv2
    image = cv2.imread(str(source), 0)
    if image is None:
        raise ValueError("reviewed wall source image is required to derive scale")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    declared_hash = wall_record.get("source_sha256")
    if declared_hash and declared_hash != source_hash:
        raise ValueError("reviewed wall source SHA256 mismatch")
    confirmed = wall_record.get("manual_review_status") == "confirmed_by_user"
    if confirmed:
        if not declared_hash:
            raise ValueError("confirmed review requires a source SHA256")
        dimensions = (("reference_width_um", args.width_um), ("reference_depth_um", args.depth_um))
        for key, expected in dimensions:
            value = wall_record.get(key)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not math.isclose(value, expected, rel_tol=0., abs_tol=1e-9)):
                raise ValueError(f"reviewed {key} does not match requested geometry")
    span = wall_separation_px(image.shape[1], image.shape[0], walls)
    if span is None or span <= 1:
        raise ValueError("reviewed wall span unusable")
    detector, channel = VisionTuningSettingsStore(args.tuning)._decode(read(args.tuning))
    profile = read(args.profile)
    if not PROFILE_KEYS <= profile.keys():
        raise ValueError("current-view detector profile is incomplete")
    detector = replace(detector, **{k: profile[k] for k in PROFILE_KEYS})
    # Use the existing store validation; no profile flag grants control authority.
    VisionTuningSettingsStore(args.tuning)._validate_section(asdict(detector), type(detector)(), "detector")
    roi = dict(settings.get("recognition_roi", {}))
    roi.update(enabled=True, user_defined=True, wall_lines=walls,
               channel_calibration_enabled=True, channel_width_um=args.width_um,
               generation_channel_height_um=args.depth_um, generation_channel_width_um=args.width_um,
               chip_depth_um=args.depth_um, chip_depth_source="declared_chip_geometry",
               chip_depth_validated=confirmed, scale_validated=confirmed, generation_measurement_enabled=True)
    roi.pop("localization_enabled", None)
    roi.pop("strict_detection_localization", None)
    model_payload = read(args.model) if args.model else settings.get("plant_calibration", {})
    return settings, roi, detector, channel, dict(model_payload or {}), args.width_um / span


def check_model(payload: dict, *, settings: dict | None = None, width_um: float | None = None,
                depth_um: float | None = None) -> PlantCalibrationRecord:
    if not payload:
        raise ValueError("MPC_BLOCKED: no formal PlantCalibrationRecord selected")
    model = PlantCalibrationRecord.from_mapping(payload)
    if not model.authorized_for_mpc:
        raise ValueError("MPC_BLOCKED: selected model has no independent MPC qualification")
    if settings is not None:
        for key in ("plant_id", "chip_id", "fluid_id", "pump_model", "syringe_profile"):
            if not settings.get(key) or str(settings[key]) != str(getattr(model, key)):
                raise ValueError(f"MPC_BLOCKED: model {key} does not match current setup")
        for key, dimension in (("channel_width_um", width_um), ("channel_height_um", depth_um)):
            if dimension is None or not math.isclose(getattr(model, key), dimension, abs_tol=1e-9, rel_tol=0.):
                raise ValueError(f"MPC_BLOCKED: model {key} does not match current geometry")
    return model


def compact_recognition(rec) -> dict:
    data = asdict(rec)
    data.pop("frame_png_base64", None)
    data["snapshot_age_s"] = max(0., time.monotonic() - float(rec.capture_monotonic)) if rec.capture_monotonic else None
    return data


def delivery_upper(started_at: float, now: float | None = None) -> list[float]:
    # Charge initialization, all transactions and stopping at the budget ceilings.
    elapsed = max(0., (time.monotonic() if now is None else now) - started_at)
    return [100.5 * elapsed / 60., 25.5 * elapsed / 60.]


def poll(vision, *, output: Path, seconds: float, service=None, interval: float = .5,
         pump_started_at: float | None = None, delivery_cap_ul: float = 900.) -> dict:
    deadline = time.monotonic() + seconds
    stop = threading.Event()
    processed_count = 0
    last_frame_id = 0
    mpc_executed = False
    last_fresh = time.monotonic()
    with (output / "online_snapshots.ndjson").open("x", encoding="utf-8") as stream:
        while time.monotonic() < deadline and not (output / "STOP").exists():
            rec = vision.get_snapshot()
            record = {"observed_monotonic": time.monotonic(), "recognition": compact_recognition(rec),
                      "mpc_executed": False}
            if service is not None:
                system = service.get_snapshot()
                if pump_started_at is not None:
                    used = delivery_upper(pump_started_at)
                    record["conservative_delivery_upper_ul"] = used
                    if max(used) + 100.5 * .5 + 10 >= delivery_cap_ul:
                        raise RuntimeError("conservative delivery cap reached; stopping before reserve")
                control = system.control
                pump = system.pump_state
                command_observed = bool(
                    control is not None and pump is not None
                    and control.control_owner == "MPC"
                    and control.command_id > 0
                    and control.command_completed_monotonic > 0
                    and pump.last_update_ok
                )
                mpc_executed = mpc_executed or command_observed
                record["mpc_executed"] = mpc_executed
                record["mpc_command_observed"] = command_observed
                record.update(state=system.system_state.value, control=asdict(system.control),
                              pump=asdict(system.pump_state), safety=system.safety)
                if system.system_state.value in {"ERROR", "STOPPED"}:
                    raise RuntimeError(f"controller stopped: {system.message}")
            if rec.frame_id and rec.frame_id != last_frame_id:
                if last_frame_id and rec.frame_id < last_frame_id:
                    raise RuntimeError("online recognition frame identity regressed")
                last_frame_id = rec.frame_id
                processed_count += 1
                if rec.capture_monotonic and time.monotonic() - rec.capture_monotonic <= 5:
                    last_fresh = time.monotonic()
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                temporary = output / "latest.tmp.json"
                temporary.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False), encoding="utf-8")
                temporary.replace(output / "latest.json")
            if time.monotonic() - last_fresh > 15:
                raise RuntimeError("online recognition stalled: no fresh processed frame for15s")
            stop.wait(min(interval, max(0., deadline - time.monotonic())))
    return {"processed_frames_observed": processed_count, "mpc_executed": mpc_executed,
            "formal_target_success": False, "reason": "raw online evidence; confirm target windows separately"}


def execute(args, *, vision_factory=PipelineVisionService, service_factory=OrchestratorService,
            discover=None) -> dict:
    settings, roi, detector, channel, payload, factor = load_inputs(args)
    model = None
    if not args.camera_only:
        model = check_model(payload, settings=settings, width_um=args.width_um, depth_um=args.depth_um)  # Before discovery, factory creation or any IO.
    if not args.live:
        return {"device_io": False, "mpc_model_qualified": bool(model), "derived_scale_um_per_px": factor,
                "mode": "camera_only" if args.camera_only else "MPC"}
    args.output.mkdir(parents=True, exist_ok=False)
    vision = vision_factory(logger=lambda msg: print(msg, flush=True))
    service = None
    initializing_pump = False
    pump_started_at = None
    report = {}
    error = None
    try:
        vision.set_selected_backend(settings.get("camera_backend", "hikrobot"))
        vision.set_camera_parameters(settings.get("camera_parameters", {}))
        vision.set_recognition_roi(roi)
        vision.configure_detection_scale(args.target_um, factor)
        vision.configure_control_interval(int(settings.get("control_interval_ms", 10000)))
        vision.apply_tuning_config(detector, channel)
        if args.camera_only:
            # This diagnostic route cannot reach pump initialization or MPC.
            vision.set_localization_mode(strict=False, enabled=False,
                                         reason="camera-only current-view reviewed ROI; no control authority")
            vision.prepare_video("camera", settings["video_source"], factor)
            report = poll(vision, output=args.output, seconds=args.seconds)
        else:
            if discover is None:
                from backend.pump_hardware.discovery import discover_ts_pump
                discover = discover_ts_pump
            found = discover(preferred_port=args.port or settings.get("pump_port", ""))
            cfg = SystemConfig(args.target_um, factor, "camera", settings["video_source"],
                               50., 20.,
                               int(settings.get("control_interval_ms", 10000)), pump_port=found.port,
                               camera_backend=settings.get("camera_backend", "hikrobot"),
                               camera_parameters=settings.get("camera_parameters", {}), recognition_roi=roi,
                               calibration={}, plant_calibration=model.to_dict(), feedback_controller="MPC")
            service = service_factory(vision_service=vision, logger=lambda msg: print(msg, flush=True),
                                      pid_config=PIDConfig(q1_max=100., q2_max=25., total_flow_max=125.,
                                                           max_flow_change_per_cycle=1.))
            service.configure(cfg)
            service.prepare_video()
            initializing_pump = True
            pump_started_at = time.monotonic()
            service.initialize_system()
            service.start()
            report = poll(vision, output=args.output, seconds=args.seconds, service=service,
                          pump_started_at=pump_started_at, delivery_cap_ul=args.delivery_cap_ul)
    except BaseException as exc:
        error = exc
        report = {"error": repr(exc), "formal_target_success": False}
    finally:
        try:
            if initializing_pump:
                service.stop()
                report["conservative_delivery_upper_ul"] = delivery_upper(pump_started_at)
                final = service.get_snapshot()
                report["final_state"] = final.system_state.value
                report["safety"] = final.safety
                if final.system_state.value != "STOPPED":
                    raise RuntimeError("MPC stop not verified")
            else:
                vision.stop()
        except BaseException as cleanup:
            report["cleanup_error"] = repr(cleanup)
            error = cleanup
        (args.output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if error:
        raise RuntimeError(json.dumps(report, ensure_ascii=False)) from error
    return report


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--settings", type=Path, required=True)
    p.add_argument("--tuning", type=Path, required=True)
    p.add_argument("--walls", type=Path, required=True)
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--port", default="")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--live", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--camera-only", action="store_true")
    p.add_argument("--seconds", type=float, default=60.)
    p.add_argument("--delivery-cap-ul", type=float, default=900.)
    p.add_argument("--target-um", type=float, default=72.5)
    p.add_argument("--width-um", type=float, default=50.)
    p.add_argument("--depth-um", type=float, default=50.)
    return p


def main() -> int:
    p = parser(); args = p.parse_args()
    if args.live and args.check:
        p.error("--live and --check are mutually exclusive")
    if any(not math.isfinite(v) or v <= 0 for v in (args.seconds, args.width_um, args.depth_um, args.target_um)) or args.seconds > 300:
        p.error("positive finite dimensions/target and duration<=300s required")
    if not math.isfinite(args.delivery_cap_ul) or not 0 < args.delivery_cap_ul <= 900:
        p.error("delivery cap must be positive and <=900uL")
    try:
        print(json.dumps(execute(args), ensure_ascii=False), flush=True)
        return 0
    except (ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())

