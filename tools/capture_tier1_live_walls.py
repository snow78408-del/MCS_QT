"""Camera-only Tier 1 wall qualification helper (zero pump operations)."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.vision.camera_profiles import HIKROBOT_TIER1_GENERATION_PARAMETERS
from backend.vision.rectified_measurement import check_generation_wall_frames, normalize_generation_wall_frame
from backend.vision.rectified_roi import wall_separation_px
from tools.chip2_pancake_generation import qualify_walls
from tools.offline_sprint_io import digest, grayscale, read, write


def _draw_wall_overlay(
    gray: np.ndarray, walls: list[dict[str, float]], upstream_exclusion: Sequence[dict[str, float]] = (),
) -> np.ndarray:
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    h, w = gray.shape[:2]
    pts = []
    for line in walls:
        p1 = (int(round(line["x1"] * w)), int(round(line["y1"] * h)))
        p2 = (int(round(line["x2"] * w)), int(round(line["y2"] * h)))
        cv2.line(canvas, p1, p2, (0, 230, 255), 1, cv2.LINE_AA)
        pts.append((p1, p2))
    if len(pts) == 2:
        cv2.line(canvas, pts[0][0], pts[1][0], (0, 230, 255), 1, cv2.LINE_AA)
        cv2.line(canvas, pts[0][1], pts[1][1], (0, 230, 255), 1, cv2.LINE_AA)
    for line in upstream_exclusion:
        a = np.array([line["x1"] * w, line["y1"] * h])
        b = np.array([line["x2"] * w, line["y2"] * h])
        length = float(np.linalg.norm(b - a))
        for start in range(0, int(np.ceil(length)), 8):
            p, q = (tuple(np.rint(a + (b - a) * (value / length)).astype(int))
                    for value in (start, min(start + 4, length)))
            cv2.line(canvas, p, q, (255, 80, 210), 1, cv2.LINE_AA)
    return canvas


def _wall_extent(walls: list[dict[str, float]], left: float, right: float) -> list[dict[str, float]]:
    updated = []
    for line in walls:
        slope = (line["y2"] - line["y1"]) / (line["x2"] - line["x1"])
        updated.append(dict(x1=left, x2=right, y1=line["y1"] + slope * (left - line["x1"]),
                            y2=line["y1"] + slope * (right - line["x1"])))
    return updated


def qualify_and_write_live_walls(
    images: list[np.ndarray],
    *,
    output_dir: Path,
    prefix: str,
    optical_calibration: Path,
    camera_meta: dict,
    nominal_width_um: float = 50.0,
    width_tol_um: float = 3.0,
    registered_walls_path: Path | None = None,
    measurement_x_range_px: tuple[int, int] | None = None,
    registered_wall_shift_px: float = 0.0,
    upstream_pinch_margin_widths: float = 0.0,
    flow_direction: str = "right_to_left",
) -> dict:
    """Qualify unbiased inner walls from captured frames and write preflight artifacts."""
    if len(images) < 6:
        raise ValueError("At least 6 frames are required for independent odd/even wall qualification")
    optical = read(optical_calibration)
    factor = float(optical["pixel_to_micron"])
    grays = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img for img in images]
    if not np.isfinite(registered_wall_shift_px) or (registered_wall_shift_px and registered_walls_path is None):
        raise ValueError("A finite vertical seed shift requires registered walls")
    if (not np.isfinite(upstream_pinch_margin_widths) or upstream_pinch_margin_widths < 0
            or flow_direction not in {"right_to_left", "left_to_right"}):
        raise ValueError("Use a finite nonnegative inlet margin and a known flow direction")

    normalized = [normalize_generation_wall_frame(frame) for frame in grays]
    if registered_walls_path is None:
        verdict = qualify_walls(grays, factor, narrow_support=False)
        mode = "full_span"
        if verdict.get("status") != "centered":
            from tools.tier1_blind_1204_unbiased import independent_walls

            verdict = independent_walls(grays, bounds=((155, 425), (200, 400), (150, 560)))
            verdict["span_um"] = verdict["span_px"] * factor
            mode = "verified_axial_support"
        walls = verdict["effective_walls"]
    else:
        registered = read(registered_walls_path)
        walls = registered.get("effective_walls", [])
        if registered.get("status") != "centered" or registered.get("width_check_passed") is not True or len(walls) != 2:
            raise ValueError("Registered geometry must have qualified wall and width evidence")
        dy = registered_wall_shift_px / grays[0].shape[0]
        walls = [dict(line, y1=line["y1"] + dy, y2=line["y2"] + dy) for line in walls]
        mode = "registered_same_view_split_frame_recheck"

    height, width = grays[0].shape
    if measurement_x_range_px is not None:
        left, right = measurement_x_range_px
        if not 0 <= left < right < width or right - left < 36:
            raise ValueError("Measurement range must span at least 36 pixels inside the frame")
        walls = _wall_extent(walls, left / width, right / width)
        mode = "requested_extent_split_frame_recheck"
    margin_record = None
    excluded_walls = []
    if upstream_pinch_margin_widths > 0:
        span = wall_separation_px(width, height, walls)
        if span is None or not np.isfinite(span) or span <= 0:
            raise ValueError("A valid inner-wall separation is required for the inlet margin")
        before = (max(line["x1"] for line in walls), min(line["x2"] for line in walls))
        inset = upstream_pinch_margin_widths * span
        after = before
        if (before[1] - before[0]) * width - inset >= max(36, 6 * span):
            left, right = before
            if flow_direction == "right_to_left":
                after = (left, right - inset / width)
                excluded_walls = _wall_extent(walls, after[1], right)
            else:
                after = (left + inset / width, right)
                excluded_walls = _wall_extent(walls, left, after[0])
            walls = _wall_extent(walls, *after)
            mode = "upstream_margin_split_frame_recheck"
        margin_record = dict(flow_direction=flow_direction, upstream_pinch_margin_widths=upstream_pinch_margin_widths,
                             upstream_pinch_margin_applied=bool(excluded_walls),
                             x1_x2_before_px=[x * width for x in before],
                             x1_x2_after_px=[x * width for x in after])
    split_check = registered_walls_path is not None or measurement_x_range_px is not None or bool(excluded_walls)
    margin_widths_ok = True
    if split_check:
        halves = [check_generation_wall_frames(normalized[half::2], walls) for half in (0, 1)]
        verdict = dict(halves[1])
        if any(half["status"] != "centered" for half in halves):
            verdict.update(status="wall_evidence_unresolved")
        if verdict["span_px"] is not None:
            verdict["span_um"] = verdict["span_px"] * factor
        if excluded_walls:
            half_widths = [half["span_px"] * factor if half["span_px"] is not None else None for half in halves]
            margin_widths_ok = all(width is not None and abs(width - nominal_width_um) <= width_tol_um
                                   for width in half_widths)
            margin_record["split_half_widths_um"] = half_widths

    representative = next((frame for frame, prepared in reversed(list(zip(grays, normalized, strict=True)))
                           if check_generation_wall_frames([prepared], walls)["status"] == "centered"), None)
    if representative is None:
        verdict.update(status="wall_evidence_unresolved", reason="no_verified_representative_frame")
        representative = grays[-1]

    output_dir.mkdir(parents=True, exist_ok=True)
    frame_path = output_dir / f"{prefix}_wall_frame.png"
    meta_path = output_dir / f"{prefix}_wall_meta.json"
    walls_path = output_dir / f"{prefix}_walls.json"
    overlay_path = output_dir / f"{prefix}_walls_overlay.png"
    for path in (frame_path, meta_path, walls_path, overlay_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing preflight artifact: {path}")

    ok, png_buf = cv2.imencode(".png", representative)
    if not ok:
        raise RuntimeError("Failed to encode representative wall frame")
    raw_bytes = png_buf.tobytes()
    frame_path.write_bytes(raw_bytes)

    effective_walls = verdict.get("effective_walls") or []
    overlay = _draw_wall_overlay(representative, effective_walls, excluded_walls)
    ok_ov, ov_buf = cv2.imencode(".png", overlay)
    if ok_ov:
        overlay_path.write_bytes(ov_buf.tobytes())

    span_um = verdict.get("span_um")
    width_ok = (
        margin_widths_ok and span_um is not None
        and np.isfinite(span_um)
        and abs(float(span_um) - nominal_width_um) <= width_tol_um
    )
    qualified = verdict.get("status") == "centered" and width_ok

    walls_payload = dict(
        status=verdict.get("status"),
        qualification_mode=mode,
        effective_walls=effective_walls,
        span_px=verdict.get("span_px"),
        span_um=span_um,
        dy_px=verdict.get("dy_px"),
        width_check_passed=bool(width_ok),
        nominal_width_um=nominal_width_um,
        width_tol_um=width_tol_um,
        frames_used=len(grays),
        representative_frame=str(frame_path),
        representative_frame_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        overlay=str(overlay_path),
    )
    if registered_walls_path is not None:
        walls_payload["registered_walls_sha256"] = digest(registered_walls_path)
        walls_payload["registered_wall_seed_shift_px"] = registered_wall_shift_px
    if split_check:
        walls_payload["independent_half_checks"] = halves
    if measurement_x_range_px is not None:
        walls_payload["measurement_x_range_px"] = measurement_x_range_px
    if margin_record is not None:
        walls_payload.update(margin_record)
    write(walls_path, walls_payload)

    meta_payload = dict(
        camera=dict(camera_meta),
        optical_calibration=str(optical_calibration),
        scale_um_per_px=factor,
        frame_count=len(grays),
        representative_frame=str(frame_path),
        walls_file=str(walls_path),
    )
    write(meta_path, meta_payload)

    return dict(
        qualified=bool(qualified),
        status=verdict.get("status"),
        qualification_mode=mode,
        span_px=verdict.get("span_px"),
        span_um=span_um,
        dy_px=verdict.get("dy_px"),
        width_check_passed=bool(width_ok),
        walls_file=str(walls_path),
        wall_frame=str(frame_path),
        wall_metadata=str(meta_path),
        overlay=str(overlay_path),
    )


def _capture_camera_frames(camera_id: str, frames: int, exposure_us: float, gain: float, fps: float) -> tuple[list[np.ndarray], dict]:
    from backend.device_lock import DeviceLock, camera_lock_key
    from backend.vision.cameras.adapters.hikrobot_camera import HikrobotCameraAdapter

    matches = [item for item in HikrobotCameraAdapter.discover_devices()
               if item.unique_id == camera_id and item.available]
    if len(matches) != 1:
        raise RuntimeError(f"Camera unavailable or ambiguous: {camera_id!r}")
    adapter = HikrobotCameraAdapter()
    captured: list[np.ndarray] = []
    with DeviceLock(camera_lock_key(camera_id)):
        try:
            adapter.open(matches[0])
            adapter.set_feature("exposure", float(exposure_us))
            adapter.set_feature("gain", float(gain))
            adapter.set_feature("frame_rate", float(fps))
            readback_exp = float(adapter.get_feature("exposure"))
            readback_gain = float(adapter.get_feature("gain"))
            readback_fps = float(adapter.get_feature("frame_rate"))
            if abs(readback_exp - exposure_us) > max(0.4, exposure_us * 0.005):
                raise RuntimeError(f"Exposure readback {readback_exp} us does not match requested {exposure_us} us")
            adapter.start_stream()
            deadline = time.monotonic() + 8.0
            last_id = -1
            while len(captured) < frames and time.monotonic() < deadline:
                pkt = adapter.get_latest_frame()
                if pkt.valid and pkt.image is not None and int(pkt.frame_id or 0) != last_id:
                    last_id = int(pkt.frame_id or 0)
                    captured.append(pkt.image.copy())
                else:
                    time.sleep(0.015)
            if len(captured) < frames:
                raise RuntimeError(f"Only captured {len(captured)}/{frames} camera frames within timeout")
            h, w = captured[-1].shape[:2]
            meta = dict(
                camera_id=camera_id,
                backend="hikrobot",
                exposure_us=readback_exp,
                gain=readback_gain,
                frame_rate=readback_fps,
                width=int(w),
                height=int(h),
                pixel_format="Mono8",
            )
            return captured, meta
        finally:
            try:
                adapter.stop_stream()
            except Exception:
                pass
            try:
                adapter.close()
            except Exception:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--optical-calibration", required=True, type=Path)
    parser.add_argument("--camera", default="HIKROBOT:DIRECT:0")
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--exposure-us", type=float, default=float(HIKROBOT_TIER1_GENERATION_PARAMETERS["exposure"]))
    parser.add_argument("--gain", type=float, default=float(HIKROBOT_TIER1_GENERATION_PARAMETERS["gain"]))
    parser.add_argument("--fps", type=float, default=float(HIKROBOT_TIER1_GENERATION_PARAMETERS["frame_rate"]))
    parser.add_argument("--from-frames-dir", type=Path, help="Offline PNG directory for zero-hardware testing")
    parser.add_argument("--registered-walls", type=Path, help="Recheck already qualified geometry in the same view")
    parser.add_argument("--registered-wall-shift-px", type=float, default=0.0,
                        help="Vertical translation to seed a new independent check of registered walls")
    parser.add_argument("--upstream-pinch-margin-widths", type=float, default=0.0,
                        help="Exclude this many channel widths at the inlet (recommended 1.5)")
    parser.add_argument("--flow-direction", choices=("right_to_left", "left_to_right"), default="right_to_left")
    parser.add_argument("--measurement-x-range-px", type=int, nargs=2,
                        help="Verify the full requested axial measurement extent on both frame halves")
    args = parser.parse_args()
    if args.frames < 6 or args.frames > 60:
        parser.error("--frames must be between 6 and 60")
    if args.from_frames_dir is not None:
        paths = sorted(args.from_frames_dir.glob("*.png"))[: args.frames]
        images = [grayscale(p) for p in paths]
        h, w = images[-1].shape[:2]
        meta = dict(
            camera_id="offline_frames",
            backend="offline",
            exposure_us=args.exposure_us,
            gain=args.gain,
            frame_rate=args.fps,
            width=int(w),
            height=int(h),
            pixel_format="Mono8",
        )
    else:
        images, meta = _capture_camera_frames(args.camera, args.frames, args.exposure_us, args.gain, args.fps)
    summary = qualify_and_write_live_walls(
        images,
        output_dir=args.output_dir,
        prefix=args.prefix,
        optical_calibration=args.optical_calibration,
        registered_walls_path=args.registered_walls,
        measurement_x_range_px=tuple(args.measurement_x_range_px) if args.measurement_x_range_px is not None else None,
        registered_wall_shift_px=args.registered_wall_shift_px,
        upstream_pinch_margin_widths=args.upstream_pinch_margin_widths,
        flow_direction=args.flow_direction,
        camera_meta=meta,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
