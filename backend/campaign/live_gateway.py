"""Live & chronological-frame-replay BenchGateway implementations for campaign runners.

Provides:
1. ``ChronologicalFrameStream``: orders saved capture frames (e.g., PNGs indexed by
   ``frame_manifest.ndjson`` + ``registered_geometry.json`` or sorted image folders)
   into a strict monotonic slow-video stream, rectifying raw images along the
   registered channel walls.
2. ``MockTSPumpPlant``: deterministic stop-restart syringe pump simulator enforcing
   ``Q1 > Q2``, the fixed 0.2 uL/min encoding gap on requested/encoded/readback
   flows, 5-stage monotonic transaction timestamps, syringe reserve depletion, and
   programmable fault injection.
3. ``ReplayFrameBenchGateway``: ``BenchGateway`` coupling ``ChronologicalFrameStream``
   + real vision recognition + ``SpecialCaseGate`` + ``MockTSPumpPlant`` for
   end-to-end offline dry-runs and fault-injection drills with zero hardware ops.
4. ``LiveOrchestratorGateway``: thin production ``BenchGateway`` adapter wrapping
   the orchestrator's public interfaces (no direct serial/camera access).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import time
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from ..vision.plug_geometry import (DEFAULT_END_CORRECTION_WIDTHS, conditional_plug_metrology,
                                    equivalent_sphere_diameter_px)
from ..vision.rectified_measurement import precheck_wall_centering
from ..vision.rectified_roi import rectify_channel_frame
from ..vision.special_case_gate import SpecialCaseGateConfig, evaluate_special_case_gate
from .models import FlowPair, PumpTransactionRecord, WindowObservation
from .tier1_supervision import Tier1LivePreflight, Tier1Metrology


@dataclass(frozen=True, slots=True)
class SequencedFrame:
    """Single chronologically ordered frame from a saved capture sequence."""

    seq_index: int
    timestamp_s: float
    path: Path
    phase: str
    hardware_frame_id: int | None
    gray_rectified: np.ndarray
    source_sha256: str
    geometry_status: str = "pre_rectified_or_unspecified"


class ChronologicalFrameStream:
    """Load saved experiment frames in strict chronological order like a slow video."""

    def __init__(
        self,
        capture_dir: str | Path,
        *,
        phase_filter: Sequence[str] | None = None,
        stride: int = 1,
        max_frames: int | None = None,
        fallback_fps: float = 20.0,
        walls: Sequence[dict[str, Any]] | None = None,
        auto_center: bool = False,
        max_auto_shift_px: float = 5.0,
        expected_span_px_range: tuple[float, float] | None = None,
        phase_elapsed_range_s: tuple[float, float] | None = None,
    ) -> None:
        self.capture_dir = Path(capture_dir)
        if not self.capture_dir.exists():
            raise FileNotFoundError(f"Capture directory not found: {self.capture_dir}")
        if stride < 1:
            raise ValueError("stride must be >= 1")
        if phase_elapsed_range_s is not None:
            start_s, end_s = phase_elapsed_range_s
            if not 0 <= start_s < end_s or not math.isfinite(end_s):
                raise ValueError("A finite ordered elapsed-time interval is required")
        self._walls = list(walls) if walls is not None else self._load_registered_walls()
        self._entries = self._load_entries(
            phase_filter=phase_filter,
            stride=stride,
            max_frames=max_frames,
            fallback_fps=fallback_fps,
            phase_elapsed_range_s=phase_elapsed_range_s,
        )
        if not self._entries:
            raise ValueError(f"No readable chronological frames found under {self.capture_dir}")
        self._cursor = 0
        self.geometry_precheck = None
        if self._walls is not None:
            samples = [self._read_raw(entry["path"]) for entry in self._entries[:9]]
            self.geometry_precheck = precheck_wall_centering(
                [image for image, _ in samples], self._walls, auto_center=auto_center,
                max_auto_shift_px=max_auto_shift_px, expected_span_px_range=expected_span_px_range,
            )
            self.geometry_precheck["source_sha256"] = [digest for _, digest in samples]
            self._walls = self.geometry_precheck["effective_walls"]

    def _load_registered_walls(self) -> list[dict[str, Any]] | None:
        geom_path = self.capture_dir / "registered_geometry.json"
        if not geom_path.is_file():
            return None
        payload = json.loads(geom_path.read_text(encoding="utf-8-sig"))
        walls = payload.get("walls")
        if isinstance(walls, list) and len(walls) == 2:
            return walls
        return None

    def _load_entries(
        self,
        *,
        phase_filter: Sequence[str] | None,
        stride: int,
        max_frames: int | None,
        fallback_fps: float,
        phase_elapsed_range_s: tuple[float, float] | None,
    ) -> list[dict[str, Any]]:
        manifest_path = self.capture_dir / "frame_manifest.ndjson"
        entries: list[dict[str, Any]] = []
        allowed = set(phase_filter) if phase_filter is not None else None
        if manifest_path.is_file():
            for line in manifest_path.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                phase = str(row.get("phase", "unknown"))
                if allowed is not None and phase not in allowed:
                    continue
                if phase_elapsed_range_s is not None:
                    elapsed = row.get("elapsed_s")
                    if elapsed is None or not phase_elapsed_range_s[0] <= float(elapsed) < phase_elapsed_range_s[1]:
                        continue
                rel_img = row.get("image")
                if not rel_img:
                    continue
                img_path = self.capture_dir / str(rel_img)
                if not img_path.is_file():
                    continue
                ts = row.get("host_monotonic_s")
                if ts is None:
                    ts = row.get("elapsed_s", 0.0)
                entries.append(
                    {
                        "timestamp_s": float(ts),
                        "path": img_path,
                        "phase": phase,
                        "hardware_frame_id": row.get("hardware_frame_id"),
                    }
                )
            entries.sort(key=lambda r: (r["timestamp_s"], r["hardware_frame_id"] or 0, r["path"].name))
        else:
            frames_dir = self.capture_dir / "frames" if (self.capture_dir / "frames").is_dir() else self.capture_dir
            files = sorted(
                p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".npy"}
            )
            dt = 1.0 / max(fallback_fps, 0.1)
            for idx, img_path in enumerate(files):
                if phase_elapsed_range_s is not None and not phase_elapsed_range_s[0] <= idx * dt < phase_elapsed_range_s[1]:
                    continue
                entries.append(
                    {
                        "timestamp_s": idx * dt,
                        "path": img_path,
                        "phase": "folder_sequence",
                        "hardware_frame_id": idx,
                    }
                )

        if stride > 1:
            entries = entries[::stride]
        if max_frames is not None:
            entries = entries[:max_frames]
        # Re-zero timestamps cleanly while preserving exact relative spacing.
        if entries:
            t0 = entries[0]["timestamp_s"]
            for row in entries:
                row["rel_timestamp_s"] = row["timestamp_s"] - t0
        return entries

    @property
    def total_frames(self) -> int:
        return len(self._entries)

    @property
    def walls(self) -> list[dict[str, Any]] | None:
        return list(self._walls) if self._walls is not None else None

    def reset(self) -> None:
        self._cursor = 0

    @staticmethod
    def _read_raw(path: Path) -> tuple[np.ndarray, str]:
        import io

        raw_bytes = path.read_bytes()
        if path.suffix.lower() == ".npy":
            raw = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
            if raw.ndim != 2:
                raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        else:
            raw = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise ValueError(f"Failed to decode frame image: {path}")
        return raw, hashlib.sha256(raw_bytes).hexdigest()

    def next_frame(self, *, wrap: bool = True) -> SequencedFrame:
        if self._cursor >= len(self._entries):
            if not wrap:
                raise StopIteration("Chronological frame stream exhausted")
            self._cursor = 0
        idx = self._cursor
        self._cursor += 1
        entry = self._entries[idx]
        path: Path = entry["path"]
        raw, digest = self._read_raw(path)
        rectified = rectify_channel_frame(raw, self._walls) if self._walls is not None else raw
        if rectified is None:
            raise ValueError(f"Failed to rectify frame using registered walls: {path}")
        return SequencedFrame(
            seq_index=idx,
            timestamp_s=float(entry["rel_timestamp_s"]),
            path=path,
            phase=str(entry["phase"]),
            hardware_frame_id=entry["hardware_frame_id"],
            gray_rectified=np.asarray(rectified, dtype=np.uint8),
            source_sha256=digest,
            geometry_status=self.geometry_precheck['status'] if self.geometry_precheck else "pre_rectified_or_unspecified",
        )

    def export_slow_video(self, output_mp4: str | Path, *, fps: float = 10.0, max_frames: int = 200) -> dict[str, Any]:
        """Synthesize a chronological slow-video MP4 (outside repo) for visual inspection."""
        out_path = Path(output_mp4)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.reset()
        first = self.next_frame(wrap=False)
        h, w = first.gray_rectified.shape[:2]
        # Upscale vertically by 3x for human-readable review strip video.
        out_h = max(h * 3, 64)
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, out_h))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for {out_path}")
        written = 0
        try:
            for i in range(min(max_frames, self.total_frames)):
                frame = first if i == 0 else self.next_frame(wrap=False)
                bgr = cv2.cvtColor(frame.gray_rectified, cv2.COLOR_GRAY2BGR)
                resized = cv2.resize(bgr, (w, out_h), interpolation=cv2.INTER_NEAREST)
                writer.write(resized)
                written += 1
        finally:
            writer.release()
            self.reset()
        return {"output_mp4": str(out_path), "frames_written": written, "fps": float(fps), "shape": [out_h, w]}


def encode_ts_pump_flow(flow_ul_min: float) -> float:
    """Exact TS syringe pump rate quantization (10000 / round(10000 / q))."""
    if not math.isfinite(flow_ul_min) or flow_ul_min <= 0.0:
        raise ValueError("flow_ul_min must be finite and positive")
    divisor = round(10000.0 / flow_ul_min)
    if divisor <= 0:
        raise ValueError("Flow cannot be encoded as a positive TS pump period")
    return 10000.0 / divisor


class MockTSPumpPlant:
    """Deterministic TS stop-restart syringe pump simulator with fault injection."""

    def __init__(
        self,
        *,
        initial_flow: FlowPair = FlowPair(40.0, 20.0),
        oil_volume_ul: float = 5000.0,
        water_volume_ul: float = 5000.0,
        fail_stop_verify: bool = False,
        fail_next_write: bool = False,
        readback_bias_q1: float = 0.0,
    ) -> None:
        self._flow = initial_flow
        self._oil_ul = float(oil_volume_ul)
        self._water_ul = float(water_volume_ul)
        self.fail_stop_verify = fail_stop_verify
        self.fail_next_write = fail_next_write
        self.readback_bias_q1 = float(readback_bias_q1)
        self._clock_s = 0.0
        self._epoch_id = 0
        self._tx_count = 0
        self.stopped = False

    @property
    def current_flow(self) -> FlowPair:
        return self._flow

    @property
    def epoch_id(self) -> int:
        return self._epoch_id

    @property
    def clock_s(self) -> float:
        return self._clock_s

    def remaining_volume_ul(self) -> tuple[float, float]:
        return (self._oil_ul, self._water_ul)

    def advance_time(self, dt_s: float) -> None:
        if dt_s < 0.0:
            raise ValueError("dt_s must be non-negative")
        self._clock_s += dt_s
        if not self.stopped:
            self._oil_ul = max(0.0, self._oil_ul - self._flow.q1_ul_min * (dt_s / 60.0))
            self._water_ul = max(0.0, self._water_ul - self._flow.q2_ul_min * (dt_s / 60.0))

    def apply_flow(self, requested: FlowPair, *, kind: str) -> PumpTransactionRecord:
        self._tx_count += 1
        tx_id = f"mock-tx-{self._tx_count:04d}"
        encoded = FlowPair(
            q1_ul_min=encode_ts_pump_flow(requested.q1_ul_min),
            q2_ul_min=encode_ts_pump_flow(requested.q2_ul_min),
        )
        t0 = self._clock_s + 0.1
        t1 = t0 + 0.4
        t2 = t1 + 0.5
        t3 = t2 + 0.3
        t4 = t3 + 0.5
        self._clock_s = t4

        if self.fail_next_write:
            self.fail_next_write = False
            return PumpTransactionRecord(
                transaction_id=tx_id,
                kind=kind,
                requested=requested,
                encoded=encoded,
                readback=self._flow,
                ok=False,
                stop_started_s=t0,
                stop_verified_s=t1,
                params_verified_s=None,
                start_called_s=None,
                run_verified_s=None,
                error="injected_write_readback_failure",
            )

        try:
            readback = FlowPair(encoded.q1_ul_min + self.readback_bias_q1, encoded.q2_ul_min)
        except ValueError:
            readback = None
        if readback is None or not readback.matches(encoded):
            self.stopped = True
            return PumpTransactionRecord(tx_id, kind, requested, encoded, self._flow, False,
                                         t0, t1, None, None, None, "invalid_or_mismatched_mock_readback")
        self._flow = readback
        self._epoch_id += 1
        self.stopped = False
        return PumpTransactionRecord(
            transaction_id=tx_id,
            kind=kind,
            requested=requested,
            encoded=encoded,
            readback=readback,
            ok=True,
            stop_started_s=t0,
            stop_verified_s=t1,
            params_verified_s=t2,
            start_called_s=t3,
            run_verified_s=t4,
        )

    def verify_stop(self) -> dict[str, Any]:
        self._clock_s += 0.5
        if self.fail_stop_verify:
            return {
                "verified": False,
                "timestamp_s": self._clock_s,
                "reason": "injected_stop_verification_failure",
            }
        self.stopped = True
        return {
            "verified": True,
            "timestamp_s": self._clock_s,
            "reason": "mock_rse_all_channels_stopped",
        }


def plug_lengths_to_conditional_diameters_um(
    intervals: Sequence[Sequence[float]],
    channel_span_px: float,
    channel_width_um: float = 50.0,
    *, channel_height_um: float | None = None, volume_correction_factor: float = 1.0,
) -> list[float]:
    """Convert native pixel intervals to conditional equivalent sphere diameters (um)."""
    if not math.isfinite(channel_span_px) or channel_span_px <= 0.0:
        raise ValueError("Finite positive channel_span_px required")
    height = channel_width_um if channel_height_um is None else channel_height_um
    conditional_plug_metrology(channel_width_um, height, volume_correction_factor)
    scale = channel_width_um / channel_span_px
    out: list[float] = []
    for a, b in intervals:
        length_um = (float(b) - float(a)) * scale
        if math.isfinite(length_um) and length_um > DEFAULT_END_CORRECTION_WIDTHS * channel_width_um:
            out.append(equivalent_sphere_diameter_px(length_um, height, channel_width_um, volume_correction_factor))
    return out


def tier1_frame_diameters(
    measurement: dict, metrology: Tier1Metrology, flow: FlowPair, *, plug_indices: tuple[int, ...] | None = None,
) -> list[float]:
    """Use complete apparent lengths from this frame, never an old diameter average."""
    flags = measurement.get("complete_plug_flags", ())
    lengths = measurement.get("plug_lengths_um", ())
    if metrology.scale_um_per_px is not None and measurement.get("plug_lengths_px"):
        evidence = measurement.get("scale") or {}
        scale = metrology.scale_um_per_px
        if evidence.get("source") == "calibration_file":
            measured = evidence.get("um_per_px")
            if type(measured) not in (float, int) or not math.isclose(measured, scale, rel_tol=.005):
                return []
            scale = measured
        lengths = [length * scale for length in measurement["plug_lengths_px"]]
    elif metrology.scale_um_per_px is not None:
        scale = (measurement.get("scale") or {}).get("um_per_px")
        if type(scale) not in (float, int) or not math.isclose(scale, metrology.scale_um_per_px, rel_tol=.005):
            return []
    if len(flags) != len(lengths):
        return []
    result = []
    for index in range(len(lengths)) if plug_indices is None else plug_indices:
        length, complete = lengths[index], flags[index]
        if complete is not True or type(length) not in (float, int) or not math.isfinite(length) or length <= 0:
            continue
        try:
            result.append(metrology.diameter_um(length, flow))
        except ValueError:
            continue
    return result


class ReplayFrameBenchGateway:
    """Offline BenchGateway running real saved frames + vision + SpecialCaseGate + MockTSPumpPlant."""

    def __init__(
        self,
        stream: ChronologicalFrameStream,
        pump: MockTSPumpPlant,
        frame_analyzer: Callable[[np.ndarray], dict[str, Any]],
        *,
        channel_width_um: float = 50.0,
        channel_height_um: float | None = None,
        volume_correction_factor: float = 1.0,
        frames_per_window: int = 5,
        window_duration_s: float = 10.0,
        gate_config: SpecialCaseGateConfig | None = None,
        inject_occluded_window_indices: Sequence[int] = (),
        flow_diameter_shift_um_per_ul: float = 0.0,
        reference_flow_q1: float = 40.0,
        reviewed_optical_intervals: bool = False,
        tier1_metrology: Tier1Metrology | None = None,
    ) -> None:
        self.stream = stream
        self.pump = pump
        self.frame_analyzer = frame_analyzer
        self.channel_width_um = float(channel_width_um)
        self.channel_height_um = self.channel_width_um if channel_height_um is None else float(channel_height_um)
        self.metrology = conditional_plug_metrology(self.channel_width_um, self.channel_height_um, volume_correction_factor)
        self.frames_per_window = int(frames_per_window)
        self.window_duration_s = float(window_duration_s)
        self.gate_config = gate_config or SpecialCaseGateConfig()
        self._occluded_windows = set(inject_occluded_window_indices)
        self._flow_shift = float(flow_diameter_shift_um_per_ul)
        self._ref_q1 = float(reference_flow_q1)
        self._reviewed_optical_intervals = reviewed_optical_intervals
        self._tier1_metrology = tier1_metrology
        if tier1_metrology is not None:
            from ..vision.kymograph_guard import KymographTemporalGuard

            self._tier1_temporal = KymographTemporalGuard()
        self._window_index = 0
        self.frame_audit_log: list[dict[str, Any]] = []

    def current_flow(self) -> FlowPair:
        return self.pump.current_flow

    def remaining_volume_ul(self) -> tuple[float, float]:
        return self.pump.remaining_volume_ul()

    def apply_flow(self, flow: FlowPair, *, kind: str) -> PumpTransactionRecord:
        return self.pump.apply_flow(flow, kind=kind)

    def verify_stop(self) -> dict[str, Any]:
        return self.pump.verify_stop()

    def observe_window(self) -> WindowObservation:
        self._window_index += 1
        t_start = self.pump.clock_s
        self.pump.advance_time(self.window_duration_s)
        t_end = self.pump.clock_s

        valid_frames = 0
        diameters: list[float] = []
        special_counts: dict[str, int] = {}
        deep_wakeups = 0
        frame_hashes: list[str] = []
        wall_statuses: set[str] = set()
        static_artifact = optical_fault = False
        filament_frames = 0

        inject_occluded = self._window_index in self._occluded_windows
        for _ in range(self.frames_per_window):
            sf = self.stream.next_frame(wrap=True)
            frame_hashes.append(sf.source_sha256)
            wall_statuses.add(sf.geometry_status)
            if sf.geometry_status in {"geometry_offset_unresolved", "wall_evidence_unresolved"}:
                special_counts[sf.geometry_status] = special_counts.get(sf.geometry_status, 0) + 1
                self.frame_audit_log.append(dict(window_index=self._window_index, source=str(sf.path),
                                                 source_sha256=sf.source_sha256,
                                                 geometry_status=sf.geometry_status, metrology=dict(self.metrology)))
                continue
            gray = np.full_like(sf.gray_rectified, 128) if inject_occluded else sf.gray_rectified
            analysis = {} if inject_occluded and self._reviewed_optical_intervals else self.frame_analyzer(gray)
            if self._reviewed_optical_intervals:
                intervals = analysis.get("intervals", ()) if analysis.get("frame_status") == "reviewed_optical_candidates" else ()
                clean = [(float(a), float(b)) for a, b in intervals if 0. < a < b < gray.shape[1] - 1]
                gate = dict(size_feedback_eligible_intervals=clean, clean_bypass_count=0,
                            deep_review_triggered_count=analysis.get("model_calls", {}).get("dino_candidates", 0),
                            category_counts={}, measurement_path="reviewed_archived_optical_chain")
            else:
                gate = evaluate_special_case_gate(
                    gray, analysis.get("candidates", []), cnn_prob_native=analysis.get("cnn_prob_native"),
                    ignored_ranges=analysis.get("ignored_ranges", ()), config=self.gate_config,
                )
            deep_wakeups += int(gate["deep_review_triggered_count"])
            for k, v in gate["category_counts"].items():
                special_counts[k] = special_counts.get(k, 0) + int(v)
            clean_intervals = gate["size_feedback_eligible_intervals"]
            span_px = float(max(gray.shape[0] - 1, 1))
            if self._tier1_metrology is None:
                frame_diams = plug_lengths_to_conditional_diameters_um(
                    clean_intervals, span_px, channel_width_um=self.channel_width_um,
                    channel_height_um=self.channel_height_um,
                    volume_correction_factor=self.metrology['volume_correction_factor'],
                )
            else:
                temporal = self._tier1_temporal.update(gray, clean_intervals,
                                                        cnn_prob_native=analysis.get("cnn_prob_native"))
                static_artifact |= bool(temporal["rejected_stationary_intervals"])
                optical_fault |= bool(gate["category_counts"].get("occlusion_or_low_snr", 0))
                filament_frames += int(bool(gate["category_counts"].get("unbroken_filament", 0)
                                            or temporal["upstream_continuous_jetting_detected"]))
                frame_diams = []
                for a, b in temporal["accepted_intervals"]:
                    apparent = (b - a) * self._tier1_metrology.width_um / span_px
                    try:
                        frame_diams.append(self._tier1_metrology.diameter_um(apparent, self.pump.current_flow))
                    except ValueError:
                        # A rejected physical interval contributes to the coverage denominator.
                        continue
            if frame_diams:
                valid_frames += 1
                shift = self._flow_shift * (self.pump.current_flow.q1_ul_min - self._ref_q1)
                diameters.extend(d + shift for d in frame_diams)
            self.frame_audit_log.append(
                {
                    "window_index": self._window_index,
                    "source": str(sf.path),
                    "seq_index": sf.seq_index,
                    "source_sha256": sf.source_sha256,
                    "inject_occluded": inject_occluded,
                    "clean_bypass_count": gate["clean_bypass_count"],
                    "deep_review_triggered_count": gate["deep_review_triggered_count"],
                    "frame_median_um": float(median(frame_diams)) if frame_diams else None,
                    "geometry_status": sf.geometry_status,
                    "measurement_path": gate.get("measurement_path", "special_case_gate"),
                    "metrology": dict(self.metrology),
                }
            )

        geometry_failure = next((key for key in ("geometry_offset_unresolved", "wall_evidence_unresolved")
                                 if special_counts.get(key)), None)
        if geometry_failure:
            regime, quality = "undetermined", geometry_failure
        elif inject_occluded or (special_counts.get("occlusion_or_low_snr", 0) > 0 and valid_frames == 0):
            regime = "occluded"
            quality = "rejected"
        elif special_counts.get("unbroken_filament", 0) > 0 and valid_frames == 0:
            regime = "unbroken_filament"
            quality = "rejected"
        elif valid_frames >= max(1, int(math.ceil(0.6 * self.frames_per_window))) and diameters:
            regime = "complete_droplet"
            quality = "accepted"
        else:
            regime = "undetermined"
            quality = "unresolved"

        mean_val = float(np.mean(diameters)) if diameters else None
        med_val = float(median(diameters)) if diameters else None
        cv_val = (float(np.std(diameters) / mean_val * 100.0) if (diameters and mean_val and mean_val > 0.0) else None)
        tier1_evidence = None
        if self._tier1_metrology is not None:
            tier1_evidence = self._tier1_metrology.evidence(
                wall_status="centered" if wall_statuses == {"centered"} else "wall_evidence_unresolved",
                static_artifact=static_artifact, optical_fault=optical_fault or inject_occluded,
                source_frames=tuple(frame_hashes),
            )
        return WindowObservation(
            epoch=self.pump.epoch_id,
            window_index=self._window_index,
            source_start_s=t_start,
            source_end_s=t_end,
            valid_frames=valid_frames,
            expected_frames=self.frames_per_window,
            mean_um=mean_val,
            median_um=med_val,
            cv_percent=cv_val,
            regime_label=regime,
            measurement_quality=quality,
            flow_readback=self.pump.current_flow,
            metrology=tier1_evidence if tier1_evidence is not None else dict(self.metrology),
            filament_frame_fraction=filament_frames / self.frames_per_window if tier1_evidence is not None else None,
        )


def _upstream_ribbon_reach(guard: dict) -> float | None:
    reach = guard.get("upstream_ribbon_reach")
    return float(reach) if type(reach) in (int, float) and 0 <= reach <= 1 else None


class LiveOrchestratorGateway:
    """Production BenchGateway adapter delegating exclusively to orchestrator public APIs.

    Does not touch serial ports, cameras, or GUI threads directly. Intended for
    prospective bench campaigns once hardware is connected.
    """

    def __init__(
        self,
        orchestrator: Any,
        *,
        initial_oil_ul: float,
        initial_water_ul: float,
        flow_executor: Callable[..., dict[str, Any]],
        window_duration_s: float = 10.0,
        poll_interval_s: float = 0.25,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        tier1_metrology: Tier1Metrology | None = None,
        wall_status_provider: Callable[[], str] | None = None,
        special_case_checker: Callable[[Any], dict[str, Any]] | None = None,
        tier1_live_preflight: Tier1LivePreflight | None = None,
        fresh_frame_coverage: bool = False,
        min_fresh_frames: int = 5,
        min_fresh_span_s: float = 1.5,
        max_fresh_gap_s: float = 0.8,
        min_fresh_valid_ratio: float = 0.9,
        min_upstream_ribbon_reach: float | None = None,
    ) -> None:
        self._orch = orchestrator
        self._flow_executor = flow_executor
        self._window_duration_s = float(window_duration_s)
        self._poll_interval_s = float(poll_interval_s)
        self._oil_ul = float(initial_oil_ul)
        self._water_ul = float(initial_water_ul)
        if not all(
            math.isfinite(value) and value > 0.0
            for value in (self._window_duration_s, self._poll_interval_s, self._oil_ul, self._water_ul)
        ):
            raise ValueError("Positive window times and available oil and water volumes are required")
        if (type(min_fresh_frames) is not int or min_fresh_frames < 1
                or not math.isfinite(min_fresh_span_s) or min_fresh_span_s < 0
                or not math.isfinite(max_fresh_gap_s) or max_fresh_gap_s <= 0
                or not 0 < min_fresh_valid_ratio <= 1):
            raise ValueError("Invalid fresh recognition coverage limits")
        if min_upstream_ribbon_reach is not None and not 0 <= min_upstream_ribbon_reach <= 1:
            raise ValueError("Upstream ribbon reach threshold must be between zero and one")
        self._fresh_frame_coverage = fresh_frame_coverage
        self._min_fresh_frames = min_fresh_frames
        self._min_fresh_span_s = min_fresh_span_s
        self._max_fresh_gap_s = max_fresh_gap_s
        self._min_fresh_valid_ratio = min_fresh_valid_ratio
        self._min_upstream_ribbon_reach = min_upstream_ribbon_reach
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._epoch_id = 0
        self._window_index = 0
        self._tx_counter = 0
        self._last_frame: tuple[str, int, int] | None = None
        self._tier1_metrology = tier1_metrology
        self._wall_status_provider = wall_status_provider
        self._special_case_checker = special_case_checker
        self._tier1_live_preflight = tier1_live_preflight
        self._run_flow: FlowPair | None = None
        self._stopped = False
        self._epoch_started_s = self._clock()
        self._reserve_updated_s = self._epoch_started_s

    def require_tier1_live_preflight(
        self,
        metrology: Tier1Metrology,
        *,
        allow_in_chip_bias_observed: bool = False,
    ) -> None:
        if (
            self._tier1_metrology != metrology
            or not metrology.live_hardware_authorized(
                allow_in_chip_bias_observed=allow_in_chip_bias_observed
            )
            or self._tier1_live_preflight is None
        ):
            raise ValueError("Live Tier 1 requires the accepted archive and a documented preflight")
        self._tier1_live_preflight.require()

    @staticmethod
    def _verified_flow(snapshot: Any) -> FlowPair:
        pump = snapshot.pump_state
        if (
            pump is None or not pump.connected or not pump.comm_established or not pump.running
            or pump.q1_actual is None or pump.q2_actual is None
        ):
            raise RuntimeError("Running pump parameter readback is unavailable")
        return FlowPair(float(pump.q1_actual), float(pump.q2_actual))

    def current_flow(self) -> FlowPair:
        flow = self._verified_flow(self._orch.get_snapshot())
        self._run_flow = flow
        return flow

    def _deduct_reserve(self, q1: float, q2: float) -> None:
        now = self._clock()
        dt_min = max(0.0, now - self._reserve_updated_s) / 60.0
        self._reserve_updated_s = now
        self._oil_ul = max(0.0, self._oil_ul - q1 * dt_min)
        self._water_ul = max(0.0, self._water_ul - q2 * dt_min)

    def remaining_volume_ul(self) -> tuple[float, float]:
        if not self._stopped:
            flow = self.current_flow()
            self._deduct_reserve(flow.q1_ul_min, flow.q2_ul_min)
        return (self._oil_ul, self._water_ul)

    def apply_flow(self, flow: FlowPair, *, kind: str) -> PumpTransactionRecord:
        self._tx_counter += 1
        tx_id = f"live-tx-{self._tx_counter:04d}"
        encoded = FlowPair(encode_ts_pump_flow(flow.q1_ul_min), encode_ts_pump_flow(flow.q2_ul_min))
        prior = self.current_flow()
        if self._tier1_metrology is not None and not (
                self._tier1_metrology.covers_flow(flow) and self._tier1_metrology.covers_flow(encoded)):
            return PumpTransactionRecord(tx_id, kind, flow, encoded, prior, False,
                                         error="Requested flow is outside the calibrated domain")
        self._deduct_reserve(prior.q1_ul_min, prior.q2_ul_min)
        receipt = self._flow_executor(flow.q1_ul_min, flow.q2_ul_min, kind=kind)
        self._deduct_reserve(max(prior.q1_ul_min, encoded.q1_ul_min), max(prior.q2_ul_min, encoded.q2_ul_min))
        error = receipt.get("error")
        rb = receipt.get("readback")
        readback = prior
        if rb is not None:
            try:
                readback = FlowPair(*map(float, rb))
            except (TypeError, ValueError):
                error = "Invalid pump readback"
        stamps = {
            name: receipt.get(name)
            for name in ("stop_started_s", "stop_verified_s", "params_verified_s", "start_called_s", "run_verified_s")
        }
        ok = bool(receipt.get("ok")) and rb is not None and not error
        if ok and not readback.matches(encoded, tol_ul_min=0.05):
            ok, error = False, "Pump readback does not match encoded settings"
        if ok and any(value is None for value in stamps.values()):
            ok, error = False, "Incomplete pump transaction timestamps"
        tx = PumpTransactionRecord(
            transaction_id=tx_id,
            kind=kind,
            requested=flow,
            encoded=encoded,
            readback=readback,
            ok=ok,
            error=None if ok else error or "Unverified campaign flow transaction",
            **stamps,
        )
        if tx.ok:
            self._epoch_id += 1
            self._epoch_started_s = tx.run_verified_s
            self._run_flow = tx.readback
        return tx

    def _tier1_frame(self, rec, flow: FlowPair) -> tuple[str, dict, list[float], dict]:
        measurement = getattr(rec, "generation_measurement", None) or {}
        wall = (self._wall_status_provider() if self._wall_status_provider is not None
                else measurement.get("wall_status", "wall_evidence_unresolved"))
        guard = (self._special_case_checker(rec) if self._special_case_checker is not None
                 else measurement.get("special_case_gate")) or {}
        identity = measurement.get("frame") or {}
        bound = ((identity.get("frame_id"), identity.get("capture_monotonic"))
                 == (rec.frame_id, rec.capture_monotonic))
        metrology = self._tier1_metrology
        lengths = []
        plug_indices = None
        if self._min_upstream_ribbon_reach is not None:
            from ..vision.special_case_gate import isolate_upstream_ribbon

            guard, plug_indices = isolate_upstream_ribbon(guard, measurement, self._min_upstream_ribbon_reach)
        if (wall == "centered" and guard.get("regime_label") == "complete_droplet"
                and not guard.get("subthreshold_filament") and guard.get("unbroken_filament") is not True
                and guard.get("phase_sufficient") is True and measurement.get("length_coordinates") == "source_pixels"
                and guard.get("static_artifact") is False and guard.get("optical_fault") is False
                and bound and measurement.get("valid") is True and rec.measurement_quality_valid
                and metrology.covers_flow(flow) and metrology.matches_exposure(measurement.get("exposure_us"))):
            lengths = tier1_frame_diameters(measurement, metrology, flow, plug_indices=plug_indices)
        return wall, guard, lengths, identity

    def observe_window(self) -> WindowObservation:
        self._window_index += 1
        t_start = self._clock()
        deadline = t_start + self._window_duration_s
        cur = self.current_flow()
        samples: list[float] = []
        expected_frames = 0
        session: tuple[str, int] | None = None
        flow_unchanged = True
        tier1 = self._tier1_metrology
        wall_statuses = set()
        frame_sources = []
        source_keys = []
        frame_latency = []
        fresh_stamps: dict[float, None] = {}
        aggregate_ns = 0
        filament_frames = 0
        subthreshold_filament_frames = 0
        coexisting_ribbon_frames = 0
        maximum_ribbon_reach = None
        static_artifact = optical_fault = evidence_missing = False
        while self._clock() < deadline:
            expected_frames += 1
            snap = self._orch.get_snapshot()
            flow_unchanged &= cur.matches(self._verified_flow(snap), tol_ul_min=0.05)
            rec = snap.recognition
            if rec is not None:
                frame_key = (rec.session_id, rec.run_generation, rec.frame_id)
                if session is None:
                    session = frame_key[:2]
                if frame_key[:2] != session:
                    flow_unchanged = False
                last = self._last_frame
                if rec.frame_id > 0 and (last is None or last[:2] != frame_key[:2] or rec.frame_id > last[2]):
                    self._last_frame = frame_key
                    source_start = rec.measurement_sample_start
                    eligible = (
                        t_start <= rec.capture_monotonic < deadline
                        and (source_start if source_start is not None else rec.capture_monotonic) >= self._epoch_started_s
                    )
                    if eligible and tier1 is not None:
                        started_ns = time.perf_counter_ns()
                        wall, guard, diameters, identity = self._tier1_frame(rec, cur)
                        wall_statuses.add(wall)
                        reach = _upstream_ribbon_reach(guard)
                        if reach is not None and (maximum_ribbon_reach is None or reach > maximum_ribbon_reach):
                            maximum_ribbon_reach = reach
                        subthreshold_filament_frames += int(guard.get("subthreshold_filament") is True)
                        coexisting_ribbon_frames += int(guard.get("coexisting_subthreshold_ribbon") is True)
                        static_artifact |= guard.get("static_artifact") is True
                        optical_fault |= guard.get("optical_fault") is True or guard.get("regime_label") == "occluded"
                        filament_frames += int(guard.get("regime_label") == "unbroken_filament"
                                               or guard.get("unbroken_filament") is True)
                        measurement = getattr(rec, "generation_measurement", None) or {}
                        evidence_missing |= (type(guard.get("static_artifact")) is not bool
                                             or type(guard.get("optical_fault")) is not bool
                                             or type(guard.get("phase_sufficient")) is not bool
                                             or not isinstance(guard.get("category_counts"), dict)
                                             or not isinstance(guard.get("upstream_ribbons"), (list, tuple))
                                             or not guard.get("source_sha256")
                                             or not tier1.matches_exposure(measurement.get("exposure_us"))
                                             or (self._fresh_frame_coverage and (
                                                 identity.get("frame_id"), identity.get("capture_monotonic")
                                             ) != (rec.frame_id, rec.capture_monotonic)))
                        source_id = f"{rec.session_id}/{rec.run_generation}/{rec.frame_id}"
                        frame_sources.append(str(guard.get("source_sha256") or source_id))
                        source_keys.append(dict(session_id=rec.session_id, run_generation=rec.run_generation,
                                                frame_id=rec.frame_id, hardware_frame_id=identity.get("hardware_frame_id"),
                                                capture_monotonic=rec.capture_monotonic))
                        completed_s = getattr(rec, "processing_completed_monotonic", 0.)
                        if math.isfinite(completed_s) and completed_s >= rec.capture_monotonic:
                            frame_latency.append(1000 * (completed_s - rec.capture_monotonic))
                        if diameters and (not self._fresh_frame_coverage or rec.capture_monotonic not in fresh_stamps):
                            samples.append(float(median(diameters)))
                        fresh_stamps[rec.capture_monotonic] = None
                        aggregate_ns += time.perf_counter_ns() - started_ns
                    elif eligible and tier1 is None and (
                        rec.measurement_quality_valid and rec.avg_diameter is not None
                        and math.isfinite(rec.avg_diameter) and rec.avg_diameter > 0.0
                    ):
                        samples.append(float(rec.avg_diameter))
            self._sleep(min(self._poll_interval_s, max(0.0, deadline - self._clock())))
        t_end = self._clock()
        started_ns = time.perf_counter_ns()
        self._deduct_reserve(cur.q1_ul_min, cur.q2_ul_min)
        wall_status = ("centered" if wall_statuses == {"centered"} else
                       next(iter(wall_statuses)) if len(wall_statuses) == 1 else "wall_evidence_unresolved")
        safe_evidence = (wall_status == "centered" and not static_artifact and not optical_fault
                         and not evidence_missing and filament_frames == 0 and flow_unchanged)
        if not flow_unchanged or (tier1 is not None and not safe_evidence):
            samples.clear()
        valid_frames = len(samples)
        poll_slots = expected_frames
        accepted = expected_frames > 0 and valid_frames / expected_frames >= 0.6
        coverage_basis = "poll_slots"
        if tier1 is not None and self._fresh_frame_coverage:
            stamps = list(fresh_stamps)
            accepted = (safe_evidence and valid_frames >= 5 and len(stamps) >= self._min_fresh_frames
                        and stamps[-1] - stamps[0] >= self._min_fresh_span_s - 1e-8
                        and all(0 < right - left <= self._max_fresh_gap_s + 1e-8
                                for left, right in zip(stamps, stamps[1:]))
                        and valid_frames / len(stamps) >= self._min_fresh_valid_ratio)
            if accepted:
                expected_frames = len(stamps)
                coverage_basis = "fresh_recognition_frames"
        mean_val = float(np.mean(samples)) if samples else None
        med_val = float(median(samples)) if samples else None
        cv_val = (float(np.std(samples) / mean_val * 100.0) if (samples and mean_val and mean_val > 0.0) else None)
        regime = ("occluded" if optical_fault else "unbroken_filament" if filament_frames
                  else "complete_droplet" if accepted else "undetermined")
        metrology = None
        latency_ms = None
        if tier1 is not None:
            metrology = tier1.evidence(wall_status=wall_status, static_artifact=static_artifact,
                                       optical_fault=optical_fault, source_frames=tuple(frame_sources))
            metrology.update(frame_sources=source_keys, gate_evidence_missing=evidence_missing,
                             readback_in_calibration_domain=tier1.covers_flow(cur), coherent_readback=flow_unchanged)
            if self._fresh_frame_coverage:
                metrology.update(poll_slots=poll_slots, coverage_basis=coverage_basis)
            metrology.update(fresh_frames=len(fresh_stamps), valid_frames=valid_frames,
                             fresh_valid_ratio=valid_frames / len(fresh_stamps) if fresh_stamps else 0.,
                             coexisting_subthreshold_ribbon_frames=coexisting_ribbon_frames,
                             ribbon_reach_threshold=self._min_upstream_ribbon_reach,
                             maximum_ribbon_reach=maximum_ribbon_reach,
                             subthreshold_or_unlocated_filament_frames=subthreshold_filament_frames)
            latency_ms = dict(capture_to_recognition_ms=frame_latency,
                              window_aggregate_ms=(aggregate_ns + time.perf_counter_ns() - started_ns) / 1e6)
        return WindowObservation(
            epoch=self._epoch_id,
            window_index=self._window_index,
            source_start_s=t_start,
            source_end_s=t_end,
            valid_frames=valid_frames,
            expected_frames=max(expected_frames, 1),
            mean_um=mean_val,
            median_um=med_val,
            cv_percent=cv_val,
            regime_label=regime,
            measurement_quality="accepted" if accepted else "rejected" if regime != "undetermined" else "unresolved",
            flow_readback=cur,
            filament_frame_fraction=filament_frames / max(expected_frames, 1) if tier1 is not None else None,
            metrology=metrology,
            latency_ms=latency_ms,
        )

    def verify_stop(self) -> dict[str, Any]:
        self._orch.stop()
        snap = self._orch.get_snapshot()
        safety = snap.safety or {}
        verified = bool(safety.get("stop_verified")) and snap.pump_state is not None and not snap.pump_state.running
        if self._run_flow is not None and self._tier1_metrology is not None:
            self._deduct_reserve(*self._run_flow.as_tuple())
        self._stopped = snap.pump_state is not None and not snap.pump_state.running
        return {"verified": verified, "timestamp_s": self._clock(), "detail": snap.error or snap.message}
