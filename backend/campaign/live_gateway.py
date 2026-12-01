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

from ..vision.plug_geometry import DEFAULT_END_CORRECTION_WIDTHS, effective_area_px2
from ..vision.rectified_roi import rectify_channel_frame
from ..vision.special_case_gate import SpecialCaseGateConfig, evaluate_special_case_gate
from .models import FlowPair, PumpTransactionRecord, WindowObservation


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
    ) -> None:
        self.capture_dir = Path(capture_dir)
        if not self.capture_dir.exists():
            raise FileNotFoundError(f"Capture directory not found: {self.capture_dir}")
        if stride < 1:
            raise ValueError("stride must be >= 1")
        self._walls = list(walls) if walls is not None else self._load_registered_walls()
        self._entries = self._load_entries(
            phase_filter=phase_filter,
            stride=stride,
            max_frames=max_frames,
            fallback_fps=fallback_fps,
        )
        if not self._entries:
            raise ValueError(f"No readable chronological frames found under {self.capture_dir}")
        self._cursor = 0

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

    def next_frame(self, *, wrap: bool = True) -> SequencedFrame:
        if self._cursor >= len(self._entries):
            if not wrap:
                raise StopIteration("Chronological frame stream exhausted")
            self._cursor = 0
        idx = self._cursor
        self._cursor += 1
        entry = self._entries[idx]
        path: Path = entry["path"]
        raw_bytes = path.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        if path.suffix.lower() == ".npy":
            raw = np.load(path)
            rectified = raw if raw.ndim == 2 else cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        else:
            raw = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                raise ValueError(f"Failed to decode frame image: {path}")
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
    return 10000.0 / round(10000.0 / flow_ul_min)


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

        readback = FlowPair(
            q1_ul_min=encoded.q1_ul_min + self.readback_bias_q1,
            q2_ul_min=encoded.q2_ul_min,
        )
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
) -> list[float]:
    """Convert native pixel intervals to conditional equivalent sphere diameters (um)."""
    if channel_span_px <= 0.0 or channel_width_um <= 0.0:
        raise ValueError("Positive channel_span_px and channel_width_um required")
    scale = channel_width_um / channel_span_px
    area = effective_area_px2(channel_width_um, channel_width_um)
    out: list[float] = []
    for a, b in intervals:
        length_um = max(0.0, (float(b) - float(a)) * scale)
        net = length_um - DEFAULT_END_CORRECTION_WIDTHS * channel_width_um
        if net > 0.0:
            vol = area * net
            out.append(float((6.0 * vol / math.pi) ** (1.0 / 3.0)))
    return out


class ReplayFrameBenchGateway:
    """Offline BenchGateway running real saved frames + vision + SpecialCaseGate + MockTSPumpPlant."""

    def __init__(
        self,
        stream: ChronologicalFrameStream,
        pump: MockTSPumpPlant,
        frame_analyzer: Callable[[np.ndarray], dict[str, Any]],
        *,
        channel_width_um: float = 50.0,
        frames_per_window: int = 5,
        window_duration_s: float = 10.0,
        gate_config: SpecialCaseGateConfig | None = None,
        inject_occluded_window_indices: Sequence[int] = (),
        flow_diameter_shift_um_per_ul: float = 0.0,
        reference_flow_q1: float = 40.0,
    ) -> None:
        self.stream = stream
        self.pump = pump
        self.frame_analyzer = frame_analyzer
        self.channel_width_um = float(channel_width_um)
        self.frames_per_window = int(frames_per_window)
        self.window_duration_s = float(window_duration_s)
        self.gate_config = gate_config or SpecialCaseGateConfig()
        self._occluded_windows = set(inject_occluded_window_indices)
        self._flow_shift = float(flow_diameter_shift_um_per_ul)
        self._ref_q1 = float(reference_flow_q1)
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

        inject_occluded = self._window_index in self._occluded_windows
        for _ in range(self.frames_per_window):
            sf = self.stream.next_frame(wrap=True)
            frame_hashes.append(sf.source_sha256)
            gray = np.full_like(sf.gray_rectified, 128) if inject_occluded else sf.gray_rectified
            analysis = self.frame_analyzer(gray)
            cands = analysis.get("candidates", [])
            cnn_prob = analysis.get("cnn_prob_native")
            ignored = analysis.get("ignored_ranges", ())
            gate = evaluate_special_case_gate(
                gray,
                cands,
                cnn_prob_native=cnn_prob,
                ignored_ranges=ignored,
                config=self.gate_config,
            )
            deep_wakeups += int(gate["deep_review_triggered_count"])
            for k, v in gate["category_counts"].items():
                special_counts[k] = special_counts.get(k, 0) + int(v)
            clean_intervals = gate["size_feedback_eligible_intervals"]
            span_px = float(max(gray.shape[0] - 1, 1))
            frame_diams = plug_lengths_to_conditional_diameters_um(
                clean_intervals, span_px, channel_width_um=self.channel_width_um
            )
            if frame_diams:
                valid_frames += 1
                shift = self._flow_shift * (self.pump.current_flow.q1_ul_min - self._ref_q1)
                diameters.extend(d + shift for d in frame_diams)
            self.frame_audit_log.append(
                {
                    "window_index": self._window_index,
                    "seq_index": sf.seq_index,
                    "source_sha256": sf.source_sha256,
                    "inject_occluded": inject_occluded,
                    "clean_bypass_count": gate["clean_bypass_count"],
                    "deep_review_triggered_count": gate["deep_review_triggered_count"],
                    "frame_median_um": float(median(frame_diams)) if frame_diams else None,
                }
            )

        if inject_occluded or (special_counts.get("occlusion_or_low_snr", 0) > 0 and valid_frames == 0):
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
        )


class LiveOrchestratorGateway:
    """Production BenchGateway adapter delegating exclusively to orchestrator public APIs.

    Does not touch serial ports, cameras, or GUI threads directly. Intended for
    prospective bench campaigns once hardware is connected.
    """

    def __init__(
        self,
        orchestrator: Any,
        *,
        window_duration_s: float = 10.0,
        poll_interval_s: float = 0.25,
        initial_oil_ul: float = 5000.0,
        initial_water_ul: float = 5000.0,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._orch = orchestrator
        self._window_duration_s = float(window_duration_s)
        self._poll_interval_s = float(poll_interval_s)
        self._oil_ul = float(initial_oil_ul)
        self._water_ul = float(initial_water_ul)
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._epoch_id = 0
        self._window_index = 0
        self._tx_counter = 0
        self._last_flow = FlowPair(40.0, 20.0)

    def current_flow(self) -> FlowPair:
        snap = self._orch.get_snapshot()
        q1 = getattr(snap, "oil_flow_ul_min", None) or getattr(snap, "q1_ul_min", None)
        q2 = getattr(snap, "water_flow_ul_min", None) or getattr(snap, "q2_ul_min", None)
        if q1 is not None and q2 is not None and float(q1) > float(q2) + 0.1999:
            self._last_flow = FlowPair(float(q1), float(q2))
        return self._last_flow

    def remaining_volume_ul(self) -> tuple[float, float]:
        return (self._oil_ul, self._water_ul)

    def apply_flow(self, flow: FlowPair, *, kind: str) -> PumpTransactionRecord:
        self._tx_counter += 1
        tx_id = f"live-tx-{self._tx_counter:04d}"
        encoded = FlowPair(encode_ts_pump_flow(flow.q1_ul_min), encode_ts_pump_flow(flow.q2_ul_min))
        t_stop_sent = self._clock()
        receipt = self._orch.apply_campaign_flow(flow.q1_ul_min, flow.q2_ul_min, kind=kind)
        ok = bool(receipt.get("ok", False))
        rb = receipt.get("readback")
        readback = FlowPair(float(rb[0]), float(rb[1])) if (ok and rb is not None) else self._last_flow
        if ok and rb is not None:
            self._last_flow = readback
            self._epoch_id += 1
        return PumpTransactionRecord(
            transaction_id=tx_id,
            kind=kind,
            requested=flow,
            encoded=encoded,
            readback=readback,
            ok=ok,
            stop_started_s=float(receipt.get("stop_started_s", receipt.get("stop_sent_s", t_stop_sent))),
            stop_verified_s=receipt.get("stop_verified_s"),
            params_verified_s=receipt.get("params_verified_s", receipt.get("write_readback_s")),
            start_called_s=receipt.get("start_called_s", receipt.get("start_sent_s")),
            run_verified_s=receipt.get("run_verified_s"),
            error=receipt.get("error"),
        )

    def observe_window(self) -> WindowObservation:
        self._window_index += 1
        t_start = self._clock()
        deadline = t_start + self._window_duration_s
        samples: list[float] = []
        valid_frames = 0
        total_frames = 0
        last_frame_id = -1
        while self._clock() < deadline:
            snap = self._orch.get_snapshot()
            fid = int(getattr(snap, "frame_id", -1))
            if fid > last_frame_id:
                last_frame_id = fid
                total_frames += 1
                if getattr(snap, "measurement_quality_valid", False) and getattr(snap, "diameter_um", None) is not None:
                    val = float(snap.diameter_um)
                    if math.isfinite(val) and val > 0.0:
                        valid_frames += 1
                        samples.append(val)
            self._sleep(min(self._poll_interval_s, max(0.0, deadline - self._clock())))
        t_end = self._clock()
        dt_min = max(0.0, t_end - t_start) / 60.0
        cur = self.current_flow()
        self._oil_ul = max(0.0, self._oil_ul - cur.q1_ul_min * dt_min)
        self._water_ul = max(0.0, self._water_ul - cur.q2_ul_min * dt_min)
        accepted = bool(samples and total_frames > 0 and (valid_frames / total_frames) >= 0.6)
        mean_val = float(np.mean(samples)) if samples else None
        med_val = float(median(samples)) if samples else None
        cv_val = (float(np.std(samples) / mean_val * 100.0) if (samples and mean_val and mean_val > 0.0) else None)
        return WindowObservation(
            epoch=self._epoch_id,
            window_index=self._window_index,
            source_start_s=t_start,
            source_end_s=t_end,
            valid_frames=valid_frames,
            expected_frames=max(total_frames, 1),
            mean_um=mean_val,
            median_um=med_val,
            cv_percent=cv_val,
            regime_label="complete_droplet" if accepted else "undetermined",
            measurement_quality="accepted" if accepted else "unresolved",
            flow_readback=cur,
        )

    def verify_stop(self) -> dict[str, Any]:
        ts = self._clock()
        res = self._orch.stop_and_verify()
        verified = bool(res.get("verified", False)) if isinstance(res, dict) else False
        return {"verified": verified, "timestamp_s": ts, "detail": res}
