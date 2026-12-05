"""Bounded online observer sharing a capture session's original camera packets."""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np

from .config import default_config
from .pipeline import VisionPipeline
from .cycle_monitor import CycleCandidateMonitor
from ..orchestrator.cycle_timing import ControlCycleTiming


class OnlineDropletObserver:
    def __init__(
        self,
        *,
        directory: Path,
        detector_config,
        walls: list[dict],
        scale: float,
        reference: np.ndarray,
        reference_patch: list[int],
        pipeline_factory=VisionPipeline,
        reviewed_model=None,
        artifact_mask: np.ndarray | None = None,
        flow_direction: str = "right_to_left",
        model_sources: dict | None = None,
        maximum_result_age_s: float = 1.5,
        clock=time.monotonic,
        recognition_backend: str = 'yolo_reviewed',
        review_mode: str = 'auto',
        control_cycle_s: float = 10.,
        maximum_cycle_review_s: float | None = None,
        maximum_cycle_frames: int = 512,
        cycle_timing: ControlCycleTiming | None = None,
        maximum_review_frames: int | None = None,
        maximum_pending_frames: int = 1,
    ):
        if recognition_backend not in ('yolo_reviewed','legacy'):raise ValueError('Unknown recognition backend')
        if reviewed_model is None and recognition_backend=='yolo_reviewed':
            from .default_recognition import load_default_recognition
            reviewed_model,loaded_sources=load_default_recognition(flow_direction=flow_direction)
            model_sources={**loaded_sources,**(model_sources or {})}
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        cfg = default_config()
        cfg.detector = detector_config
        cfg.detector.measurement_mode = "generation_plug"
        cfg.metrics.flow_axis = "x"
        self.pipeline = None
        self.reviewed_model = reviewed_model.new_session() if callable(getattr(reviewed_model,'new_session',None)) else reviewed_model
        if review_mode not in ('auto', 'per_frame', 'control_cycle'):
            raise ValueError('Unknown model review scheduling mode')
        self.review_mode = ('control_cycle' if callable(getattr(self.reviewed_model, 'review_many', None)) else 'per_frame') if review_mode == 'auto' else review_mode
        if self.review_mode == 'control_cycle' and not callable(getattr(self.reviewed_model, 'review_many', None)):
            raise ValueError('Control-cycle review requires a model supporting review_many')
        self.control_cycle_s = float(control_cycle_s)
        self.cycle_timing = cycle_timing or ControlCycleTiming.for_period(self.control_cycle_s)
        if not math.isclose(self.cycle_timing.period_s, self.control_cycle_s):
            raise ValueError('Cycle timing must match the requested control period')
        self.maximum_cycle_review_s = self.cycle_timing.review_s if maximum_cycle_review_s is None else float(maximum_cycle_review_s)
        if (not math.isfinite(self.control_cycle_s) or not .05 <= self.control_cycle_s <= 120.
                or not math.isfinite(self.maximum_cycle_review_s) or self.maximum_cycle_review_s <= 0
                or type(maximum_cycle_frames) is not int or not 1 <= maximum_cycle_frames <= 4096):
            raise ValueError('Finite bounded control-cycle timing and frame capacity required')
        self.maximum_cycle_frames = maximum_cycle_frames
        self.maximum_review_frames = (max(2, int(self.cycle_timing.review_s / .3))
                                      if maximum_review_frames is None else maximum_review_frames)
        if type(self.maximum_review_frames) is not int or not 1 <= self.maximum_review_frames <= 512:
            raise ValueError('Bounded positive reviewed-frame capacity required')
        if type(maximum_pending_frames) is not int or not 1 <= maximum_pending_frames <= 512:
            raise ValueError('Pending source capacity must be an integer between 1 and 512')
        self._cycles = {}
        self._sealed_cycle = -1
        self._fast_inflight_stamp = None
        self._source_health = None
        self._candidate_monitor = CycleCandidateMonitor()
        self.cycle_overflow_frames = 0
        self._clock = clock
        self.maximum_result_age_s = float(maximum_result_age_s)
        if not math.isfinite(self.maximum_result_age_s) or self.maximum_result_age_s <= 0:
            raise ValueError("Finite positive recognition age limit required")
        if reviewed_model is None:
            self.pipeline = pipeline_factory(cfg)
            self.pipeline.configure_expected_diameter(72.5, scale)
        self.walls = walls
        self.scale = scale
        self.shape = reference.shape
        x, y, w, h = reference_patch
        self.template = reference[y : y + h, x : x + w].copy()
        self.anchor = (x, y)
        if self.template.shape != (h, w) or min(w, h) < 20 or float(np.std(self.template)) < 1e-6:
            raise ValueError("Textured, valid static reference patch required")
        self._queue = queue.Queue(maxsize=maximum_pending_frames)
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._thread = None
        self._error = None
        self._latest = None
        self._periods = deque(maxlen=48)
        self._epoch = 0
        self._not_before = math.inf
        self._q = (50.0, 20.0)
        self._bin = None
        self.preview_publish_errors = 0
        self.last_preview_error = None
        self.replaced = 0
        self.processed = 0
        self.last_submitted_stamp = 0.0
        self.last_submitted_id = 0
        self._review_queue = queue.Queue(maxsize=1)
        self._review_thread = None
        self.fast_processed = 0
        self.review_replaced = 0
        self._latest_fast = None
        if reviewed_model is not None:
            from .review_coordinates import bounded_channel_view

            if flow_direction != reviewed_model.metadata.get("flow_direction"):
                raise ValueError("Current flow direction differs from recognition model")
            self.flow_direction = flow_direction
            view, self._model_transform, self._model_quad = bounded_channel_view(reference, walls)
            self._model_size = (view.shape[1], view.shape[0])
            self._ignored_ranges = []
            if artifact_mask is not None:
                if artifact_mask.shape != reference.shape or artifact_mask.dtype != np.uint8:
                    raise ValueError("Artifact mask must match the original sensor coordinates")
                mapped = cv2.warpPerspective(
                    artifact_mask, self._model_transform, self._model_size, flags=cv2.INTER_NEAREST
                )
                changes = np.diff(np.r_[False, np.any(mapped > 0, axis=0), False].astype(np.int8))
                self._ignored_ranges = [
                    [float(a), float(b)] for a, b in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))
                ]
            self._physical_width = float(detector_config.generation_channel_width_um)
            self._physical_depth = float(detector_config.generation_channel_height_um)
            self._volume_correction = float(detector_config.generation_volume_correction)
            if not all(
                math.isfinite(v) and v > 0
                for v in (self._physical_width, self._physical_depth, self._volume_correction)
            ):
                raise ValueError("Positive conditional plug geometry required")
            self.scale = self._physical_width / (self._model_size[1] - 1)
            (self.directory / "recognition_models.json").write_text(
                json.dumps(
                    dict(
                        source_sha256=model_sources or {},
                        flow_direction=flow_direction,
                        walls=walls,
                        source_shape=list(reference.shape),
                        source_quad=self._model_quad.tolist(),
                        fixed_artifact_ranges=self._ignored_ranges,
                        maximum_result_age_s=self.maximum_result_age_s,
                        review_mode=self.review_mode,
                        control_cycle_s=self.control_cycle_s,
                        maximum_cycle_review_s=self.maximum_cycle_review_s,
                        maximum_cycle_frames=self.maximum_cycle_frames,
                        cycle_timing=asdict(self.cycle_timing),
                        maximum_review_frames=self.maximum_review_frames,
                        maximum_pending_frames=maximum_pending_frames,
                        conditional_scale_um_per_view_px=self.scale,
                        channel_width_um=self._physical_width,
                        channel_depth_um=self._physical_depth,
                        volume_correction=self._volume_correction,
                        physical_accuracy_validated=False,
                    ),
                    allow_nan=False,
                ),
                encoding="utf-8",
            )

    def start(self):
        if self._thread is not None:
            raise RuntimeError("Observer already started")
        if self._stop.is_set():
            raise RuntimeError("Closed observer cannot restart")
        if self.reviewed_model is not None:
            self._review_thread = threading.Thread(target=self._review_loop, name="droplet-model-review", daemon=True)
            self._review_thread.start()
        self._thread = threading.Thread(target=self._run, name="online-droplet-observer", daemon=True)
        self._thread.start()

    def set_workpoint(self, q1: float, q2: float, not_before: float):
        if not all(math.isfinite(v) and v > 0 for v in (q1, q2, not_before)):
            raise ValueError("Finite positive workpoint and source deadline required")
        with self._lock:
            self._reset_workpoint_locked((q1, q2), not_before)

    def suspend_feedback(self) -> None:
        """Keep acquisition health while invalidating transition measurements."""
        with self._lock:
            self._reset_workpoint_locked(self._q, math.inf)

    def _reset_workpoint_locked(self, flows, not_before) -> None:
        self._epoch += 1
        self._q = flows
        self._not_before = not_before
        self._bin = None
        self._periods.clear()
        self._cycles.clear()
        self._sealed_cycle = -1
        self._candidate_monitor.reset()
        if self.reviewed_model is not None:
            self._latest = None
            self._latest_fast = None
            if callable(getattr(self.reviewed_model,'reset_feedback',None)):
                self.reviewed_model.reset_feedback(keep_parameters=True)

    def submit(self, packet):
        self.check()
        if self._stop.is_set():
            raise RuntimeError("Closed observer cannot accept camera frames")
        stamp = float(packet.host_monotonic_timestamp)
        hid = int(packet.hardware_frame_id)
        if not math.isfinite(stamp) or stamp <= self.last_submitted_stamp or hid <= self.last_submitted_id:
            raise ValueError("Camera identity or time regressed")
        if packet.image.shape != self.shape or packet.image.dtype != np.uint8:
            raise ValueError("Camera format changed")
        self.last_submitted_stamp = stamp
        self.last_submitted_id = hid
        geometry_valid, correlation = self._geometry(packet.image)
        with self._lock:
            self._source_health = dict(capture_monotonic=stamp, hardware_frame_id=hid,
                geometry_valid=geometry_valid, geometry_correlation=correlation)
        item = (stamp, hid, packet.image.copy())
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self.replaced += 1
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                self.replaced += 1

    def check(self):
        if self._error is not None:
            raise RuntimeError(f"Online recognition worker failed: {self._error!r}") from self._error

    def snapshot(self):
        self.check()
        with self._lock:
            if self._latest is None:
                return None
            row = dict(
                self._latest,
                preview_publish_errors=self.preview_publish_errors,
                last_preview_error=self.last_preview_error,
            )
            age_origin = row.get('cycle_window_end', row['capture_monotonic'])
            age_limit = self.maximum_cycle_review_s if 'cycle_window_end' in row else self.maximum_result_age_s
            expiry = row.get('solve_deadline', age_origin + age_limit)
            if self.reviewed_model is not None and self._clock() > expiry:
                row.update(valid=False, reason="reviewed_measurement_stale")
            if (callable(getattr(self.reviewed_model,'feedback_context_current',None))
                    and not self.reviewed_model.feedback_context_current(row)):
                row.update(valid=False,reason='recognition_context_changed')
            monitor = self._candidate_monitor.snapshot()
            row['continuous_candidate_monitor'] = monitor
            if monitor and monitor['review_required']:
                row.update(valid=False, reason='continuous_candidates_require_review')
            return row

    def health_snapshot(self):
        self.check()
        with self._lock:
            return dict(self._source_health, continuous_candidate_monitor=self._candidate_monitor.snapshot()) if self._source_health is not None else None

    def fast_snapshot(self):
        with self._lock:
            return dict(self._latest_fast) if self._latest_fast is not None else None

    def summary(self):
        with self._lock:
            return dict(
                processed_frames=self.processed,
                replaced_pending_frames=self.replaced,
                fast_processed_frames=self.fast_processed,
                replaced_review_frames=self.review_replaced,
                preview_publish_errors=self.preview_publish_errors,
                last_preview_error=self.last_preview_error,
                worker_failed=self._error is not None,
                review_mode=self.review_mode,
                cycle_overflow_frames=self.cycle_overflow_frames,
                pending_cycle_frames=sum(len(frames) for frames in self._cycles.values()),
            )

    def periods(self):
        self.check()
        with self._lock:
            return [dict(p) for p in self._periods]

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            if self._thread.is_alive():
                raise RuntimeError("Online recognition worker did not stop")
        if self._review_thread is not None:
            self._review_thread.join(timeout=5.0)
            if self._review_thread.is_alive():
                raise RuntimeError("Online model review worker did not stop")
        self.check()

    def _geometry(self, image):
        x, y = self.anchor
        h, w = self.template.shape
        x0 = max(0, x - 4)
        y0 = max(0, y - 4)
        region = image[y0 : min(image.shape[0], y + h + 4), x0 : min(image.shape[1], x + w + 4)]
        _, score, _, (mx, my) = cv2.minMaxLoc(cv2.matchTemplate(region, self.template, cv2.TM_CCOEFF_NORMED))
        return bool(score >= 0.85 and abs(mx + x0 - x) <= 2 and abs(my + y0 - y) <= 2), float(score)

    def _process(self, stamp, hid, image):
        if self.reviewed_model is not None:
            return self._prepare_model_frame(stamp, hid, image)
        started = time.monotonic()
        with self._lock:
            epoch = self._epoch
            q = self._q
            not_before = self._not_before
        geometry_ok, correlation = self._geometry(image)
        result = self.pipeline.process_frame(
            image,
            timestamp=stamp,
            current_wall_lines=self.walls if geometry_ok else [],
            wall_rejection_reason="static reference shifted",
        )
        diameters = [
            float(d) * self.scale
            for d, valid in zip(result.detections.equivalent_diameters_px, result.detections.diameter_valid)
            if valid and math.isfinite(d) and d > 0
        ]
        lengths = [float(v) for v in result.detections.plug_lengths_px]
        valid = bool(geometry_ok and diameters and len(diameters) == len(lengths))
        row = dict(
            capture_monotonic=stamp,
            hardware_frame_id=hid,
            processed_frame_id=result.frame_index,
            completed_monotonic=time.monotonic(),
            latency_ms=(time.monotonic() - stamp) * 1000,
            processing_ms=(time.monotonic() - started) * 1000,
            geometry_valid=geometry_ok,
            geometry_correlation=correlation,
            complete_candidate_count=len(diameters),
            conditional_diameters_um=diameters,
            lengths_px=lengths,
            valid=valid,
            reason="ok" if valid else "geometry_invalid" if not geometry_ok else "phase_or_completeness_unresolved",
            q1=q[0],
            q2=q[1],
            epoch=epoch,
            not_before=not_before if math.isfinite(not_before) else None,
            eligible_after_wait=stamp >= not_before,
            physical_accuracy_validated=False,
            formal_mpc_qualified=False,
            replaced_pending_frames=self.replaced,
            preview_publish_errors=self.preview_publish_errors,
            last_preview_error=self.last_preview_error,
        )
        with self._lock:
            if epoch != self._epoch:
                return row
            self.processed += 1
            self._latest = row
            if stamp >= not_before:
                self._add_period(row, not_before)
        return row

    def _prepare_model_frame(self, stamp, hid, image):
        with self._lock:
            self._fast_inflight_stamp = stamp
        try:
            return self._prepare_model_frame_impl(stamp, hid, image)
        finally:
            with self._lock:
                self._fast_inflight_stamp = None

    def _prepare_model_frame_impl(self, stamp, hid, image):
        started = self._clock()
        with self._lock:
            epoch = self._epoch
            q = self._q
            not_before = self._not_before
        geometry_ok, correlation = self._geometry(image)
        view = None
        prepared = None
        if geometry_ok:
            view = cv2.warpPerspective(image, self._model_transform, self._model_size, flags=cv2.INTER_LINEAR)
            prepare_ordered = getattr(self.reviewed_model, "prepare_ordered", None)
            if callable(prepare_ordered):
                prepared = prepare_ordered(
                    view, ignored_ranges=self._ignored_ranges, capture_id=f"observer:{id(self)}",
                    frame_number=hid,
                )
            else:
                prepared = self.reviewed_model.prepare(view, ignored_ranges=self._ignored_ranges)
        context = dict(
            capture_monotonic=stamp,
            hardware_frame_id=hid,
            epoch=epoch,
            q1=q[0],
            q2=q[1],
            not_before=not_before if math.isfinite(not_before) else None,
            geometry_valid=geometry_ok,
            geometry_correlation=correlation,
            eligible_after_wait=stamp >= not_before,
            fast_processing_ms=(self._clock() - started) * 1000,
            fast_completed_monotonic=self._clock(),
        )
        with self._lock:
            if epoch != self._epoch or self._stop.is_set():
                return
            if not geometry_ok and callable(getattr(self.reviewed_model,'reset_feedback',None)):
                self.reviewed_model.reset_feedback()
            self.fast_processed += 1
            self._latest_fast = dict(
                context,
                model_review_pending=True,
                valid=False,
                candidate_count=len(prepared["candidates"]) if prepared else 0,
                feedback_parameters=prepared.get('feedback_parameters',{}) if prepared else {},
            )
        item = (context, view, prepared)
        if self.review_mode == 'control_cycle':
            if not context['eligible_after_wait']:
                return
            index = int((stamp - not_before) // self.control_cycle_s)
            acquisition_end = not_before + index * self.control_cycle_s + self.cycle_timing.acquisition_s
            audit = dict(self._latest_fast, cycle_index=index, control_sample=stamp < acquisition_end,
                source_view_sha256=prepared.get('native_sha256') if prepared else None,
                candidate_intervals=[r['interval'] for r in prepared['candidates']] if prepared else [],
                model_calls=prepared.get('model_calls', {}) if prepared else {})
            if prepared is None or 'monitor_intervals' in prepared:
                with self._lock:
                    if epoch != self._epoch:
                        return
                    before = self._candidate_monitor.snapshot()
                    monitor = self._candidate_monitor.observe(stamp=stamp, index=index,
                        acquisition=stamp < acquisition_end, geometry_valid=geometry_ok,
                        intervals=prepared.get('monitor_intervals', []) if prepared else [], hardware_frame_id=hid)
                    audit['continuous_candidate_monitor'] = monitor
                if monitor['review_required'] and not (before or {}).get('review_required'):
                    # Persist the original that raised the alarm; do not infer
                    # its physical cause or silently discard its candidates.
                    path = self.directory / f"monitor_epoch_{epoch:04d}_hw_{hid:010d}.png"
                    if path.exists() or not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                        raise RuntimeError('Candidate alarm original could not be persisted')
                    audit.update(monitor_original_path=str(path),
                        monitor_original_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            if stamp >= acquisition_end:
                return audit
            with self._lock:
                if epoch != self._epoch or index <= self._sealed_cycle:
                    self.cycle_overflow_frames += 1
                    return audit
                frames = self._cycles.setdefault(index, [])
                if len(frames) >= self.maximum_cycle_frames:
                    raise RuntimeError('Control-cycle candidate buffer is full; reduce the configured sampling rate')
                if len(self._cycles) > 2:
                    raise RuntimeError('Control-cycle model review fell behind the acquisition windows')
                frames.append((*item, image.copy()))
            return audit
        try:
            self._review_queue.put_nowait(item)
        except queue.Full:
            try:
                self._review_queue.get_nowait()
                self.review_replaced += 1
            except queue.Empty:
                pass
            self._review_queue.put_nowait(item)

    def _finish_model_frame(self, context, view, prepared, *, reviewed_result=None, cycle_info=None):
        from .plug_geometry import equivalent_sphere_diameter_px

        started = self._clock()
        with self._lock:
            if context["epoch"] != self._epoch or self._stop.is_set():
                return None
        result = (self.reviewed_model.review(view, prepared) if reviewed_result is None else reviewed_result) if prepared is not None else {}
        detected = result.get("detected_intervals", result.get("intervals", []))
        pending = result.get("size_pending_intervals", [])
        lengths = [float(b - a) for a, b in result.get("intervals", [])]
        span = self._model_size[1] - 1
        metric_lengths = lengths
        if getattr(self.reviewed_model,'measurement_coordinates','rectified_index') == 'source_channel_metric':
            from .review_coordinates import source_channel_length_ratios
            ratios = source_channel_length_ratios(result.get('intervals',[]),self._model_transform,
                                                   (self._model_size[1],self._model_size[0]))
            metric_lengths = [ratio*span for ratio in ratios]
        scale = self.scale
        diameters = [
            equivalent_sphere_diameter_px(
                length, span * self._physical_depth / self._physical_width, span, self._volume_correction
            )
            * scale
            for length in metric_lengths
        ]
        from .frame_consensus import frame_size_consensus
        consensus=frame_size_consensus(metric_lengths)
        feedback_indices=[i for i,keep in enumerate(consensus['included']) if keep]
        feedback_diameters=[diameters[i] for i in feedback_indices]
        feedback_lengths=[lengths[i] for i in feedback_indices]
        from .measurement_uncertainty import diameter_error_allowance
        optical_error = diameter_error_allowance([metric_lengths[i] for i in feedback_indices],
            feedback_diameters, span, result.get('optical_error_model'))
        completed = self._clock()
        age_origin = context['capture_monotonic'] if cycle_info is None else cycle_info['cycle_window_end']
        age_limit = self.maximum_result_age_s if cycle_info is None else min(
            self.maximum_cycle_review_s, cycle_info['review_deadline'] - age_origin)
        fresh = 0 <= completed - age_origin <= age_limit
        current_context = (not callable(getattr(self.reviewed_model,'feedback_context_current',None))
                           or self.reviewed_model.feedback_context_current(prepared))
        valid = bool(context["geometry_valid"] and feedback_diameters and fresh and current_context)
        review_ms = (completed - started) * 1000
        if cycle_info is not None:
            review_ms += cycle_info['cycle_review_processing_ms'] / cycle_info['cycle_frames']
        row = dict(
            context,
            **(cycle_info or {}),
            completed_monotonic=completed,
            latency_ms=(completed - context["capture_monotonic"]) * 1000,
            processing_ms=context["fast_processing_ms"] + review_ms,
            review_processing_ms=review_ms,
            complete_candidate_count=len(detected),
            measurable_candidate_count=len(diameters),
            conditional_diameters_um=diameters,
            feedback_conditional_diameters_um=feedback_diameters,
            feedback_lengths_px=feedback_lengths,
            optical_error_allowance_um=optical_error,
            optical_error_model=result.get('optical_error_model'),
            within_frame_size_consensus=consensus,
            lengths_px=lengths,
            metric_lengths_px=metric_lengths,
            valid=valid,
            reason="ok"
            if valid
            else "geometry_invalid"
            if not context["geometry_valid"]
            else "reviewed_measurement_stale"
            if not fresh
            else "size_pending" if pending else "phase_or_completeness_unresolved",
            measurement_source=result.get('measurement_source',"async_cnn_endpoint_dino"),
            flow_direction=self.flow_direction,
            physical_accuracy_validated=False,
            formal_mpc_qualified=False,
            model_review_pending=False,
            feedback_context_current=current_context,
            feedback_parameters=prepared.get('feedback_parameters',{}) if prepared else {},
            session=prepared.get('session') if prepared else None,
            feedback_parameter_update=dict(committed=False,reason='measurement_not_current'),
            models_executed=result.get("models_executed", []),
            model_calls=result.get("model_calls", {}),
            decision_policy=result.get("decision_policy"),
            single_phase_dino_minimum_score=result.get("single_phase_dino_minimum_score"),
            raw_phase_evidence=result.get("raw_phase_evidence"),
            candidate_reviews=result.get("candidate_reviews", []),
            feedback_trace=result.get("feedback_trace", []),
            feedback_changed=result.get("feedback_changed", False),
            feedback_budget_exhausted=result.get("feedback_budget_exhausted", False),
            selected_parameters=result.get("selected_parameters", []),
            excluded=result.get("excluded", []),
            intervals=result.get("intervals", []),
            detected_intervals=detected,
            size_pending_intervals=pending,
            view_shape=[self._model_size[1], self._model_size[0]],
            replaced_pending_frames=self.replaced,
            replaced_review_frames=self.review_replaced,
        )
        with self._lock:
            if context["epoch"] != self._epoch or self._stop.is_set():
                return None
            if (callable(getattr(self.reviewed_model,'feedback_context_current',None))
                    and not self.reviewed_model.feedback_context_current(prepared)):
                valid = False
                row.update(valid=False,feedback_context_current=False,reason='recognition_context_changed')
            if valid and callable(getattr(self.reviewed_model,'commit_feedback',None)):
                row['feedback_parameter_update'] = self.reviewed_model.commit_feedback(prepared,result)
            self.processed += 1
            row["processed_frame_id"] = self.processed
            self._latest = row
            if context["eligible_after_wait"] and cycle_info is None:
                self._add_period(row, context["not_before"])
        return row

    def _review_loop(self):
        if self.review_mode == 'control_cycle':
            self._cycle_review_loop()
            return
        try:
            with (self.directory / "online_measurements.ndjson").open("x", encoding="utf-8") as stream:
                while not self._stop.is_set():
                    try:
                        context, view, prepared = self._review_queue.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    row = self._finish_model_frame(context, view, prepared)
                    if row is not None:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                        stream.flush()
                        self._publish_latest(row)
        except BaseException as exc:
            self._error = exc
            self._stop.set()

    def _take_closed_cycle(self):
        with self._lock:
            if not self._cycles:
                return None
            index = min(self._cycles)
            end = self._not_before + index * self.control_cycle_s + self.cycle_timing.acquisition_s
            if self._clock() < end:
                return None
            # Wait for a source packet already removed from the input queue.
            if self._fast_inflight_stamp is not None and self._fast_inflight_stamp < end:
                return None
            with self._queue.mutex:
                if self._queue.queue and self._queue.queue[0][0] < end:
                    return None
            fast_id = (self._latest_fast or {}).get('hardware_frame_id', 0)
            if self.last_submitted_stamp < end and self.last_submitted_id > fast_id:
                return None
            frames = self._cycles.pop(index)
            self._sealed_cycle = index
            return index, self._epoch, end, frames

    def _review_cycle(self, index, epoch, end, frames):
        timing = self.cycle_timing.deadlines(end - self.cycle_timing.acquisition_s)
        candidate_frames = len(frames)
        if len(frames) > self.maximum_review_frames:
            selected = np.linspace(0, len(frames) - 1, self.maximum_review_frames, dtype=int)
            frames = [frames[int(i)] for i in selected]
        results = [{} for _ in frames]
        eligible = [i for i, frame in enumerate(frames) if frame[2] is not None]
        started = self._clock()
        source_directory = self.directory / 'review_source_frames'
        source_directory.mkdir(exist_ok=True)
        for context, _, _, original in frames:
            path = source_directory / f"epoch_{epoch:04d}_hw_{context['hardware_frame_id']:010d}.png"
            if path.exists() or not cv2.imwrite(str(path), original, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise RuntimeError('Reviewed source original could not be persisted without overwrite')
            context.update(source_original_path=str(path), source_original_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for offset in range(0, len(eligible), 16):
            with self._lock:
                if self._stop.is_set() or epoch != self._epoch:
                    return None
            if self._clock() > timing['review_deadline']:
                break
            indices = eligible[offset:offset + 16]
            current = getattr(self.reviewed_model, 'feedback_context_current', None)
            if callable(current) and not all(current(frames[i][2]) for i in indices):
                return None
            try:
                batch = self.reviewed_model.review_many(
                    [frames[i][1] for i in indices], [frames[i][2] for i in indices], encoder_batch_size=32)
            except ValueError:
                # A workpoint or geometry reset invalidates an in-flight batch.
                with self._lock:
                    obsolete = epoch != self._epoch
                if obsolete or (callable(current) and not all(current(frames[i][2]) for i in indices)):
                    return None
                raise
            if len(batch) != len(indices):
                raise ValueError('Every cycle frame requires its own model review result')
            for i, result in zip(indices, batch):
                results[i] = result
        info = dict(cycle_window_start=timing['control_cycle_start'], cycle_window_end=end,
                    **timing,
                    cycle_frames=len(frames),
                    cycle_review_started_monotonic=started,
                    cycle_review_completed_monotonic=self._clock(),
                    cycle_review_processing_ms=(self._clock() - started) * 1000)
        rows = []
        for (context, view, prepared, _), result in zip(frames, results):
            row = self._finish_model_frame(context, view, prepared, reviewed_result=result, cycle_info=info)
            if row is None:
                return None
            rows.append(row)
        stamps = [row['capture_monotonic'] for row in rows]
        valid = [row for row in rows if row['valid']]
        values = [float(np.mean(row['feedback_conditional_diameters_um'])) for row in valid]
        mean = float(np.mean(values)) if values else None
        squares = [float(np.mean(np.square(row['feedback_conditional_diameters_um']))) for row in valid]
        variance = max(0., float(np.mean(squares)) - mean ** 2) if values else None
        gap = max((b - a for a, b in zip(stamps, stamps[1:])), default=0.)
        edge_tolerance = min(1., self.cycle_timing.acquisition_s / 5)
        period = dict(index=index, epoch=epoch, q1=rows[0]['q1'], q2=rows[0]['q2'],
            window_start=timing['control_cycle_start'], window_end=end, **timing,
            candidate_frames=candidate_frames, reviewed_frames=len(rows),
            review_sampling='uniform_across_acquisition_window',
            source_start=stamps[0], source_end=stamps[-1],
            measurement_monotonic=(stamps[0] + stamps[-1]) / 2,
            review_completed_monotonic=self._clock(), feedback_delay_s=self._clock() - end,
            review_processing_ms=info['cycle_review_processing_ms'], frames=len(rows), valid_frames=len(valid),
            invalid_fraction=1 - len(valid) / len(rows), mean_um=mean,
            optical_error_allowance_um=max((row['optical_error_allowance_um'] for row in valid
                if row['optical_error_allowance_um'] is not None), default=None),
            cv_percent=100 * math.sqrt(variance) / mean if mean else None,
            mean_length_px=float(np.mean([np.mean(row['feedback_lengths_px']) for row in valid])) if valid else None,
            max_source_gap_s=gap,
            complete=bool(stamps[0] <= timing['control_cycle_start'] + edge_tolerance
                and stamps[-1] >= end - edge_tolerance and gap <= .5
                and len(rows) >= math.ceil(self.cycle_timing.acquisition_s)),
            physical_accuracy_validated=False, formal_mpc_qualified=False)
        with self._lock:
            if epoch != self._epoch or self._stop.is_set():
                return None
            self._periods.append(period)
            self._candidate_monitor.confirm_review(source_start=stamps[0],
                valid=period['complete'] and period['invalid_fraction'] <= .1 and period['mean_um'] is not None)
        return rows, period

    def _cycle_review_loop(self):
        try:
            with (self.directory / 'online_measurements.ndjson').open('x', encoding='utf-8') as measurements, \
                    (self.directory / 'online_periods.ndjson').open('x', encoding='utf-8') as periods:
                while not self._stop.is_set():
                    cycle = self._take_closed_cycle()
                    if cycle is None:
                        self._stop.wait(.01)
                        continue
                    reviewed = self._review_cycle(*cycle)
                    if reviewed is None:
                        continue
                    rows, period = reviewed
                    for row in rows:
                        measurements.write(json.dumps(row, allow_nan=False) + '\n')
                    measurements.flush()
                    periods.write(json.dumps(period, allow_nan=False) + '\n')
                    periods.flush()
                    self._publish_latest(rows[-1])
        except BaseException as exc:
            self._error = exc
            self._stop.set()

    def _add_period(self, row, origin):
        index = int((row["capture_monotonic"] - origin) // self.control_cycle_s)
        if self._bin is not None and index != self._bin["index"]:
            b = self._bin
            n = b["valid_frames"]
            mean = b["sum"] / n if n else None
            variance = max(0, b["squares"] / n - mean * mean) if n else None
            self._periods.append(
                dict(
                    index=b["index"],
                    epoch=row["epoch"],
                    q1=row["q1"],
                    q2=row["q2"],
                    window_start=origin + self.control_cycle_s * b["index"],
                    window_end=origin + self.control_cycle_s * (b["index"] + 1),
                    source_start=b["first"],
                    source_end=b["last"],
                    frames=b["frames"],
                    valid_frames=n,
                    invalid_fraction=1 - n / b["frames"],
                    mean_um=mean,
                    cv_percent=100 * math.sqrt(variance) / mean if mean else None,
                    mean_length_px=b["length_sum"] / n if n else None,
                    max_source_gap_s=b["gap"],
                    complete=bool(
                        b["first"] <= origin + self.control_cycle_s * b["index"] + min(1., self.control_cycle_s / 5)
                        and b["last"] >= origin + self.control_cycle_s * (b["index"] + 1) - min(1., self.control_cycle_s / 5)
                        and b["gap"] <= 0.5
                        and b["frames"] >= math.ceil(self.control_cycle_s)
                    ),
                )
            )
            self._bin = None
        if self._bin is None:
            self._bin = dict(
                index=index,
                first=row["capture_monotonic"],
                last=row["capture_monotonic"],
                frames=0,
                valid_frames=0,
                sum=0.0,
                squares=0.0,
                length_sum=0.0,
                gap=0.0,
            )
        b = self._bin
        b["gap"] = max(b["gap"], row["capture_monotonic"] - b["last"])
        b["last"] = row["capture_monotonic"]
        b["frames"] += 1
        if row["valid"]:
            values = np.asarray(row.get('feedback_conditional_diameters_um',row["conditional_diameters_um"]))
            b["valid_frames"] += 1
            b["sum"] += float(values.mean())
            b["squares"] += float(np.mean(values**2))
            b["length_sum"] += float(np.mean(row.get('feedback_lengths_px',row["lengths_px"])))

    def _publish_latest(self, row):
        temporary = self.directory / "online_latest.tmp.json"
        temporary.write_text(json.dumps(row, allow_nan=False), encoding="utf-8")
        try:
            temporary.replace(self.directory / "online_latest.json")
        except PermissionError as exc:
            # Immutable NDJSON has already been committed. Windows readers may
            # briefly deny replacement of the disposable latest-status view.
            with self._lock:
                self.preview_publish_errors += 1
                self.last_preview_error = repr(exc)

    def _run(self):
        try:
            sink = (
                (self.directory / 'online_candidates.ndjson').open('x', encoding='utf-8')
                if self.review_mode == 'control_cycle'
                else nullcontext(None) if self.reviewed_model is not None
                else (self.directory / "online_measurements.ndjson").open("x", encoding="utf-8")
            )
            with sink as stream:
                while not self._stop.is_set():
                    try:
                        item = self._queue.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    row = self._process(*item)
                    if row is not None:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                        stream.flush()
                        if self.review_mode != 'control_cycle':
                            self._publish_latest(row)
        except BaseException as exc:
            self._error = exc
            self._stop.set()
