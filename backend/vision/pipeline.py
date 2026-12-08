from __future__ import annotations

from dataclasses import dataclass, field
from time import time
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

try:
    from .bead_counter import BeadCounter, BeadResult
    from .channel_region import ChannelRegionDetector, ChannelRegionResult
    from .config import ChannelRegionConfig, DetectorConfig, PipelineConfig
    from .detector import DetectionResult, DropletDetector, PhaseEndpointRefiner
    from .kalman_tracker import KalmanTracker
    from .metrics import MetricsCalculator, MetricsResult
    from .nearest_tracker import NearestTracker
    from .plug_geometry import rectified_axes
    from .rectified_roi import rectify_lower_outer_band
    from .tracker import BaseTracker, TrackingResult
except ImportError:
    from bead_counter import BeadCounter, BeadResult
    from channel_region import ChannelRegionDetector, ChannelRegionResult
    from config import ChannelRegionConfig, DetectorConfig, PipelineConfig
    from detector import DetectionResult, DropletDetector, PhaseEndpointRefiner
    from kalman_tracker import KalmanTracker
    from metrics import MetricsCalculator, MetricsResult
    from nearest_tracker import NearestTracker
    from plug_geometry import rectified_axes
    from rectified_roi import rectify_lower_outer_band
    from tracker import BaseTracker, TrackingResult


DETECTION_TRACE_KEYS = (
    "flow_axis",
    "flow_axis_source",
    "reference_width_px",
    "reference_width_source",
    "minimum_length_px",
    "maximum_length_px",
    "selected_intervals",
    "interval_source",
    "outer_observation_used",
    "phase_diagnostics",
    "recognition_review",
    "within_frame_size_consensus",
)
"""从检测 trace 里取出的 JSON 安全判据量（trace 其余键含 numpy 数组）。"""


@dataclass
class VisionResult:
    frame_index: int
    timestamp: float
    detections: DetectionResult
    tracking: TrackingResult
    beads: BeadResult
    metrics: MetricsResult
    annotated_frame: np.ndarray
    analysis_frame: np.ndarray
    channel_region: ChannelRegionResult
    detection_geometry: dict = field(default_factory=dict)


class VisionPipeline:
    def __init__(self, config: PipelineConfig, logger: Callable[[str], None] | None = None, *,
                 phase_refiner: PhaseEndpointRefiner | None = None) -> None:
        # Research suggestions are recorded only in phase diagnostics. They
        # cannot change detector measurements, size history or tracker inputs.
        self.config = config
        self._log = logger or (lambda _msg: None)
        self.channel_region_detector = ChannelRegionDetector(config.channel_region)
        self._phase_refiner = phase_refiner
        self.detector = DropletDetector(config.detector, config.debug, phase_refiner=phase_refiner)
        self.bead_counter = BeadCounter(config.beads, config.debug)
        self.metrics = MetricsCalculator(config.metrics, logger=self._log)
        self.tracker: BaseTracker = self._build_tracker(config)
        self._frame_index = 0
        self._last_capture_time: float | None = None
        self._strict_last_walls: list[dict] | None = None
        self._reviewed_recognition = None
        self._default_recognition_loader = None

    def enable_default_recognition(self, loader=None) -> None:
        """Select the reviewed default; weights load in the frame worker."""
        if loader is None:
            from .default_recognition import load_default_recognition
            loader=load_default_recognition
        self._default_recognition_loader=loader

    @staticmethod
    def _default_wall_domain(walls,shape):
        """A normalized right image border ends at the last sensor column."""
        height,width=shape
        result=[]
        for wall in walls:
            x1,x2=float(wall['x1'])*width,float(wall['x2'])*width
            if not 0<=x1<x2<=width:raise ValueError('Current wall axial range leaves the sensor')
            a,b=min(x1,width-1.),min(x2,width-1.)
            slope=(float(wall['y2'])-float(wall['y1']))/(x2-x1)
            result.append(dict(wall,x1=a/width,x2=b/width,
                y1=float(wall['y1'])+slope*(a-x1),y2=float(wall['y1'])+slope*(b-x1)))
        return result

    def configure_reviewed_recognition(self, model, *, walls: list[dict], source_shape: tuple[int, int],
                                      ignored_ranges=(), sources: dict[str, str] | None = None,
                                      temporal_review=None) -> None:
        """Install preloaded weights off the acquisition thread; bind their geometry."""
        direction = {'negative':'right_to_left','positive':'left_to_right'}.get(self.config.metrics.flow_direction)
        if (len(walls) != 2 or len(source_shape) != 2 or min(source_shape) < 8
                or model.metadata.get('flow_direction') != direction):
            raise ValueError('reviewed recognition requires matching walls, source dimensions and flow direction')
        if callable(getattr(model,'new_session',None)):
            model = model.new_session()
        if temporal_review is not None and not callable(getattr(model,'review_temporal_frame',None)):
            raise ValueError('Selected recognition model does not support temporal review')
        self._reviewed_recognition = dict(model=model,walls=[dict(w) for w in walls],shape=tuple(source_shape),
            ignored_ranges=[list(p) for p in ignored_ranges],sources=dict(sources or {}),temporal_review=temporal_review)
        self.reset()

    def clear_reviewed_recognition(self) -> None:
        self._reviewed_recognition = None

    def invalidate_reviewed_recognition(self, reason: str) -> None:
        if self._reviewed_recognition is not None:
            model = self._reviewed_recognition['model']
            if callable(getattr(model,'reset_feedback',None)):
                model.reset_feedback()
            if self._reviewed_recognition.get('default_shared'):
                self._reviewed_recognition=None
                self.reset()
                return
            self._reviewed_recognition['invalidated'] = str(reason)
            self.reset()

    def configure_expected_diameter(self, diameter_um: float, pixel_to_micron: float) -> None:
        self.detector.configure_expected_diameter(diameter_um, pixel_to_micron)

    def apply_tuning_config(
        self,
        detector_config: DetectorConfig,
        channel_region_config: ChannelRegionConfig,
    ) -> None:
        """Apply saved tuning to subsequent frames without resetting run metrics."""
        detector = DetectorConfig(**vars(detector_config))
        channel_region = ChannelRegionConfig(**vars(channel_region_config))
        # Build the detector before publishing it so invalid input cannot leave
        # the live pipeline half-updated.
        replacement_detector = DropletDetector(detector, self.config.debug, phase_refiner=self._phase_refiner)
        self.config.detector = detector
        self.config.channel_region = channel_region
        self.detector = replacement_detector
        # A resolved channel region defines the track coordinate system. Keep
        # that result for the current run and use the new calibration settings
        # at the next reset; restarting it mid-period could clear tracking and
        # cumulative metrics. During startup collection it is safe to restart.
        self.channel_region_detector.config = channel_region
        if self._frame_index == 0 or self.channel_region_detector.result.status == "collecting":
            self.channel_region_detector.reset()

    def _build_tracker(self, config: PipelineConfig) -> BaseTracker:
        if config.tracker.tracker_type == "kalman":
            return KalmanTracker(config.tracker)
        return NearestTracker(config.tracker)

    def reset(self) -> None:
        self._last_capture_time = None
        self.channel_region_detector.reset()
        self.detector.reset_adaptive_size()
        self.tracker.reset()
        self.metrics.reset()
        self._frame_index = 0
        self._strict_last_walls = None

    def process_frame(self, frame: np.ndarray, *, timestamp: float | None = None,
                      current_wall_lines: list[dict] | None = None,
                      wall_rejection_reason: str = "") -> VisionResult:
        prepared = self.prepare_frame(frame, timestamp=timestamp, current_wall_lines=current_wall_lines,
                                      wall_rejection_reason=wall_rejection_reason)
        return self.finish_prepared_frame(prepared)

    def prepare_frame(self, frame: np.ndarray, *, timestamp: float | None = None,
                      current_wall_lines: list[dict] | None = None,
                      wall_rejection_reason: str = "") -> dict:
        """Locate the current source and run candidate detection before review."""
        if timestamp is not None:
            if not np.isfinite(timestamp) or (self._last_capture_time is not None and timestamp <= self._last_capture_time):
                raise ValueError("frame acquisition time must be finite and strictly increasing")
            self._last_capture_time = timestamp
        self._frame_index += 1
        strict_walls = current_wall_lines is not None
        rectified_for_detection = False
        if strict_walls:
            if len(current_wall_lines) == 2:
                channel_region = ChannelRegionResult("localized", 1.0,
                                                     "当前帧管壁已定位", current_wall_lines)
                from .rectified_roi import rectify_channel_frame
                roi_frame = rectify_channel_frame(frame, current_wall_lines)
                if roi_frame is None:
                    wall_rejection_reason = "rectification_failed"
            else:
                roi_frame = None
            if roi_frame is None:
                channel_region = ChannelRegionResult("rejected", 0.0,
                                                     wall_rejection_reason or "current_walls_missing")
                roi_frame = frame
                if self._strict_last_walls is not None:
                    self.tracker.reset()
                    self.metrics.reset()
                self._strict_last_walls = None
            else:
                if self._strict_last_walls is None or self._walls_shifted(
                        self._strict_last_walls, current_wall_lines, frame.shape[:2]):
                    self.tracker.reset()
                    self.metrics.reset()
                self._strict_last_walls = [dict(line) for line in current_wall_lines]
                rectified_for_detection = True
        else:
            channel_region = self._update_channel_region(frame)
            roi_frame, _roi_offset, rectified_for_detection = self._apply_roi(frame)

        reviewed_transform = None
        if self._reviewed_recognition is not None and self._reviewed_recognition.get('default_shared'):
            previous=self._reviewed_recognition
            walls=current_wall_lines if strict_walls else self._effective_wall_lines()
            direction={'negative':'right_to_left','positive':'left_to_right'}.get(self.config.metrics.flow_direction)
            if (len(walls)!=2 or frame.shape[:2]!=previous['shape'] or direction!=previous['model'].metadata.get('flow_direction')
                    or self._walls_shifted(previous['walls'],walls,frame.shape[:2])):
                if callable(getattr(previous['model'],'reset_feedback',None)):previous['model'].reset_feedback()
                self._reviewed_recognition=None
                self.tracker.reset()
                self.metrics.reset()
        if self._default_recognition_loader is not None and self._reviewed_recognition is None:
            walls=current_wall_lines if strict_walls else self._effective_wall_lines()
            if len(walls)==2 and channel_region.status not in {'collecting','rejected'}:
                walls=self._default_wall_domain(walls,frame.shape[:2])
                direction={'negative':'right_to_left','positive':'left_to_right'}.get(self.config.metrics.flow_direction)
                model,sources=self._default_recognition_loader(flow_direction=direction)
                self._reviewed_recognition=dict(model=model.new_session(),walls=[dict(w) for w in walls],shape=frame.shape[:2],
                    ignored_ranges=[],sources=sources,default_shared=True)
            elif channel_region.status not in {'collecting','rejected'}:
                channel_region=ChannelRegionResult('rejected',0.,'默认液滴模型等待有效通道内壁定位')
        if self._reviewed_recognition is not None:
            binding = self._reviewed_recognition
            walls = current_wall_lines if strict_walls else self._effective_wall_lines()
            if binding.get('default_shared') and len(walls)==2:walls=self._default_wall_domain(walls,frame.shape[:2])
            direction = {'negative':'right_to_left','positive':'left_to_right'}.get(self.config.metrics.flow_direction)
            if (binding.get('invalidated') or direction != binding['model'].metadata.get('flow_direction')
                    or frame.shape[:2] != binding['shape'] or len(walls) != 2
                    or self._walls_shifted(binding['walls'], walls, frame.shape[:2])):
                channel_region = ChannelRegionResult('rejected',0.,'reviewed recognition geometry changed; rebind current chip')
            elif channel_region.status not in {'collecting','rejected'}:
                from .review_coordinates import bounded_channel_view
                raw_gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) if frame.ndim==3 else frame
                roi_frame, reviewed_transform, _ = bounded_channel_view(raw_gray,walls)
                rectified_for_detection = True

        gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY) if roi_frame.ndim == 3 else roi_frame
        outer_gray = None
        if rectified_for_detection:
            walls = current_wall_lines if strict_walls else self._effective_wall_lines()
            outer = rectify_lower_outer_band(frame, walls)
            if outer is not None:
                outer_gray = cv2.cvtColor(outer, cv2.COLOR_BGR2GRAY) if outer.ndim == 3 else outer
        # 检测参考几何只在扶正图上才有意义；普通 ROI 裁剪回退到名义配置并注明原因。
        detection_geometry = self._detection_geometry(roi_frame, rectified_for_detection)
        detection_geometry['source_to_view'] = reviewed_transform
        import hashlib
        detection_geometry['source_frame_sha256']=hashlib.sha256(frame.tobytes()).hexdigest()
        detection_geometry['source_shape']=list(frame.shape)
        detection_geometry['capture_monotonic']=timestamp
        detection_geometry['recognition_walls']=walls if reviewed_transform is not None else []
        binding = self._reviewed_recognition
        prepared_model = None
        if (binding is not None and channel_region.status not in {'collecting', 'rejected'}
                and callable(getattr(binding['model'], 'prepare', None))):
            prepared_model = binding['model'].prepare(gray, ignored_ranges=binding['ignored_ranges'])
        return dict(frame=frame, gray=gray, roi_frame=roi_frame, outer_gray=outer_gray,
                    timestamp=timestamp, frame_index=self._frame_index, channel_region=channel_region,
                    detection_geometry=detection_geometry, binding=binding, prepared_model=prepared_model)

    def review_prepared_frames(self, frames: list[dict], *, encoder_batch_size: int = 32,
                               cancelled: Callable[[], bool] | None = None) -> list[dict | None]:
        """Run the expensive review only after the caller closes its cycle."""
        results = [None] * len(frames)
        eligible = [i for i, frame in enumerate(frames) if frame['prepared_model'] is not None]
        for start in range(0, len(eligible), 16):
            if cancelled is not None and cancelled():
                raise RuntimeError('Control-cycle model review cancelled')
            indices = eligible[start:start + 16]
            binding = frames[indices[0]]['binding']
            if binding is not self._reviewed_recognition or any(frames[i]['binding'] is not binding for i in indices):
                raise ValueError('Recognition geometry or model changed during the capture cycle')
            model = binding['model']
            images = [frames[i]['gray'] for i in indices]
            prepared = [frames[i]['prepared_model'] for i in indices]
            review_many = getattr(model, 'review_many', None)
            reviewed = (review_many(images, prepared, encoder_batch_size=encoder_batch_size)
                        if callable(review_many) else [model.review(image, source) for image, source in zip(images, prepared)])
            if len(reviewed) != len(indices):
                raise ValueError('Every prepared frame requires its own review result')
            for index, result in zip(indices, reviewed):
                results[index] = result
        binding = self._reviewed_recognition
        settings = binding.get('temporal_review') if binding is not None else None
        if settings is not None:
            originals = results.copy()
            for index in range(1,len(frames)-1):
                triplet = frames[index-1:index+2]
                reports = originals[index-1:index+2]
                if not all(report is not None and frame['binding'] is binding for frame,report in zip(triplet,reports)):
                    continue
                stamps = [frame['timestamp'] for frame in triplet]
                identity = {frame['detection_geometry']['source_frame_sha256'] for frame in triplet}
                if any(stamp is None for stamp in stamps) or len(identity) != 3:
                    continue
                if cancelled is not None and cancelled():
                    raise RuntimeError('Control-cycle model review cancelled')
                middle = triplet[1]
                results[index] = binding['model'].review_temporal_frame(middle['gray'],middle['prepared_model'],
                    reports[1],reports[0],reports[2],timestamps=stamps,settings=settings)
        return results

    def finish_prepared_frame(self, prepared: dict, recognition_result: dict | None = None) -> VisionResult:
        """Commit reviewed source observations to tracking and statistics."""
        import hashlib
        frame, gray = prepared['frame'], prepared['gray']
        roi_frame, outer_gray = prepared['roi_frame'], prepared['outer_gray']
        timestamp = prepared['timestamp']
        channel_region = prepared['channel_region']
        detection_geometry = prepared['detection_geometry']
        binding = prepared['binding']
        if hashlib.sha256(frame.tobytes()).hexdigest() != detection_geometry['source_frame_sha256']:
            raise ValueError('Prepared recognition source image changed')
        if binding is not None and channel_region.status not in {'collecting', 'rejected'}:
            if binding is not self._reviewed_recognition or binding.get('invalidated'):
                raise ValueError('Recognition binding changed before cycle results were committed')
            model_context = prepared['prepared_model']
            current = getattr(binding['model'], 'feedback_context_current', None)
            if model_context is not None and callable(current) and not current(model_context):
                raise ValueError('Recognition session changed before cycle results were committed')
            if recognition_result is None and model_context is not None:
                recognition_result = binding['model'].review(gray, model_context)
            if self.config.detector.measurement_mode == 'generation_plug' and recognition_result is not None:
                from .special_case_gate import generation_gate_evidence

                direction = getattr(binding['model'], 'metadata', {}).get('flow_direction', 'right_to_left')
                detection_geometry['special_case_gate'] = generation_gate_evidence(
                    gray, source_sha256=detection_geometry['source_frame_sha256'], prepared=model_context,
                    accepted_intervals=recognition_result['intervals'], flow_direction=direction)
        if channel_region.status in {"collecting", "rejected"}:
            # The channel-region check is a true prerequisite: startup samples
            # must not produce full-frame detections or PID-valid measurements
            # before the effective channel has been established.
            detections = DetectionResult(
                centers=[],
                radii=[],
                debug_image=np.empty((0, 0, 3), dtype=np.uint8),
                helper_mask=np.zeros(gray.shape[:2], dtype=np.uint8),
                diameter_valid=[],
                plug_lengths_px=[],
                equivalent_diameters_px=[],
            )
        elif binding is not None:
            detections = self._detect_reviewed(gray, detection_geometry, result=recognition_result)
        else:
            detections = self.detector.detect(
                gray,
                channel_width_px=detection_geometry["channel_width_px"],
                flow_axis=detection_geometry["flow_axis"],
                outer_observation=outer_gray,
                trace=detection_geometry["trace"], profile_diagnostics=False)
        if self.config.detector.measurement_mode=='generation_plug' and detections.plug_lengths_px:
            from .frame_consensus import frame_size_consensus
            measured=detection_geometry['trace'].get('recognition_review',{}).get('metric_lengths_px',detections.plug_lengths_px)
            valid=[i for i,v in enumerate(measured) if v>0 and (not detections.diameter_valid or detections.diameter_valid[i])]
            consensus=frame_size_consensus([measured[i] for i in valid])
            if not detections.diameter_valid:
                detections.diameter_valid=[True]*len(detections.centers)
            for local,index in enumerate(valid):
                if not consensus['included'][local]:detections.diameter_valid[index]=False
            consensus['detection_indices']=valid
            detection_geometry['trace']['within_frame_size_consensus']=consensus
        tracking = self.tracker.update(detections.centers, detections.radii, timestamp=timestamp)
        self._align_tracks_to_current_detections(tracking, detections)
        confirmed_observed_tracks = [
            track
            for track in tracking.active_tracks
            if "detection_index" in track.metadata
            and bool(track.is_confirmed)
            and int(track.age) >= int(self.config.metrics.min_track_age_for_count)
        ]
        beads = self.bead_counter.count(confirmed_observed_tracks, gray, detections.helper_mask)
        metrics = self.metrics.update(
            tracking,
            beads,
            frame_height=int(roi_frame.shape[0]),
            frame_width=int(roi_frame.shape[1]),
            timestamp=timestamp,
        )
        if channel_region.status == "rejected":
            metrics.control.valid_for_control = False
            metrics.control.reason = channel_region.reason
        # The realtime system no longer renders recognition guides. Keep the
        # source reference so analysis does not allocate another full frame.
        annotated = frame

        return VisionResult(
            frame_index=prepared['frame_index'],
            timestamp=float(timestamp if timestamp is not None else time()),
            detections=detections,
            tracking=tracking,
            beads=beads,
            metrics=metrics,
            annotated_frame=annotated,
            analysis_frame=roi_frame,
            channel_region=channel_region,
            detection_geometry=self._detection_geometry_summary(
                detection_geometry,
                detected=channel_region.status not in {"collecting", "rejected"}),
        )

    def _detect_reviewed(self, gray: np.ndarray, geometry: dict, *, result: dict | None = None) -> DetectionResult:
        """Keep complete endpoint lengths through the normal tracker/metrics path."""
        from .plug_geometry import equivalent_sphere_diameter_px
        binding = self._reviewed_recognition
        if result is None:
            result = binding['model'].predict(gray,ignored_ranges=binding['ignored_ranges'])
        span = gray.shape[0]-1
        config = self.config.detector
        result['volume_correction'] = float(config.generation_volume_correction)
        depth = span*config.generation_channel_height_um/config.generation_channel_width_um
        metric_lengths = [float(b-a) for a,b in result['intervals']]
        if getattr(binding['model'],'measurement_coordinates','rectified_index') == 'source_channel_metric':
            from .review_coordinates import source_channel_measurements
            measurements = source_channel_measurements(result['intervals'],geometry['source_to_view'],gray.shape,
                known_width_um=config.generation_channel_width_um,depth_um=config.generation_channel_height_um,
                volume_correction=config.generation_volume_correction)
            ratios = [row['length_width_ratio'] for row in measurements]
            metric_lengths = [ratio*span for ratio in ratios]
            result['source_channel_length_ratios'] = ratios
            result['source_channel_measurements'] = measurements
            result['measurement_scale_source'] = 'configured channel width with source-image inner walls'
        result['metric_lengths_px'] = metric_lengths
        from .recognition_observation import observation_summary
        result['observation'] = observation_summary(result)
        centers, lengths, diameters = [], [], []
        mask = np.zeros(gray.shape,np.uint8)
        for (left,right),metric_length in zip(result['intervals'],metric_lengths):
            length = float(right-left)
            diameter = float(equivalent_sphere_diameter_px(metric_length,depth,span,config.generation_volume_correction))
            centers.append(np.array([(left+right)/2,span/2],float))
            lengths.append(length);diameters.append(diameter)
            mask[:,max(0,int(np.floor(left))):min(gray.shape[1],int(np.ceil(right))+1)] = 255
        geometry['trace'].update(interval_source=result.get('interval_source','reviewed_cnn_endpoint_dino'),selected_intervals=result['intervals'],
            recognition_review=dict(result,source_sha256=binding['sources']))
        return DetectionResult(centers=centers,radii=[d/2 for d in diameters],debug_image=np.empty((0,0,3),np.uint8),
            helper_mask=mask,diameter_valid=[True]*len(centers),plug_lengths_px=lengths,equivalent_diameters_px=diameters)

    @staticmethod
    def _detection_geometry_summary(geometry: dict, *, detected: bool) -> dict:
        """把检测参考几何整理成 JSON 安全的结果字段，供一致性与审计核对。"""
        trace = geometry.get("trace") or {}
        reported = {key: trace[key] for key in DETECTION_TRACE_KEYS if key in trace}
        return {
            "rectified": bool(geometry.get("rectified")),
            "flow_axis": geometry.get("flow_axis"),
            "channel_width_px": geometry.get("channel_width_px"),
            "reference_source": geometry.get("reference_source"),
            "axes": geometry.get("axes"),
            "source_frame_sha256": geometry.get('source_frame_sha256'),
            "source_shape": geometry.get('source_shape'),
            "capture_monotonic": geometry.get('capture_monotonic'),
            "special_case_gate": geometry.get('special_case_gate'),
            "recognition_walls": geometry.get('recognition_walls',[]),
            "detector_reported": reported,
            "detection_skipped_reason": None if detected else "channel_region_not_established",
        }

    def _detection_geometry(self, roi_frame: np.ndarray, rectified: bool) -> dict:
        """检测参考几何：**只有扶正图**才能给出本帧的横向索引跨度。

        非扶正 ROI（旧路径的裁剪窗口）没有扶正轴向可言，参考宽只能回退到配置的名义
        几何，并在 ``reference_source`` 里写明回退原因——不让调用方误以为它来自本帧。
        """
        trace: dict = {}
        if not rectified or roi_frame is None or getattr(roi_frame, "size", 0) == 0:
            return {"rectified": False, "channel_width_px": None, "flow_axis": None,
                    "reference_source": "not_rectified_roi_config_nominal_fallback",
                    "axes": None, "trace": trace}
        axes = rectified_axes(roi_frame.shape[:2])
        return {"rectified": True,
                "channel_width_px": float(axes.transverse_index_span),
                "flow_axis": axes.flow_axis,
                "reference_source": "frame_rectified_geometry",
                "axes": axes.to_dict(), "trace": trace}

    @staticmethod
    def _walls_shifted(previous: list[dict], current: list[dict], shape: tuple[int, int]) -> bool:
        height, width = shape
        def coords(lines):
            ordered = sorted(lines, key=lambda line: float(line["y1"]) + float(line["y2"]))
            return [float(line[key]) * (height if key.startswith("y") else width)
                    for line in ordered for key in ("x1", "y1", "x2", "y2")]
        return max(abs(a - b) for a, b in zip(coords(previous), coords(current))) > 3.0

    def process_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        display: bool = False,
        max_frames: Optional[int] = None,
    ) -> List[VisionResult]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        return self._process_capture(cap, fps=fps, output_path=output_path, display=display, max_frames=max_frames)

    def process_camera(
        self,
        camera_index: int = 0,
        output_path: Optional[str] = None,
        display: bool = False,
        max_frames: Optional[int] = None,
    ) -> List[VisionResult]:
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {camera_index}")
        return self._process_capture(cap, fps=30.0, output_path=output_path, display=display, max_frames=max_frames)

    def _process_capture(
        self,
        cap: cv2.VideoCapture,
        fps: float,
        output_path: Optional[str],
        display: bool,
        max_frames: Optional[int],
    ) -> List[VisionResult]:
        results: List[VisionResult] = []
        writer: Optional[cv2.VideoWriter] = None

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                result = self.process_frame(frame)
                results.append(result)

                if output_path:
                    if writer is None:
                        h, w = result.annotated_frame.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(output_path, fourcc, fps if fps > 0 else 30.0, (w, h))
                    writer.write(result.annotated_frame)

                if display:
                    cv2.imshow("VisionPipeline", result.annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                if max_frames is not None and len(results) >= max_frames:
                    break
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if display:
                cv2.destroyAllWindows()

        return results

    def current_channel_region(self) -> ChannelRegionResult:
        manual_lines = list(getattr(self.config.roi, "wall_lines", []) or [])
        if len(manual_lines) == 2:
            return ChannelRegionResult("manual", 1.0, "采用用户选择的两条管壁", manual_lines)
        if self.config.roi.enabled and bool(getattr(self.config.roi, "user_defined", True)):
            return ChannelRegionResult("manual", 1.0, "采用用户设置的矩形 ROI")
        return self.channel_region_detector.result

    def _update_channel_region(self, frame: np.ndarray) -> ChannelRegionResult:
        current = self.current_channel_region()
        if current.status == "manual":
            return current
        previous_status = self.channel_region_detector.result.status
        result = self.channel_region_detector.add_frame(frame)
        if result.status != previous_status and result.status in {"calibrated", "fallback"}:
            self._log(
                "[VISION][CHANNEL_REGION] "
                f"status={result.status} confidence={result.confidence:.3f} reason={result.reason}"
            )
            if result.status == "calibrated":
                # The coordinate system changes from full-frame to rectified
                # ROI once startup calibration completes. Old tracks must not
                # be matched across that boundary.
                self.tracker.reset()
                self.metrics.reset()
        return result

    def _effective_wall_lines(self) -> list[dict[str, object]]:
        manual_lines = list(getattr(self.config.roi, "wall_lines", []) or [])
        if len(manual_lines) == 2:
            return manual_lines
        result = self.channel_region_detector.result
        return list(result.wall_lines) if result.status == "calibrated" else []

    def _apply_roi(self, frame: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int], bool]:
        """返回 ``(检测输入图, 偏移, 是否扶正图)``。

        第三个分量是必须的：只有扶正图才有「本帧横向索引跨度」可言；普通 ROI 裁剪
        只能回退到名义几何，调用方必须能分辨这两者。
        """
        rectified = self.rectify_selected_channel(frame)
        if rectified is not None:
            return rectified, (0, 0), True
        if not self.config.roi.enabled or not bool(getattr(self.config.roi, "user_defined", True)):
            return frame.copy(), (0, 0), False

        h, w = frame.shape[:2]
        x0, x1, y0, y1, crop_top = self.config.roi.resolve(w, h)
        cropped = frame[y0:y1, x0:x1]
        if crop_top > 0:
            cropped = cropped[crop_top:, :]
        return cropped, (x0, y0 + crop_top), False

    def rectify_selected_channel(self, frame: np.ndarray) -> np.ndarray | None:
        wall_lines = self._effective_wall_lines()
        if len(wall_lines) != 2:
            return None
        try:
            from .rectified_roi import rectify_channel_frame
        except ImportError:
            from rectified_roi import rectify_channel_frame
        return rectify_channel_frame(frame, wall_lines)

    @staticmethod
    def _align_tracks_to_current_detections(
        tracking: TrackingResult,
        detections: DetectionResult,
    ) -> None:
        detection_by_track = {
            int(track_id): int(detection_index)
            for track_id, detection_index in tracking.matched_pairs
        }
        for track in tracking.active_tracks:
            detection_index = detection_by_track.get(int(track.id))
            if detection_index is None:
                track.metadata.pop("detection_index", None)
                track.metadata.pop("observed_radius", None)
                track.metadata.pop("diameter_valid", None)
                continue
            if detection_index < 0 or detection_index >= len(detections.centers):
                continue
            track.position = np.asarray(detections.centers[detection_index], dtype=np.float32)
            track.metadata["detection_index"] = float(detection_index)
            diameter_valid = (
                bool(detections.diameter_valid[detection_index])
                if detection_index < len(detections.diameter_valid)
                else True
            )
            track.metadata["diameter_valid"] = 1.0 if diameter_valid else 0.0
            if diameter_valid:
                track.metadata["observed_radius"] = float(detections.radii[detection_index])
                if detection_index < len(detections.plug_lengths_px):
                    track.metadata["plug_length_px"] = float(
                        detections.plug_lengths_px[detection_index]
                    )
                if detection_index < len(detections.equivalent_diameters_px):
                    track.metadata["equivalent_diameter_px"] = float(
                        detections.equivalent_diameters_px[detection_index]
                    )
            else:
                track.metadata.pop("observed_radius", None)
