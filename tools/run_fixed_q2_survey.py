"""Bounded three-minute fixed-Q2 survey using the verified capture lifecycle."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.pid_control.model_library import ModelLibrary
from backend.orchestrator.random_survey import design_errors, delivery_budget, observation_seconds
from backend.pump_hardware.invariants import q1_is_strictly_above_q2
from backend.vision.measurement_readiness import readiness_errors
from backend.vision.config import DetectorConfig
from backend.vision.default_recognition import load_default_recognition
from backend.vision.online_observer import OnlineDropletObserver
from tools import run_r1_front4_live as live
from tools.plant_flow_transient_capture import CaptureLifecycleError, declared, live_effective_config
from tools.run_q1_response import OnlineResponseRecorder, ResponseSession, registration_patch


def validate(plan: dict) -> list[str]:
    errors = live.validate_session_plan(plan)
    stages = plan.get("identification_stages", [])
    randomized = "sampling_design" in plan
    interior_point = plan.get("interior_point", False)
    if type(interior_point) is not bool or (interior_point and randomized):
        return errors + ["An interior point requires an explicit nonrandomized plan"]
    if randomized:
        errors.extend(design_errors(stages, plan["sampling_design"], plan.get("private_context_key", "")))
        if errors:
            return errors
    if not isinstance(stages, list) or not 1 <= len(stages) <= (128 if randomized else 3):
        return errors + ["Require one to three explicit survey points"]
    if interior_point and (len(stages) != 1 or plan.get('capture_intent') != 'online_identification'):
        return errors + ['Interior point requires one online identification stage']
    burst = plan.get("capture_plan", {}).get("diagnostic_burst_s", 0.)
    if isinstance(burst, bool) or not isinstance(burst, (int, float)) or not math.isfinite(burst) or not 0. <= burst <= 2.:
        errors.append("diagnostic_burst_s must be between 0 and 2 seconds")
    elif burst and (len(stages) != 2 or stages[0].get("stage_kind") != "reference"
            or stages[1].get("stage_kind") != "adaptation" or stages[0].get("q1_ul_min") == stages[1].get("q1_ul_min")
            or any(not isinstance(stage.get("label"), str) or not stage["label"].strip()
                   or stage["label"] in {"storage_pilot", "precommand", "transition"} for stage in stages)
            or stages[0]["label"] == stages[1]["label"]):
        errors.append("Diagnostic full-rate bursts require a single reference-to-adaptation flow change")
    previous = None
    for stage in stages:
        q1, q2 = stage.get("q1_ul_min"), stage.get("q2_ul_min")
        if (isinstance(q1, bool) or not isinstance(q1, (int, float))
                or not math.isfinite(q1) or (interior_point and not 30 <= q1 <= 110)
                or (not randomized and not interior_point and q1 not in range(30, 111, 10))
                or (not randomized and stage.get("stage_kind") == "conditioning_transition")
                or q2 != 20. or stage.get("duration_s") != (observation_seconds(stage) if randomized else 180.)):
            errors.append("Require requested Q1 grid30..110, Q2=20 and180 seconds")
            continue
        if not randomized and not burst and previous is not None and q1 - previous != 10:
            errors.append("Survey points must ascend by10")
        if not randomized and burst and previous is not None and abs(q1 - previous) != 10:
            errors.append("Diagnostic survey points must differ by10")
        previous = q1
    if errors:
        return errors
    flow = plan["flow_plan"]
    if interior_point:
        label = stages[0].get('label')
        if not isinstance(label, str) or not label.strip() or label in {'storage_pilot', 'precommand', 'transition'}:
            errors.append('Interior point requires a distinct observation label')
    if randomized or burst or interior_point:
        for stage in stages:
            for channel in (1, 2):
                bounds = flow.get(f"q{channel}_allowed_range_ul_min", [])
                if len(bounds) != 2 or not bounds[0] <= stage[f"q{channel}_ul_min"] <= bounds[1]:
                    errors.append("Survey targets or transitions outside declared flow range")
        if randomized and flow.get("max_step_ul_min", 0.) < plan["sampling_design"]["config"]["max_step_ul_min"]:
            errors.append("Random routing step exceeds apparatus step limit")
        if burst and abs(stages[1]["q1_ul_min"] - stages[0]["q1_ul_min"]) > flow.get("max_step_ul_min", 0.):
            errors.append("Diagnostic step exceeds apparatus step limit")
        if errors:
            return errors
    first = stages[0]
    if (flow["baseline_q1_ul_min"], flow["baseline_q2_ul_min"]) != (first["q1_ul_min"], 20.):
        errors.append("Initial flows must equal first survey point")
    if flow.get("steps") != []:
        errors.append("Additional legacy steps are not supported")
    transaction_seconds = flow.get("transaction_budget_s", 60.)
    if (isinstance(transaction_seconds, bool) or not isinstance(transaction_seconds, (int, float))
            or not math.isfinite(transaction_seconds) or not 10. <= transaction_seconds <= 60.):
        return errors + ["Transaction budget must be between10 and60 seconds"]
    required = delivery_budget(stages, transaction_seconds)
    cap = flow.get("max_cumulative_delivery_each_ul", 0.)
    if (isinstance(cap, bool) or not isinstance(cap, (int, float))
            or not math.isfinite(cap) or not max(required) <= cap <= 950.):
        errors.append("Insufficient full observation, transaction and stop budget")
        return errors
    usable = flow.get("usable_confirmed_ul", {})
    for phase in ("oil", "water"):
        value = usable.get(phase)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < cap + 30.):
            errors.append("Confirmed liquid must cover cap and stop reserve")
    if not plan.get("private_context_key"):
        errors.append("Current private context is required")
    return errors


class OnlineSurveyRecorder(OnlineResponseRecorder):
    def __init__(self, *, diagnostic_bursts=None, **kwargs):
        super().__init__(recognition_fps=20., **kwargs)
        self._diagnostic_bursts = {} if diagnostic_bursts is None else dict(diagnostic_bursts)

    def full_rate(self, name: str, elapsed: float) -> bool:
        # Persist original packets in short declared windows. The online
        # observer still receives its normal 20 Hz samples.
        return any(start <= elapsed < end for start, end in self._diagnostic_bursts.get(name, ()))


def diagnostic_bursts(plan: dict) -> dict:
    seconds = float(plan.get("capture_plan", {}).get("diagnostic_burst_s", 0.))
    if not seconds:
        return {}
    reference, target = plan["identification_stages"]
    # Keep late windows away from the actual phase change so their timing
    # cannot migrate into the following phase while frames are in flight.
    reference_end = float(reference["duration_s"]) - 5.
    target_end = float(target["duration_s"]) - 5.
    return {"storage_pilot": [(0., seconds)], "transition": [(0., seconds)],
            reference["label"]: [(reference_end - seconds, reference_end)],
            target["label"]: [(0., seconds), (target_end - seconds, target_end)]}


class FixedQ2SurveySession(ResponseSession):
    def __init__(self, *, online_recognition: bool = False, reviewed_model=None, model_sources=None, **kwargs):
        super().__init__(**kwargs)
        self._online_recognition_enabled = online_recognition
        self._recognition_model = reviewed_model
        self._recognition_sources = model_sources or {}

    def run(self) -> dict:
        self._require_measurement_readiness()
        if self._online_recognition_enabled and self._recognition_model is None:
            self._recognition_model, self._recognition_sources = load_default_recognition(
                flow_direction=self.plan['flow_direction'])
        return super().run()

    def _require_measurement_readiness(self) -> None:
        errors = readiness_errors(self.plan)
        if errors:
            raise CaptureLifecycleError('; '.join(errors))
        if (self.plan.get('capture_intent') == 'online_identification'
                and not getattr(self, '_online_recognition_enabled', False)):
            raise CaptureLifecycleError('Online identification requires the online recognition recorder')

    def _register_geometry(self):
        walls = super()._register_geometry()
        if not self._online_recognition_enabled:
            return walls
        import cv2

        reference = cv2.imread(str(self.output_dir / 'pre_start.png'), 0)
        registration = json.loads((self.output_dir / 'registered_geometry.json').read_text(encoding='utf-8'))
        patch = list(registration['reference_patch_px'])
        patch[0] += registration['dx']
        patch[1] += registration['dy']
        config = self.plan['online_recognition']
        observer = OnlineDropletObserver(directory=self.output_dir / 'online',
            detector_config=DetectorConfig(generation_channel_width_um=config['channel_width_um'],
                generation_channel_height_um=config['channel_depth_um']), walls=walls, scale=1.,
            reference=reference, reference_patch=patch, reviewed_model=self._recognition_model,
            flow_direction=self.plan['flow_direction'], model_sources=self._recognition_sources, clock=self._clock,
            maximum_pending_frames=20)
        self.sink.start_observer(observer)
        return walls

    def _check_geometry(self) -> None:
        super()._check_geometry()
        observer = getattr(self.sink, 'observer', None)
        if observer is not None:
            health = observer.health_snapshot()
            if health is None or self._clock() - health['capture_monotonic'] > 2. or not health['geometry_valid']:
                raise CaptureLifecycleError('Online identification geometry or camera source is unavailable')

    def _record(self, event: str) -> None:
        observer = getattr(self.sink, 'observer', None)
        if observer is not None and event.startswith('segment_'):
            stage = self.segment_records[-1]
            if event.endswith('_started') and stage.get('measurement_eligible', True):
                observer.set_workpoint(stage['q1_ul_min'], stage['q2_ul_min'], stage['observation_started_monotonic'])
            else:
                if event.endswith('_finished'):
                    periods = observer.periods()
                    stage['online_measurement_summary'] = dict(periods=len(periods),
                        valid_frames=sum(p['valid_frames'] for p in periods),
                        reviewed_frames=sum(p['frames'] for p in periods), data_status='pending_review',
                        feedback_control_enabled=False)
                observer.suspend_feedback()
        super()._record(event)

    def _start_infusion(self) -> None:
        self._require_measurement_readiness()
        if getattr(self, '_online_recognition_enabled', False) and getattr(self.sink, 'observer', None) is None:
            raise CaptureLifecycleError('Online observer must start before infusion')
        started = self._clock()
        super()._start_infusion()
        if self._clock() - started > self.plan["flow_plan"].get("transaction_budget_s", 60.):
            raise CaptureLifecycleError("Initial start exceeded transaction budget")

    def _run_segments(self) -> None:
        self._require_measurement_readiness()
        if "sampling_design" in self.plan or self.plan.get("interior_point"):
            errors = validate(self.plan)
            if errors:
                raise CaptureLifecycleError('; '.join(errors))
        if not self._geometry_registered:
            raise CaptureLifecycleError("Current geometry is not registered")
        transaction_seconds = self.plan["flow_plan"].get("transaction_budget_s", 60.)
        diagnostic = bool(self.plan.get("capture_plan", {}).get("diagnostic_burst_s", 0.))
        observer = getattr(self.sink, 'observer', None)
        for index, stage in enumerate(self.plan["identification_stages"], 1):
            # Zero-observation routing stages must still stop on capture faults.
            self._raise_reader_error()
            check_capture = getattr(self.sink, 'check', None)
            if callable(check_capture):
                check_capture()
            if (self.output_dir / 'STOP').exists():
                raise CaptureLifecycleError('Operator STOP before survey transaction')
            self._require_measurement_readiness()
            self._check_geometry()
            self._update_delivery()
            target = (stage["q1_ul_min"], stage["q2_ul_min"])
            duration = observation_seconds(stage) if "sampling_design" in self.plan else 180.
            rates = tuple(max(old, new + .5) for old, new in zip(self._upper_rates, target))
            if any(used + rate * (duration + transaction_seconds + 30.) / 60. > self._delivery_limit_ul
                   for used, rate in zip(self._delivery_ul, rates)):
                raise CaptureLifecycleError("Insufficient full-node and stop reserve")
            command = None
            before = self.pump.get_current_q_state()
            if index > 1:
                if observer is not None:
                    observer.suspend_feedback()
                self._upper_rates = rates
                self.sink.set_phase("transition", self._clock())
                sent = self._clock()
                command = self.pump.update_flow_while_running(*target)
                self._update_delivery()
                ok = bool(command.ok and command.still_running
                          and command.stop_verified_before_write and command.restart_verified)
                self._record_command("survey_transition", dict(q1=target[0], q2=target[1]),
                                     sent_monotonic=sent, readback_monotonic=self._clock(), ok=ok)
                if not ok or self._clock() - sent > transaction_seconds:
                    raise CaptureLifecycleError("Survey transaction failed or exceeded transaction budget")
                self._raise_reader_error()
            actual = self.pump.get_current_q_state()
            if (not q1_is_strictly_above_q2(*actual)
                    or any(abs(a - b) > .5 for a, b in zip(actual, target))):
                raise CaptureLifecycleError("Survey flow readback mismatch")
            self._upper_rates = tuple(v + .5 for v in actual)
            row = dict(stage, index=index, actual_q1=actual[0], actual_q2=actual[1],
                       observation_started_monotonic=self._clock(),
                       observation_finished_monotonic=None, planned_duration_s=duration,
                       actual_before=list(before), measurement_eligible=duration > 0,
                       command_readback_monotonic=getattr(command, "readback_completed_monotonic", None))
            if command is not None:
                row['pump_transaction_monotonic'] = {key: getattr(command, key, None) for key in (
                    'command_started_monotonic', 'stop_verified_monotonic', 'parameters_verified_monotonic',
                    'restart_call_started_monotonic', 'restart_verified_monotonic', 'readback_completed_monotonic')}
            self.segment_records.append(row)
            self._record(f"segment_{index}_{stage['label']}_started")
            if duration > 0:
                self._wait_segment(duration)
            row["observation_finished_monotonic"] = self._clock()
            if diagnostic and index == 1:
                # Finishing the segment suspends the observer and clears its window cache.
                from tools.run_live_historical_mpc_trial import qualify

                baseline = qualify(observer.periods()) if observer is not None else None
                (self.output_dir / 'step_reference_gate.json').write_text(json.dumps(
                    dict(qualified=baseline is not None, reference=baseline), indent=2), encoding='utf-8')
                if baseline is None:
                    raise CaptureLifecycleError('Independent diagnostic step requires six stable reference windows')
            self._record(f"segment_{index}_{stage['label']}_finished")
        self.run_finished = True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--live", action="store_true")
    parser.add_argument('--channel-width-um', type=float)
    parser.add_argument('--channel-depth-um', type=float)
    args = parser.parse_args(argv)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    recognition = dict(plan.get('online_recognition', {}), enabled=True, feedback_control_enabled=False,
                       data_status='pending_review')
    for key, value in (('channel_width_um', args.channel_width_um), ('channel_depth_um', args.channel_depth_um)):
        if value is not None:
            recognition[key] = value
    plan['online_recognition'] = recognition
    errors = validate(plan)
    errors.extend(readiness_errors(plan))
    if any(isinstance(recognition.get(k), bool) or not isinstance(recognition.get(k), (float, int))
            or not math.isfinite(recognition[k]) or recognition[k] <= 0
            for k in ('channel_width_um', 'channel_depth_um')):
        errors.append('Online recognition requires declared channel width and depth')
    output = Path(plan["capture_plan"]["output_directory"])
    if output.exists():
        errors.append("Output already exists")
    storage_parent = next(p for p in (output.parent, *output.parents) if p.exists())
    if shutil.disk_usage(storage_parent).free < 5_000_000_000:
        errors.append("Insufficient storage")
    model, model_sources = None, {}
    model_preflight = None
    if not errors:
        try:
            import cv2
            from backend.vision.review_coordinates import bounded_channel_view

            reference = cv2.imread(plan['geometry_reference_image'], 0)
            if reference is None:
                raise ValueError('Current reference original is unavailable')
            registration_patch(plan, reference)
            view, _, _ = bounded_channel_view(reference, plan['reference_walls'])
            model, model_sources = load_default_recognition(flow_direction=plan['flow_direction'])
            prepared = model.prepare(view)
            reviewed = model.review_many([view], [prepared], encoder_batch_size=32)[0]
            model_preflight = dict(candidate_count=len(prepared['candidates']),
                complete_object_count=len(reviewed['intervals']), model_calls=reviewed.get('model_calls', {}),
                data_status='pending_review')
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            errors.append(f'Online recognition model unavailable: {exc}')
    print(json.dumps(dict(preflight_gaps=errors, live=args.live, online_recognition=True,
                          model_sources=model_sources, data_status='pending_review'), ensure_ascii=False), flush=True)
    if model_preflight is not None:
        print(json.dumps(dict(model_preflight=model_preflight), ensure_ascii=False), flush=True)
    if errors or not args.live:
        return 2 if errors else 0
    import cv2
    registration_patch(plan, cv2.imread(plan["geometry_reference_image"], 0))
    library = ModelLibrary()
    library.context(plan["private_context_key"])
    output.mkdir()
    (output / 'effective_plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'model_preflight.json').write_text(json.dumps(model_preflight, ensure_ascii=False, indent=2), encoding='utf-8')
    sources = (Path(__file__), Path(live.__file__), Path(__file__).with_name("run_q1_response.py"),
               Path(__file__).with_name("plant_flow_transient_capture.py"), args.plan)
    (output / "source_identity.json").write_text(json.dumps(
        {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}, indent=2), encoding="utf-8")
    apparatus = plan["apparatus"]
    serial = live.SerialConfig(port=apparatus["pump_port"], address=apparatus["pump_address"],
                               baudrate=apparatus["pump_baudrate"], parity=apparatus["pump_parity"])
    pump = live.PumpHardwareService(serial_config=serial, logger=lambda msg: print(msg, flush=True))
    camera = live.HikrobotCameraAdapter(logger=lambda msg: print(msg, flush=True))
    locks = [live.DeviceLock(live.normalize_port_key(serial.port)),
             live.DeviceLock(live.camera_lock_key(apparatus["camera_unique_id"]))]
    sink = OnlineSurveyRecorder(directory=output, interval_s=1., walls=[], diagnostic_bursts=diagnostic_bursts(plan))
    provenance = dict(directory=output / "provenance", effective=live_effective_config(
        plan=plan, strict_localization=declared(False, reason="current visually selected geometry with static frame guard"),
        wall_source="current_frame_visual_selection"))
    report = FixedQ2SurveySession(plan=plan, pump=pump, camera=camera, locks=locks, sink=sink,
                                 online_recognition=True, reviewed_model=model, model_sources=model_sources,
                                 output_dir=output, log=lambda msg: print(msg, flush=True),
                                 provenance=provenance).run()
    summary = output / "session_summary.json"
    library.archive(dict(kind="private_chip_fixed_q2_capture", context_key=plan["private_context_key"],
                         path=str(summary), sha256=hashlib.sha256(summary.read_bytes()).hexdigest(),
                         online_measurements=str(output / 'online/online_measurements.ndjson'),
                         online_model_sources=model_sources, capture_intent=plan.get('capture_intent'),
                         training_eligible=False, image_review_status="pending", stop=report["stop"]))
    return live.exit_code(report)


if __name__ == "__main__":
    raise SystemExit(main())
