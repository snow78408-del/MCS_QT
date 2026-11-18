"""Survey integration with the orchestrator's existing exclusive hardware owner."""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import time

from ..pid_control.calibration_experiment import _write_json_atomic
from ..pid_control.model_library import ModelLibrary
from ..pid_control.model_library.models import digest
from ..runtime_paths import ensure_user_subdir
from ..vision.review_dataset import sha256
from .chip_survey import SurveyConfig
from .chip_survey_runner import SurveyRunner
from .state import SystemState


def load_survey_history(path: str, plan: dict) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != "private-chip-survey-session-v1" or payload.get("campaign_id") != plan["campaign_id"]:
        raise ValueError("请选择同一芯片、同一节点计划的测量结果文件")
    if not payload.get("pump_stop_verified"):
        raise ValueError("上轮未确认安全停泵，不允许自动续测")
    for source in payload["sources"]:
        if not Path(source["path"]).is_file() or sha256(Path(source["path"])) != source["sha256"]:
            raise ValueError("续测源记录缺失或内容已变化")
    checkpoint = payload.get("checkpoint")
    if not isinstance(checkpoint, dict):
        raise ValueError("该轮没有可续测的完整节点记录，请新建轮次")
    if digest(checkpoint) != payload.get("checkpoint_sha256"):
        raise ValueError("续测摘要校验失败")
    # Validate prefix and plan bindings before any device is accessed.
    if checkpoint.get("context_key") != plan["context_key"]:
        raise ValueError("续测私库条件不一致")
    return dict(checkpoint, sources=payload["sources"])


def require_survey_geometry(rec, context: dict) -> None:
    expected = context["geometry"]
    actual = (rec.pixel_to_micron, rec.generation_channel_width_um, rec.generation_channel_height_um)
    if (any(not math.isfinite(value) or value <= 0 or abs(value/reference-1) > .02
            for value, reference in zip(actual, expected)) or
            rec.scale_source not in {"calibration_file", "generation_channel_width"} or
            rec.channel_region_status in {"rejected", "failed", "invalid"}):
        raise RuntimeError("当前视觉比例、宽度、深度或管壁区域与芯片私库不一致")


class LiveSurveyIO:
    def __init__(self, service, generation, token, directory: Path, initial_receipt, context: dict):
        self.service, self.generation, self.token = service, generation, token
        self.directory, self.initial_receipt, self.context = directory, initial_receipt, context
        self.stream = (directory/"observations.jsonl").open("x", encoding="utf-8", buffering=1)
        self.last_frame, self.last_image, self.last_run_check = 0, 0., 0.

    def clock(self) -> float:
        return time.monotonic()

    def check(self) -> None:
        self.service._require_calibration_lifecycle(self.generation, self.token)
        if not self.service._safety.heartbeat(self.token, timeout_s=5.):
            raise RuntimeError("测量安全会话已失效")
        if shutil.disk_usage(self.directory).free < 2_000_000_000:
            raise RuntimeError("测量磁盘可用空间不足2GB")
        if self.clock()-self.last_run_check >= 5.:
            result = self.service.pump_service.read_rse()
            running, reason = self.service.pump_service.are_required_channels_running(
                [1, 2], run_state=result.parsed_reply) if result.ok else (False, "run-state read failed")
            if not running:
                raise RuntimeError("测量泵运行状态丢失："+str(reason))
            self.last_run_check = self.clock()

    def apply(self, qc, qd):
        if self.initial_receipt is not None:
            receipt, self.initial_receipt = self.initial_receipt, None
            # The initial verified start is C0/C-resume, not another stop/start.
            return receipt
        return self.service._apply_calibration_flow(qc, qd, self.generation, self.token)

    def observe(self) -> list[dict]:
        rec = self.service._read_recognition()
        now = self.clock()
        if (rec.session_id != self.token.session_id or rec.run_generation != self.token.generation or
                not 0 <= now-rec.capture_monotonic <= 3.):
            raise RuntimeError("视觉源时间戳过期或不属于本次测量会话")
        if rec.frame_id <= self.last_frame:
            return []
        self.last_frame = rec.frame_id
        require_survey_geometry(rec, self.context)
        if now-self.last_image >= 5.:
            frame = self.service.get_video_frame_snapshot()
            if (frame is not None and frame.session_id == self.token.session_id and
                    frame.run_generation == self.token.generation and 0 <= now-frame.capture_monotonic <= 2.):
                data = frame.frame_jpeg or (base64.b64decode(frame.frame_png_base64, validate=True) if frame.frame_png_base64 else None)
                if data:
                    if len(data) > 10_000_000:
                        raise RuntimeError("视觉快照大小异常")
                    name = f"preview_{frame.frame_id}.jpg" if frame.frame_jpeg else f"preview_{frame.frame_id}.png"
                    image_path = self.directory/name
                    image_path.write_bytes(data)
                    self.save(dict(event="preview_image", path=name, frame_id=frame.frame_id,
                                   capture_monotonic=frame.capture_monotonic, session_id=frame.session_id,
                                   sha256=sha256(image_path)))
                    self.last_image = now
        rows = []
        for observation in self.service._plant_calibration_observations(rec):
            rows.append(dict(observation.to_dict(), session_id=self.token.session_id,
                             run_generation=self.token.generation,
                             quality_valid=bool(rec.measurement_quality_valid),
                             quality_reason=rec.measurement_quality_reason,
                             calibration_id=rec.calibration_id, filtering_rule=rec.filtering_rule))
        return rows

    def wait(self, seconds):
        self.service._stop_event.wait(seconds)

    def save(self, event):
        self.stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False)+"\n")

    def progress(self, values):
        with self.service._lock:
            self.service._private_survey_status = dict(self.service._private_survey_status, **values)


def run_private_survey(service, config: dict, resume_path: str = "", expected_campaign_id: str = "") -> dict:
    # No device calls until the complete numerical plan, private identity and
    # previous evidence have been validated under an exclusive workflow claim.
    with service._lock:
        if (service._state != SystemState.INITIALIZED or service._start_in_progress or
                service._plant_calibration_in_progress or (service._loop_thread and service._loop_thread.is_alive())):
            raise RuntimeError("请先初始化实时设备并停止其他控制／标定流程")
        service._start_in_progress = True
        service._plant_calibration_in_progress = True
        generation = service._lifecycle_generation
    token = None
    attempted_start = adapter_started = entered_calibrating = False
    io = runner = None
    directory = None
    failure = None
    stopped = False
    stop_elapsed = 0.
    prepared = None
    review_reason = ""
    try:
        prepared = service._private_chip_workflow.prepare_survey(config, resume_path)
        plan, context = prepared["plan"], prepared["context"]
        cfg = SurveyConfig(**config)
        if not expected_campaign_id or expected_campaign_id != plan["campaign_id"]:
            raise ValueError("请先预览并核对当前测量计划，再开始测量")
        if not cfg.channels_confirmed or not cfg.post_replacement_pump_confirmed:
            raise ValueError("请确认CH1为连续油相、CH2为分散水相，并使用换泵后可用泵")
        if not context["geometry"]:
            raise ValueError("私库需要已核实的测量比例、通道宽度与深度")
        if not service._is_realtime_mode():
            raise RuntimeError("芯片测量需要实时相机与已初始化泵")
        for node in plan["nodes"]:
            service._validate_plant_calibration_target(node["qc"], node["qd"])
        preflight = service.run_preflight_check()
        if not preflight["ok"]:
            raise RuntimeError("测量预检未通过："+"；".join(preflight["issues"]))
        history = prepared["history"]
        if history and len(history["records"]) >= len(plan["nodes"]):
            raise ValueError("该计划已完成，无需续测")
        if prepared["block_budget"]["guaranteed_plan_nodes"] < 1:
            raise ValueError("本次液量或时长不足以容纳续测参考、一个完整节点及停机余量")
        # Validate history structure before any device is accessed.
        class PreviewIO:
            def clock(self): return 0.
            def check(self): pass
        SurveyRunner(plan, PreviewIO(), history)
        if not service._sync_pump_flow_readback("private chip survey preflight"):
            raise RuntimeError("测量起点流量回读失败")
        for actual, target in zip((service._pump_state.q1_actual, service._pump_state.q2_actual), (cfg.qc, cfg.qd)):
            if actual is None or abs(actual/target-1) > .005:
                raise ValueError("请把设备初始化流量设为本次真实参考点后重新初始化；不会用历史起点代替")
        directory = ensure_user_subdir("chip_surveys")/f"survey_{time.time_ns()}"
        directory.mkdir()
        _write_json_atomic(directory/"plan.json", dict(plan=plan, context=context))
        with service._lock:
            if generation != service._lifecycle_generation or service._state != SystemState.INITIALIZED:
                raise RuntimeError("测量准备期间设备状态已变化")
            service._lifecycle_generation += 1
            generation = service._lifecycle_generation
            service._stop_event.clear()
            service._pause_event.clear()
            service._state = SystemState.CALIBRATING
            entered_calibrating = True
            service._private_survey_status = dict(status="starting", directory=str(directory), campaign_id=plan["campaign_id"])
        token = service._safety.begin_session()
        service._run_token = token
        service.vision_adapter.set_run_context(token.session_id, token.generation)
        adapter_started = True
        service.vision_adapter.start()
        # Get a fresh, calibrated camera frame while pumps remain stopped.
        deadline = time.monotonic()+5.
        while True:
            rec = service._read_recognition()
            if rec.session_id == token.session_id and rec.run_generation == token.generation and 0 <= time.monotonic()-rec.capture_monotonic <= 2.:
                break
            if service._stop_event.wait(.05) or time.monotonic() >= deadline:
                raise RuntimeError("测量相机未能在5秒内提供本会话的新鲜帧")
        require_survey_geometry(rec, context)
        with service._lock:
            if generation != service._lifecycle_generation or service._stop_event.is_set() or service._pause_event.is_set():
                raise RuntimeError("测量启动已取消")
        started = time.monotonic()
        attempted_start = True
        start_result = service.pump_service.start_infusion_and_verify([1, 2])
        if not start_result.ok:
            raise RuntimeError("测量泵启动未通过回读验证")
        if time.monotonic()-started > cfg.transaction_seconds:
            raise RuntimeError("初始启动超过事务预算")
        service._pump_state.running = True
        service._safety.arm(token, heartbeat_timeout_s=5.)
        initial_receipt = (service._pump_state.q1_actual, service._pump_state.q2_actual,
                           started, time.monotonic())
        io = LiveSurveyIO(service, generation, token, directory, initial_receipt, context)
        runner = SurveyRunner(plan, io, history)
        # Charge initial start time, even though the pump might have been stopped
        # for part of it. All later transactions are charged at campaign max flow.
        runner.start = runner.last_charge = started
        runner.run()
    except Exception as exc:
        failure = exc
    finally:
        # Stop first, archive second. Existing pause/stop invalidates our token;
        # flags stay claimed until this worker has finished all cleanup.
        if token is not None:
            service._safety.request_stop("private chip survey finished")
            stop_started = time.monotonic()
            stopped = service._safety_stop_pump() if attempted_start else True
            stop_elapsed = time.monotonic()-stop_started
            if stopped:
                service._safety.confirm_stopped()
            if adapter_started:
                try:
                    service.vision_adapter.stop()
                except Exception as exc:
                    failure = failure or exc
            service._run_token = None
            service._stop_event.set()
            if stopped:
                service._pump_state.running = False
            else:
                failure = failure or RuntimeError("测量结束时未能确认停泵")
        if io is not None:
            try:
                io.stream.close()
            except OSError as exc:
                failure = failure or exc
        try:
            if directory is not None:
                checkpoint = runner.checkpoint() if runner is not None else None
                if checkpoint and checkpoint["status"] == "measurement_review_required":
                    review_reason = checkpoint["records"][-1]["endpoint"]["reason"]
                if runner is not None:
                    elapsed = max(0., time.monotonic()-runner.last_charge)
                    checkpoint["delivery_upper_ul"] = [u+r*elapsed/60. for u, r in zip(runner.delivery, runner.upper_rates)]
                    if stop_elapsed > runner.config.stop_reserve_seconds:
                        failure = failure or RuntimeError("停机耗时超过预留时间，需核查实际剩余液量")
                sources = list((prepared.get("history") or {}).get("sources", []))
                sources.append(dict(path=str((directory/"plan.json").resolve()), sha256=sha256(directory/"plan.json")))
                raw = directory/"observations.jsonl"
                if raw.exists():
                    sources.append(dict(path=str(raw.resolve()), sha256=sha256(raw)))
                payload = dict(schema="private-chip-survey-session-v1", context_key=prepared["plan"]["context_key"],
                               campaign_id=prepared["plan"]["campaign_id"], context=prepared["context"],
                               created_at=datetime.now(timezone.utc).isoformat(),
                               session_id=token.session_id if token else "", pump_stop_verified=stopped,
                               stop_elapsed_seconds=stop_elapsed,
                               status="failed" if failure else checkpoint["status"], reason=str(failure or review_reason),
                               checkpoint=checkpoint, checkpoint_sha256=digest(checkpoint), sources=sources,
                               control_authorized=False, training_eligible=False,
                               image_review_status="pending", sparse_images_only=True)
                payload["preview_images_saved"] = len(list(directory.glob("preview_*")))
                path = directory/"result.json"
                _write_json_atomic(path, payload)
                payload["result_path"] = str(path)
                try:
                    ModelLibrary(service._private_chip_workflow.database).archive(dict(
                        kind="private_chip_survey", context_key=prepared["plan"]["context_key"],
                        path=str(path), sha256=sha256(path), session_id=payload["session_id"],
                        training_eligible=False, status=payload["status"]))
                except Exception as exc:
                    payload["archive_error"] = str(exc)
                with service._lock:
                    service._private_survey_status = dict(status=payload["status"], reason=payload["reason"],
                        result_path=str(path), summary=checkpoint["summary"] if checkpoint else {},
                        archive_error=payload.get("archive_error", ""), pump_stop_verified=stopped)
        except Exception as exc:
            failure = failure or exc
            with service._lock:
                service._private_survey_status = dict(status="failed", reason=str(failure),
                    directory=str(directory or ""), pump_stop_verified=stopped)
            raise
        finally:
            with service._lock:
                service._start_in_progress = service._plant_calibration_in_progress = False
                if entered_calibrating and generation == service._lifecycle_generation:
                    service._state = SystemState.ERROR if failure else SystemState.STOPPED
                    service._error = str(failure or "")
                    service._message = (str(failure) if failure else
                        "测量质量未通过，已验证停泵，请复核后重测："+review_reason if review_reason else
                        "芯片测量本轮结束，已验证停泵；结果已保存")
    if directory is None:
        raise failure or RuntimeError("测量没有启动")
    return payload
