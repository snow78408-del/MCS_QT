"""Prepare an isolated target experiment and audit saved settings without device IO."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.calibration import PlantCalibrationRecord
from backend.vision.calibration import CalibrationRecord
from backend.pump_hardware.invariants import q1_is_strictly_above_q2, q1_is_at_least_twice_q2
from frontend.settings_store import FrontendSettingsStore
from tools.full_vision_replay import read, sha, write


def inspect_settings(settings: dict) -> dict:
    blockers = []
    for name in ("target_diameter", "initial_q1", "initial_q2", "pixel_to_micron"):
        value = settings.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            blockers.append(dict(code="invalid_"+name, reason=f"{name}必须为有限正数"))
    q1, q2 = settings.get("initial_q1"), settings.get("initial_q2")
    if not any(b["code"] in {"invalid_initial_q1", "invalid_initial_q2"} for b in blockers):
        if not q1_is_at_least_twice_q2(q1,q2) or not q1_is_strictly_above_q2(q1, q2, 0.):
            blockers.append(dict(code="flow_ratio", reason="初始流量不满足Q1≥2Q2"))
    scale = None
    try:
        if not settings.get("calibration"):
            raise ValueError("离线未找到当前倍率标尺记录；现场也可走现有已核验运行时通道标定路径")
        scale = CalibrationRecord.from_mapping(settings.get("calibration") or {})
        if abs(scale.pixel_to_micron-float(settings["pixel_to_micron"])) > 1e-9:
            raise ValueError("标尺元数据与当前比例不一致")
    except (ValueError, TypeError, KeyError) as error:
        scale = None
        blockers.append(dict(code="scale_evidence_missing", reason=str(error)))
    model = None
    try:
        if not settings.get("plant_calibration"):
            raise ValueError("尚未选入具有独立MPC资格的正式模型；训练包不能替代")
        model = PlantCalibrationRecord.from_mapping(settings.get("plant_calibration") or {})
        if not model.authorized_for_mpc:
            raise ValueError("没有独立MPC资格的schema-v3模型")
        if not any(b["code"].startswith("invalid_initial_") for b in blockers):
            if not (model.q1_min <= q1 <= model.q1_max and model.q2_min <= q2 <= model.q2_max
                    and q1+q2 <= model.total_flow_max
                    and q1_is_strictly_above_q2(q1,q2,model.min_q1_q2_gap)):
                raise ValueError("正式模型不覆盖初始工作点")
    except (ValueError, TypeError, KeyError) as error:
        blockers.append(dict(code="mpc_model_missing_or_inapplicable", reason=str(error)))
    return dict(offline_settings_passed=not blockers, blockers=blockers,
        scale_record_valid=scale is not None,
        field_checks_pending=["当前视野与标尺绑定", "管壁和完整液滴测量", "液路、补液余量及出口", "泵回读和核验停泵", "当前芯片/流体与模型身份"],
        live_start_authorized=False, hardware_requested=False)


def prepare(data: Path, output: Path, target: float):
    if output.exists():
        raise ValueError("Refusing to overwrite experiment bundle")
    if not math.isfinite(target) or not 0 < target < 10000:
        raise ValueError("Invalid target")
    settings_path = data/"config/frontend_settings.json"
    settings = FrontendSettingsStore(settings_path).load()
    if not settings:
        raise ValueError("No readable source frontend settings")
    tuning_path = data/"config/vision_tuning_parameters.json"
    tuning = read(tuning_path)
    from frontend.vision_tuning_store import VisionTuningSettingsStore
    VisionTuningSettingsStore(tuning_path)._decode(tuning)
    archive_records = []; archive_files = list((data/"calibrations").rglob("*.json"))
    for path in archive_files:
        value = read(path)
        if not isinstance(value, dict) or not {"q1_control_sign", "calibration_id", "schema_version"} <= value.keys():
            continue
        try:
            model = PlantCalibrationRecord.from_mapping(value)
            archive_records.append(dict(path=str(path), sha256=sha(path), authorized_for_mpc=model.authorized_for_mpc))
        except (ValueError, TypeError, KeyError) as error:
            archive_records.append(dict(path=str(path), sha256=sha(path), error=str(error)))
    output.mkdir(parents=True)
    proposed = dict(settings, target_diameter=target, initial_q1=50., initial_q2=20.,
        feedback_controller="MPC", target_feedforward_enabled=False, disturbance_feedforward_enabled=False,
        plant_calibration_dir=str(data/"calibrations"))
    FrontendSettingsStore(output/"config/frontend_settings.json").save(proposed)
    shutil.copyfile(tuning_path, output/"config/vision_tuning_parameters.json")
    shutil.copyfile(settings_path, output/"original_frontend_settings.json")
    status = inspect_settings(proposed)
    write(output/"readiness.json", dict(**status, source_status=inspect_settings(settings),
        reviewed_target_um=target, target_is_proposed_not_reachability_certified=True,
        archive_json_files=len(archive_files), formal_model_candidates=archive_records,
        source_settings_sha256=sha(settings_path), source_tuning_sha256=sha(tuning_path)))
    # The GUI opens without initialize/start. Physical operations retain the
    # orchestrator's own current-state checks. An isolated data directory keeps
    # all experiment edits and logs out of the previous session's settings.
    workspace = Path(__file__).resolve().parents[1]
    launcher = f"""param([switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
$taskRoot = '{str(workspace).replace(chr(39), chr(39)*2)}'
$taskData = $PSScriptRoot
& (Join-Path $taskRoot '.venv/Scripts/python.exe') (Join-Path $taskRoot 'tools/prepare_target_experiment.py') --check $taskData
if ($CheckOnly) {{ exit $LASTEXITCODE }}
if ($LASTEXITCODE -ne 0) {{ Write-Host '尚有配置项待补齐；界面仅用于准备，初始化仍会校验。' }}
$env:MCS_DATA_DIR = $taskData
Set-Location -LiteralPath $taskRoot
& (Join-Path $taskRoot '.venv/Scripts/python.exe') (Join-Path $taskRoot 'run.py') frontend
"""
    (output/"open_experiment.ps1").write_text(launcher,encoding="utf-8-sig")
    write(output/"source_manifest.json",dict(implementation_sha256=sha(Path(__file__)),
        files={str(p.relative_to(output)):sha(p) for p in output.rglob('*') if p.is_file()},hardware_requested=False))
    print(f"Prepared isolated GUI profile; {len(status['blockers'])} offline blockers, {len(archive_records)} formal archive candidates")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--target",type=float,default=74.)
    parser.add_argument("--check",type=Path)
    args=parser.parse_args()
    if args.check:
        report=inspect_settings(FrontendSettingsStore(args.check/"config/frontend_settings.json").load())
        for b in report["blockers"]: print(b["code"]+": "+b["reason"])
        print("现场检查待完成；本命令不连接设备。")
        raise SystemExit(0 if report["offline_settings_passed"] else 2)
    if args.data is None or args.output is None: parser.error("Preparation requires --data and --output")
    prepare(args.data,args.output,args.target)
