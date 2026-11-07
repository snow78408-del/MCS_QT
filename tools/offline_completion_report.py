"""Offline BO-to-MPC acceptance scenarios and a single evidence/status report."""
from __future__ import annotations

import argparse
from dataclasses import replace
import html
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.optimization import BayesianOptimizationConfig, OptimizationObservation
from backend.optimization.constrained_search import QualityConstrainedOptimizer
from backend.orchestrator.target_workflow import target_workflow_status
from backend.orchestrator.recovery import RecoveryEvidence, recovery_decision
from backend.pid_control.config import PIDConfig
from backend.pid_control.models import PIDInput
from backend.pid_control.mpc import DiameterMPCController
from tools.benchmark_mpc_updates import synthetic_record
from tools.endpoint_precision_review import read, write, sha


def synthetic_workflow() -> dict:
    target = 62.
    q = np.array([50.*(target/60.)**(-1/.4), 20.])
    cfg = BayesianOptimizationConfig(target_diameter_um=target, q1_min=40., q1_max=60., q2_min=10., q2_max=25.,
        measured_response_delay_ms=1000., settling_time_ms=2000., response_delay_source="synthetic_acceptance",
        acquisition_candidates=64)
    bo = QualityConstrainedOptimizer(cfg, initial_point=tuple(q))
    for _ in range(3):
        c = bo.ask()
        observed = 60.*(c.q1/50.)**(-.4)*(c.q2/20.)**.2
        bo.tell(OptimizationObservation(c.candidate_id, c.q1, c.q2, observed, 10., 2., 30,
            period_count=3, diameter_standard_error_um=.01,
            maximum_period_cv_percent=2., maximum_period_invalid_fraction=.02, invalid_fraction=.02))
    status = bo.status().to_dict()
    assert status["completed"]
    waiting = target_workflow_status(target, status, None, "MPC")
    assert waiting["stage"] == "identification_required"
    record = synthetic_record()
    rejected = target_workflow_status(target, status, replace(record, validated_for_mpc=False), "MPC")
    assert rejected["stage"] == "identification_required"
    ready = target_workflow_status(target, status, record, "MPC")
    assert ready["stage"] == "mpc_configured"
    controller = DiameterMPCController(PIDConfig(control_mode="MPC", max_flow_change_per_cycle=1.), record, 7.5)
    controller.set_operating_point(*q)
    diameter = target
    trace = []
    for i in range(16):
        command = controller.update_input(PIDInput(63., diameter, *q, controller.sample_period_s,
            i+1, True, True, droplet_count=20, measurement_noise_est=0.))
        assert not command.freeze_feedback
        q = np.array([command.q1, command.q2])
        diameter += .7*(controller.steady_diameter(q)-diameter)
        trace.append(dict(frame=i+1, true_diameter=float(diameter), q1=float(q[0]), q2=float(q[1])))
    assert abs(diameter-63.) < .5
    decisions = dict(invalid_measurement=recovery_decision(RecoveryEvidence(measurement_valid=False, invalid_windows=4)),
        moved_view=recovery_decision(RecoveryEvidence(geometry_valid=False)),
        mismatch=recovery_decision(RecoveryEvidence(mismatch_windows=4)),
        fault=recovery_decision(RecoveryEvidence(actuator_fault=True, mismatch_windows=4)),
        stopped=recovery_decision(RecoveryEvidence(operator_stopped=True, stop_verified=True, mismatch_windows=4)))
    assert all(not d["hardware_started"] and not d["automatic_restart"] for d in decisions.values())
    return dict(synthetic_only=True, actual_device_acceptance=False, optimization=status,
                missing_model=waiting, unvalidated_model=rejected, qualified_synthetic_model=ready,
                trace=trace, recovery=decisions, final_error_um=abs(diameter-63.), formal_calibration_exported=False)


def build(root: Path, ranges: Path) -> None:
    if (root / "report.html").exists():
        raise ValueError("Refusing overwrite")
    vision = read(root / "vision_v2/workpoint_evidence.json")
    budgets = read(root / "vision_v2/measurement_budgets.json")
    state = read(root / "state_estimation_v2/results.json")
    search = read(root / "search_control_v2/search.json")
    tuning = read(root / "search_control_v2/mpc_tuning.json")
    original_ranges = read(ranges)
    repeated = {r["q1"]: r for r in original_ranges["stages"]}
    workflow = synthetic_workflow()
    write(root / "workflow_acceptance.json", workflow)
    write(root / "prior_observed_range_reference.json", dict(source=str(ranges), source_sha256=sha(ranges),
        qualification=original_ranges["qualification"], stages=original_ranges["stages"]))
    statuses = [
        dict(item=1, title="视觉融合与跨帧证据", implemented="保守测长＋候选扩展＋双侧时序关联核", tested="七档2100个等时采样点及相邻帧；新28图预测已冻结", remaining="新图人工答案；当前运动上界缺失，时序身份未获资格"),
        dict(item=2, title="测量误差预算", implemented="长度、尺度、截面与体积修正的一因素及联合区间", tested="七档条件情景＋共享体积公式回归", remaining="独立标尺、真实H/W与模型修正误差；区间不是已测精度"),
        dict(item=3, title="工作区证据地图", implemented="等时覆盖、10秒窗分布、无候选采样段与原重复范围追溯", tested="七档各300采样；保留现场见过液滴证据", remaining="持续生成概率和正式MPC可控范围仍未知"),
        dict(item=4, title="稳定性约束BO", implemented="显式实验类：EI×质量可行性近似概率，硬确认门槛不变", tested="10种子×基线/候选＝20次合成寻优", remaining="真实质量标签与独立实机寻优验证；未接入默认控制"),
        dict(item=5, title="输入历史与移动窗估计", implemented="有界提交指令账本、分路延迟响应、输出扰动MHE原型", tested="35响应块，按日期前推；零未来观测输入", remaining="实机事务时钟接入、物理生效延迟；历史RMSE未胜出"),
        dict(item=6, title="局部模型与MPC整定", implemented="局部模型库＋9组参数的延迟扰动仿真选型", tested="108训练＋36留出种子仿真；原控制器逐步验约束", remaining="本芯片双输入升降辨识；不自动应用合成最优参数"),
        dict(item=7, title="异常恢复", implemented="只读决策：停机优先、重测、重辨识、准备BO或预算复核", tested="无效测量、视野变化、失配、故障与停止场景", remaining="接入实时执行器前需现场生命周期验收；无自动重启"),
        dict(item=8, title="统一验收", implemented="真实算法的无硬件BO→资格检查→合成MPC及恢复回归", tested="流程结果、原始预测、版本和来源集中留存", remaining="新人工图、标尺、物理动态与闭环重复实验")]
    write(root / "completion_status.json", dict(items=statuses, hardware_requested=False,
        production_defaults_changed=False, physical_accuracy_certified=False,
        exact_formal_mpc_range_um=None, original_repeated_range_reference_sha256=sha(ranges)))
    def table(headers, rows):
        return '<table><tr>'+''.join('<th>'+html.escape(str(v))+'</th>' for v in headers)+'</tr>'+''.join(
            '<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'
    body = '<h1>可完成的离线工作与剩余实验缺口</h1><p>2026-11-07。新增模块与离线原型已实现并回放；未连接设备、未改默认BO/MPC或正式标定。软件原型完成不等于现场验收通过。</p>'
    body += table(["项", "已实现", "已验证", "仍需什么"], [(f"{s['item']}. {s['title']}",s['implemented'],s['tested'],s['remaining']) for s in statuses])
    body += '<h2>七档证据：采样覆盖与先前重复出现范围分开报告</h2><p>无候选采样不等于没有生成液滴。范围沿用原92436帧扫描的暂定证据，并非新模型重新认证。所有μm估计仍依赖未独立确认的尺度。</p>'
    map_rows = []
    for s in vision["stages"]:
        r = repeated[s["q1"]]
        low, high = r.get("observed_repeated_envelope_min_um"), r.get("observed_repeated_envelope_max_um")
        interval = f"{low:.1f}–{high:.1f}" if low is not None and high is not None else "重复边界支持不足"
        map_rows.append((f"{s['q1']}/20", f"{s['candidate_frames']}/{s['sampled_frames']}", s['maximum_consecutive_zero_candidate_samples'], interval, "未验证"))
    body += table(["流量", "有候选采样点", "最长连续无候选点数", "先前重复出现范围 / μm", "MPC范围"], map_rows)
    body += '<h2>测量敏感性</h2><p>下表使用示例扰动：复用集长度误差P95、尺度±1%、H/W各±1μm、体积系数±5%。这是条件情景，不能当作真实误差、置信区间或新的可达尺寸范围。各因素可能相关。</p>'
    body += table(["Q1", "名义等效球径", "示例联合区间 / μm", "仅光学壁间距±1px情景"], [(b['q1'],f"{b['nominal_diameter_um']:.2f}",
        f"{b['combined_scenario_range_um'][0]:.2f}–{b['combined_scenario_range_um'][1]:.2f}",
        f"{b['wall_span_only_scenario_range_um'][0]:.2f}–{b['wall_span_only_scenario_range_um'][1]:.2f}") for b in budgets['scenarios']])
    body += '<h2>状态估计与模型库：未替换原MPC</h2>'
    body += table(["跨度 / s", "方法", "块等权RMSE / px"], [(s['horizon_s'],s['method'],f"{s['group_weighted_rmse_px']:.4f}") for s in state['summary']
        if s['method'] in ('prior_mpc_observer','past_selected_mhe','local_model_bank')])
    body += '<p>当前MHE只估计输出扰动序列，不是完整非线性流体状态MHE；局部模型与MHE均未改善整体RMSE。</p>'
    body += '<h2>约束寻优：仅合成场景</h2>'
    body += table(["方法", "完成/次数", "平均观测窗口数", "平均不稳定窗口数"], [(s['kind'],f"{s['completed']}/{s['runs']}",s['mean_observations'],s['mean_unstable_windows']) for s in search['summary']])
    body += '<p>质量概率是GP拉普拉斯近似，未校准，也没有物理安全保证。真实无效测量不作为“物理不稳定”负标签。合成收益不可直接转为本机预期。</p>'
    body += '<h2>有延迟输入历史的MPC合成整定</h2>'
    body += table(["场景", "设置", "MAE / μm", "总调流量"], [(s['scenario'],s['version'],f"{s['true_mae_um']:.4f}",f"{s['movement']:.2f}") for s in tuning['summary']])
    body += '<p>参数仅由训练种子选取，另三种子留出；部分场景略改善，部分略退化，保持生产默认。</p>'
    body += '<h2>下一次人工验收已准备</h2><p><a href="vision_v2/new_review/review.html">打开28张空白端点标注页（原作图工具）</a>。七档固定65/125/225/295秒附近，排除旧标注图及3秒邻域；显示顺序随机。尚无新人工答案，未宣布验收通过。</p>'
    body += '<p><a href="completion_status.json">八项状态</a> · <a href="workflow_acceptance.json">合成端到端结果</a> · <a href="vision_v2/workpoint_evidence.json">工作区证据</a> · <a href="vision_v2/measurement_budgets.json">误差情景</a> · <a href="state_estimation_v2/results.json">历史预测</a> · <a href="search_control_v2/mpc_tuning.json">整定完整结果</a> · <a href="validation.json">测试记录</a></p>'
    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>离线工作总报告</title><style>body{font:16px/1.65 system-ui;max-width:1240px;margin:35px auto;padding:0 20px;color:#182334}table{border-collapse:collapse;width:100%;margin:15px 0}th,td{border:1px solid #d3dde5;padding:8px;text-align:left;vertical-align:top}th{background:#edf4f9}</style>'+body+'</html>'
    (root / "report.html").write_text(page, encoding="utf-8")
    write(root / "source_manifest.json", dict(source_sha256={str(p):sha(p) for p in [Path(__file__), ranges]},
        artifact_sha256={str(root/p):sha(root/p) for p in ("vision_v2/workpoint_evidence.json", "state_estimation_v2/results.json", "search_control_v2/mpc_tuning.json")},
        formal_calibration_exported=False, hardware_requested=False))
    print("Single completion report and synthetic end-to-end acceptance saved", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--ranges", type=Path, required=True)
    a = p.parse_args(); build(a.root, a.ranges)
