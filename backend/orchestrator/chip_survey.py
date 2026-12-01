"""Device-free, bounded private-chip survey planning and source-window assessment.

Survey evidence is not a loadable MPC calibration.  No diameter monotonicity or
flow-mode ordering is assumed, and validation points never train the predictor.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
from statistics import mean, median, pstdev
from typing import Any

from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError

from ..pid_control.model_library.models import digest, valid_flows
from .chip_model_report import steady_trend


LAYOUT = (
    ("C0", 0., 0.), ("A-2", -2., 0.), ("A-1", -1., 0.),
    ("C1", 0., 0.), ("A+1", 1., 0.), ("A+2", 2., 0.),
    ("A+1-return", 1., 0.), ("C2", 0., 0.), ("B-1", 0., -1.),
    ("B+1", 0., 1.), ("D--", -1., -1.), ("D++", 1., 1.),
    ("C3", 0., 0.), ("V1", -.5, .5), ("V2", .5, -.5), ("C4", 0., 0.),
)


@dataclass(frozen=True)
class SurveyConfig:
    qc: float
    qd: float
    qc_min: float
    qc_max: float
    qd_min: float
    qd_max: float
    usable_oil_ul: float
    usable_water_ul: float
    kc: float = 1.04
    kd: float = 1.04
    max_step_fraction: float = .10
    node_seconds: float = 180.
    max_node_seconds: float = 300.
    extension_seconds: float = 60.
    transaction_seconds: float = 30.
    stop_reserve_seconds: float = 30.
    max_session_seconds: float = 1800.
    max_nodes: int = 3
    min_samples_per_period: int = 3
    steady_fraction: float = .10
    restart_reference: bool = False
    channels_confirmed: bool = False
    post_replacement_pump_confirmed: bool = False
    randomize: bool = False
    random_seed: int = 20261113

    def __post_init__(self) -> None:
        numbers = [v for k, v in asdict(self).items() if k not in {
            "restart_reference", "channels_confirmed", "post_replacement_pump_confirmed", "randomize", "random_seed"}]
        if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v <= 0 for v in numbers):
            raise ValueError("测量参数必须为有限正数；请填写真实参考流量、范围和本次可用液量")
        if any(type(v) is not bool for v in (self.restart_reference, self.channels_confirmed,
                                            self.post_replacement_pump_confirmed,self.randomize)):
            raise ValueError("现场确认项必须为布尔值")
        if type(self.random_seed) is not int or not 0 <= self.random_seed < 2**32:
            raise ValueError('随机节点种子必须为32位非负整数')
        if not (self.qc_min < self.qc < self.qc_max and self.qd_min < self.qd < self.qd_max):
            raise ValueError("参考点须在两路已知安全流量范围内部")
        if max(self.qc_max, self.qd_max) > 5000.:
            raise ValueError("两路流量上限须在现有5000 μL/min设备范围内")
        if not (1 < self.kc <= 1.25 and 1 < self.kd <= 1.25 and 0 < self.max_step_fraction <= .25):
            raise ValueError("对数节点倍率和相邻最大改变量超出允许范围")
        if not (180 <= self.node_seconds <= self.max_node_seconds <= 600 and
                60 <= self.extension_seconds <= 180 and 10 <= self.transaction_seconds <= 120 and
                10 <= self.stop_reserve_seconds <= 120 and self.max_session_seconds <= 14400):
            raise ValueError("节点至少180秒，延长、事务和整轮时间必须有界")
        if (type(self.max_nodes) is not int or not 1 <= self.max_nodes <= 17 or
                type(self.min_samples_per_period) is not int or not 1 <= self.min_samples_per_period <= 10000 or
                not .005 <= self.steady_fraction <= .10):
            raise ValueError("节点数、每期样本数或稳态均值容差无效")


def make_survey_plan(config: SurveyConfig, context_key: str) -> dict:
    if not context_key:
        raise ValueError("请先建立或选择当前芯片私库")
    layout = list(LAYOUT)
    if config.randomize:
        rng = random.Random(config.random_seed)
        adaptation = [node for node in LAYOUT if not node[0].startswith(('C','V'))]
        rng.shuffle(adaptation)
        layout = [('C0',0.,0.)]
        for i,node in enumerate(adaptation):
            layout.append(node)
            if (i+1)%3 == 0:layout.append((f'C{(i+1)//3}',0.,0.))
        checks = [node[1:] for node in LAYOUT if node[0].startswith('V')]
        rng.shuffle(checks)
        layout.extend((f'V{i+1}',*uv) for i,uv in enumerate(checks))
        layout.append(('C4',0.,0.))
    if config.restart_reference:
        layout.insert(1, ("C0r", 0., 0.))
    nodes = []
    previous = (config.qc, config.qd)
    for index, (label, u, v) in enumerate(layout):
        flows = (config.qc * config.kc ** u, config.qd * config.kd ** v)
        if not valid_flows(flows):
            raise ValueError(f"{label} 不满足现有两相流量约束 Qc≥2Qd")
        if not (config.qc_min <= flows[0] <= config.qc_max and config.qd_min <= flows[1] <= config.qd_max):
            raise ValueError(f"{label} 越过已声明安全范围；请减小节点间距，不会自动裁剪")
        try:
            check_step(previous, flows, config.max_step_fraction)
        except ValueError:
            if not config.randomize:raise
            reference = (config.qc,config.qd)
            check_step(previous,reference,config.max_step_fraction)
            check_step(reference,flows,config.max_step_fraction)
            nodes.append(dict(index=len(nodes),label=f'C-bridge-{index}',u=0.,v=0.,qc=reference[0],qd=reference[1],
                ratio=reference[0]/reference[1],total_flow=sum(reference),role='reference'))
        nodes.append(dict(index=len(nodes), label=label, u=u, v=v, qc=flows[0], qd=flows[1],
                          ratio=flows[0]/flows[1], total_flow=sum(flows),
                          role="validation" if label.startswith("V") else "reference" if label.startswith("C") else "adaptation"))
        previous = flows
    # Campaign identity excludes per-fill budgets. Resuming cannot change nodes,
    # acquisition windows, sampling, or steady-state acceptance thresholds.
    identity = dict(context_key=context_key, nodes=nodes, node_seconds=config.node_seconds,
                    max_node_seconds=config.max_node_seconds, extension_seconds=config.extension_seconds,
                    min_samples_per_period=config.min_samples_per_period, steady_fraction=config.steady_fraction,
                    bounds=[config.qc_min, config.qc_max, config.qd_min, config.qd_max],
                    max_step_fraction=config.max_step_fraction)
    if config.randomize:
        identity.update(random_seed=config.random_seed,order_policy='seeded_two_input_random_targets_with_reference_bridges')
    return dict(schema="private-chip-survey-plan-v1", **identity, campaign_id=digest(identity),
                config=asdict(config), minimum_minutes=len(nodes)*config.node_seconds/60,
                minimum_oil_ul=sum(n["qc"]*config.node_seconds/60 for n in nodes),
                minimum_water_ul=sum(n["qd"]*config.node_seconds/60 for n in nodes),
                control_authorized=False, phase_map_complete=False)


def check_step(previous, target, fraction: float) -> None:
    if any(not math.isfinite(float(v)) or float(v) <= 0 for v in (*previous, *target)):
        raise ValueError("事务前后两路流量必须有效")
    if any(abs(b/a-1) > fraction+1e-9 for a, b in zip(previous, target)):
        raise ValueError("相邻事务流量改变量超过上限；请减小间距或重新选择真实参考点")


def survey_block_budget(plan: dict, completed_nodes: int = 0) -> dict:
    config = SurveyConfig(**plan["config"])
    rates = (max(n["qc"] for n in plan["nodes"])+.5, max(n["qd"] for n in plan["nodes"])+.5)
    reference_nodes = int(completed_nodes > 0)
    node_seconds = config.max_node_seconds+config.transaction_seconds
    available_seconds = min(config.max_session_seconds,
                            config.usable_oil_ul*60/rates[0], config.usable_water_ul*60/rates[1])
    node_capacity = math.floor((available_seconds-config.stop_reserve_seconds)/node_seconds)
    remaining = len(plan["nodes"])-completed_nodes
    selected = min(config.max_nodes, remaining)
    guaranteed = max(0, min(node_capacity-reference_nodes, selected))
    normal_node_seconds = config.node_seconds+config.transaction_seconds
    # Even a no-extension schedule must reserve the final node's full possible
    # extension before dispatch, as the live executor does.
    last_extension = config.max_node_seconds-config.node_seconds
    normal_capacity = math.floor((available_seconds-config.stop_reserve_seconds-last_extension)/normal_node_seconds)
    normal = max(0, min(normal_capacity-reference_nodes, selected))
    required_seconds = (1+reference_nodes)*node_seconds+config.stop_reserve_seconds
    normal_seconds = (selected+reference_nodes)*normal_node_seconds+config.stop_reserve_seconds
    maximum_seconds = (selected+reference_nodes)*node_seconds+config.stop_reserve_seconds
    thousand_seconds = min(config.max_session_seconds, 1000.*60/rates[0], config.usable_water_ul*60/rates[1])
    thousand_normal = math.floor((thousand_seconds-config.stop_reserve_seconds-last_extension)/normal_node_seconds)-reference_nodes
    thousand_maximum = math.floor((thousand_seconds-config.stop_reserve_seconds)/node_seconds)-reference_nodes
    return dict(guaranteed_plan_nodes=guaranteed, additional_reference_nodes=reference_nodes,
                normal_plan_nodes=normal, selected_plan_nodes=selected,
                selected_normal_oil_ul=rates[0]*normal_seconds/60,
                selected_maximum_oil_ul=rates[0]*maximum_seconds/60,
                selected_normal_water_ul=rates[1]*normal_seconds/60,
                selected_maximum_water_ul=rates[1]*maximum_seconds/60,
                selected_normal_seconds=normal_seconds, selected_maximum_seconds=maximum_seconds,
                oil_1000_normal_nodes=max(0, min(thousand_normal, remaining)),
                oil_1000_maximum_nodes=max(0, min(thousand_maximum, remaining)),
                minimum_block_oil_ul=rates[0]*required_seconds/60,
                minimum_block_water_ul=rates[1]*required_seconds/60,
                minimum_block_seconds=required_seconds, upper_rates_ul_min=list(rates))


def assess_endpoint(samples: list[dict], origin: float, end: float, config: SurveyConfig) -> dict:
    """Six *complete* ten-second periods, from post-readback source timestamps.

    Invalid/missing periods cannot disappear through filtering. Individual CV is
    recorded, not gated. Dispersion is assessed on period means, not droplets.
    """
    complete = int(math.floor((end-origin+1e-7)/10.))
    result: dict[str, Any] = dict(steady=False, measurement_valid=False, diameter_um=None, cv=None,
                                  periods=[], flow_mode="unknown")
    if complete < 6:
        result["reason"] = "六个完整10秒源时间窗尚未形成"
        return result
    all_values = []
    insufficient_coverage = False
    for index in range(complete-6, complete):
        start, stop = origin+index*10., origin+(index+1)*10.
        rows = [s for s in samples if start <= s["capture_monotonic"] < stop]
        valid = [s for s in rows if s.get("quality_valid") and s.get("sample_start_monotonic", -1) >= origin
                 and math.isfinite(s["diameter_um"]) and s["diameter_um"] > 0]
        values = [s["diameter_um"] for s in valid]
        result["periods"].append(dict(start=start, end=stop, samples=len(values),
                                     invalid=len(rows)-len(valid), mean_um=mean(values) if values else None))
        if len(values) < config.min_samples_per_period or len(valid) < .9*len(rows):
            insufficient_coverage = True
        all_values.extend(values)
    result.update(
        tail_observed_mean_um=mean(all_values) if all_values else None,
        tail_observed_median_um=median(all_values) if all_values else None,
        tail_observed_sample_count=len(all_values),
    )
    if insufficient_coverage:
        result["reason"] = "尾窗缺少有效液滴或含过多无效测量"
        return result
    centres = [p["mean_um"] for p in result["periods"]]
    centre = mean(centres)
    spread = (max(centres)-min(centres))/centre
    drift = abs(mean(centres[3:])-mean(centres[:3]))/centre
    result.update(measurement_valid=True, diameter_um=mean(all_values), median_um=median(all_values),
                  cv=pstdev(all_values)/mean(all_values), sample_count=len(all_values),
                  mean_spread_fraction=spread, mean_drift_fraction=drift,
                  steady=max(spread, drift) <= config.steady_fraction,
                  reason="稳态均值通过" if max(spread, drift) <= config.steady_fraction else "尾窗均值仍在漂移")
    return result


def freeze_predictor(records: list[dict], nodes: list[dict]) -> dict:
    """Local piecewise forward diagnostic, frozen before held-out V1/V2.

    This is neither shared-model qualification nor an inverse controller. A
    missing stable survey node disables interpolation rather than bridging it.
    """
    required = [n for n in nodes if n["label"] == "C3"][0]["index"]+1
    adaptation = [r for r in records if r["index"] < required]
    frozen = dict(training_indices=[r["index"] for r in adaptation], predictions={},
                  model="local_piecewise_linear_diagnostic", control_authorized=False)
    if len(adaptation) != required or any(not r["endpoint"]["steady"] for r in adaptation):
        frozen["reason"] = "适配节点存在缺测或非稳态；不跨过未知区间预测"
        frozen["version"] = digest(frozen)
        return frozen
    grouped: dict[tuple[float, float], list[float]] = {}
    for r in adaptation:
        grouped.setdefault((r["u"], r["v"]), []).append(r["endpoint"]["diameter_um"])
    inconsistent = any((max(vals)-min(vals))/mean(vals) > .05 for vals in grouped.values())
    if inconsistent:
        frozen["reason"] = "重复参考点或回程差异超过5%；需分历史分支，暂不合并拟合"
    else:
        try:
            predictor = LinearNDInterpolator(list(grouped), [mean(vals) for vals in grouped.values()])
            for node in nodes:
                if node["role"] == "validation":
                    value = float(predictor(node["u"], node["v"]))
                    frozen["predictions"][node["label"]] = value if math.isfinite(value) and value > 0 else None
            frozen["reason"] = "局部前向预测已冻结；需要独立节点检验"
        except QhullError:
            frozen["reason"] = "节点不足以建立二维局部模型"
    frozen["version"] = digest(frozen)
    return frozen


def summarize_survey(records: list[dict], frozen: dict | None, block_references: list[dict] | None = None) -> dict:
    errors = []
    for row in records:
        if row["role"] == "validation":
            prediction = (frozen or {}).get("predictions", {}).get(row["label"])
            endpoint = row["endpoint"]
            errors.append(dict(label=row["label"], predicted_um=prediction,
                               observed_um=endpoint.get("diameter_um"),
                               relative_error=abs(prediction/endpoint["diameter_um"]-1)
                               if prediction and endpoint.get("steady") else None))
    passed = len(errors) == 2 and all(e["relative_error"] is not None and e["relative_error"] <= .05 for e in errors)
    stable = [r for r in records if r["endpoint"].get("steady")]
    a_nodes = sorted([r for r in stable if r["label"] in {"A-2", "A-1", "C1", "A+1", "A+2"}], key=lambda r:r["u"])
    turns = []
    for left, middle, right in zip(a_nodes, a_nodes[1:], a_nodes[2:]):
        if middle["u"]-left["u"] != 1 or right["u"]-middle["u"] != 1:
            continue
        d0, d1, d2 = [r["endpoint"]["diameter_um"] for r in (left, middle, right)]
        if (d1-d0)*(d2-d1) < 0:
            turns.append(dict(label=middle["label"], kind="minimum" if d1 < d0 else "maximum"))
    references = [r for r in records if r["label"].startswith("C")]+list(block_references or [])
    reference_values = [r["endpoint"]["diameter_um"] for r in references if r["endpoint"]["steady"]]
    reference_ok = bool(any(r["label"] == "C4" for r in references) and len(reference_values) == len(references)
                        and (max(reference_values)-min(reference_values))/mean(reference_values) <= .05)
    passed = passed and reference_ok
    measured_diameters = [r["endpoint"]["diameter_um"] for r in stable]
    diameter_nodes = []
    for row in records:
        endpoint = row["endpoint"]
        command = row.get("command") or {}
        diameter_nodes.append(dict(
            label=row["label"], q1=command.get("actual_qc", row.get("qc")),
            q2=command.get("actual_qd", row.get("qd")),
            mean_um=endpoint.get("tail_observed_mean_um", endpoint.get("diameter_um")),
            median_um=endpoint.get("tail_observed_median_um", endpoint.get("median_um")),
            steady=bool(endpoint.get("steady")), measurement_valid=endpoint.get("measurement_valid"),
            reason=endpoint.get("reason"),
        ))
    observed_values = [node["mean_um"] for node in diameter_nodes if node["mean_um"] is not None]
    return dict(stable_nodes=len(stable), measured_nodes=len(records), validation=errors,
                reference_consistency_passed=reference_ok,
                forward_validation_passed=passed, extrema_candidates=turns,
                observed_stable_diameters_um=measured_diameters,
                private_library_measured_range_um=[min(measured_diameters), max(measured_diameters)]
                if measured_diameters else None,
                observed_diameter_nodes=diameter_nodes, measured_trend=steady_trend(diameter_nodes),
                observed_node_mean_range_um=[min(observed_values), max(observed_values)] if observed_values else None,
                continuous_reachable_range=None, phase_map_complete=False, control_authorized=False,
                next_step="独立MPC目标跟踪实测" if passed else "补测、分支建模或检查测量质量")
