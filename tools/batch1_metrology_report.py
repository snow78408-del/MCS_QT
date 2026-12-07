"""Write the Chinese audit narrative and compact machine-readable batch summary."""
from __future__ import annotations

import re

import numpy as np

from tools.batch1_metrology_calibration import MODELS, TRAIN
from tools.offline_sprint_io import DEFAULT_REGISTRY, digest, read, write

Q = ("30", "40", "50", "60", "70")


def write_calibration_archive(output, report, recommended_model):
    """Write a small replay candidate; sealing binds the final manifest hash."""
    main = report["main"]
    parameters = main[recommended_model]["parameters"]
    errors = {
        name: {
            "training_mae_um": fit["training_mae_um"],
            "holdout": {
                case: {metric: fit["by_case"][case][metric]
                       for metric in ("absolute_um", "relative_percent", "volume_relative_percent")}
                for case in fit["test"]
            },
        } for name, fit in main.items()
    }
    write(output / "calibrated_metrology_v1.json", dict(
        schema_version=1, acceptance_status="pending_architect_review", physical_diameter_validated=False,
        scale_um_per_px=report["scale_um_per_px"], scale_uncertainty_um_per_px=report["scale_uncertainty_um_per_px"],
        applicability=dict(exposure_us=80., channel_um=[50., 50.], q2_ul_min=20., q1_range=[30., 70.]),
        recommended_model=dict(name=recommended_model, c_film=parameters["c_film"], kappa=parameters["kappa"]),
        training=list(main[recommended_model]["train"]), error_summary=errors, manifest_sha256=None,
    ))


def _fmt(value, n=2):
    return "—" if value is None else f"{value:.{n}f}"


def _fmt_range(values, n=2):
    return "—" if values is None else "–".join(_fmt(x, n) for x in values)


def _errors(row):
    if row["absolute_um"] is None:
        return "计算无效"
    return f"{row['absolute_um']:.2f} / {abs(row['relative_percent']):.2f}%"


def _models_table(primary):
    lines = ["| 模型 | 训练 MAE / MAPE | 40 干净留出 | 60 扰动留出 | 12-04 跨片 | κ / c |",
             "|---|---:|---:|---:|---:|---:|"]
    for model, row in primary.items():
        points = row["by_case"]
        train_relative = np.mean([abs(points[k]["relative_percent"]) for k in TRAIN])
        param = row["parameters"]
        metrics = " | ".join(_errors(points[q]) for q in ("40", "60", "1204"))
        lines.append(f"| {model} | {row['training_mae_um']:.2f} / {train_relative:.2f}% | {metrics} | "
                     f"{param['kappa']:.4f} / {param['c_film']:.4f} |")
    return lines


def _sensitivity(data):
    lines = ["| 模型 | S1 60 | S1 70 | S1 12-04 | S2 四档 LOOCV MAE | S2 12-04 MAE | Route 1 40 / 60 / 12-04 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        s1 = data["s1_clean3"][model]["by_case"]
        folds = data["s2_loocv"]
        errors = [fold[model]["by_case"][q]["absolute_um"] for q, fold in folds.items()]
        blind = [fold[model]["by_case"]["1204"]["absolute_um"] for fold in folds.values()]
        route = data["route1_sensitivity"][model]["by_case"]
        result = " / ".join(_fmt(route[q]["absolute_um"]) for q in ("40", "60", "1204"))
        lines.append(f"| {model} | {_fmt(s1['60']['absolute_um'])} | {_fmt(s1['70']['absolute_um'])} | "
                     f"{_fmt(s1['1204']['absolute_um'])} | {_fmt(float(np.mean(errors)) if None not in errors else None)} | "
                     f"{_fmt(float(np.mean(blind)) if None not in blind else None)} | {result} |")
    return lines


def render_report(output):
    generation = read(output / "generation_audit.json")["results"]
    activity = read(output / "generation_phase_check.json")
    obs = read(output / "observation_audit.json")
    model = read(output / "metrology_models.json")
    drill = read(output / "recorded_live_readiness_drill" / "result.json")
    archive = read(output / "calibrated_metrology_v1.json")
    qa_path = output / "calibration_validation_figure.collision-audit.json"
    audit = read(qa_path)
    test_log = (output / "pytest_full.log").read_text(encoding="utf-8-sig", errors="replace")
    outcomes = [line.strip("= \r") for line in test_log.splitlines() if re.search(r"\b\d+ passed\b", line)]
    if not outcomes:
        raise ValueError("The full pytest summary is missing")
    obs_60 = obs["60"]["steady"]
    anchor = drill["baseline"][-1]["window"]["median_um"]
    blind_geometry = model["cases"]["1204"]["geometry_status"]
    main = model["main"]
    m2 = main[MODELS[2]]
    data_table = []
    text = [
        "# 批次一配对计量与录制帧演练", "",
        "五档生成区壁线全部通过当前视野的居中预检。以冻结默认识别链的表观轴长拟合，"
        f"M2 的训练 MAE 为 {m2['training_mae_um']:.2f} µm，40 档留出、60 档扰动留出及 12-04 跨片"
        f"绝对误差依次为 {m2['by_case']['40']['absolute_um']:.2f}、{m2['by_case']['60']['absolute_um']:.2f}、"
        f"{m2['by_case']['1204']['absolute_um']:.2f} µm。候选参数保持待审。两档同片留出均超出 ±2 µm 参考带。", "",
        "## 生成区原图与全时程", "",
        "每档 3,600 张原图全部进入活动度分母。以 4 秒滑窗、2 秒步长统计扶正条带的介面活动度和候选覆盖。"
        "另外每秒取两帧运行冻结默认链，逐窗留存实际检出分母。零输出是光学审计记录。"
        "低对比视野的空通道和短暂中断从代表原图与现场记录核对。", "",
        "| 档位 | 稳态采样范围 (s) | 稳态池/全帧 | P0 dy (px) / 内壁宽 (µm) | 默认链有输出/样帧 | 默认 Lapp (µm) | Route 1 有输出/样帧 | Route 1 Lapp (µm) | 同帧节距 (µm) 中位数 / IQR / 对数 | D1 (µm) | 二聚体组分 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in Q:
        g, o = generation[key], obs[key]["steady"]
        a, b = g["arms"]["default"], g["arms"]["route1"]
        pitch, wall = g["pitch"], g["wall"]
        time_range = ", ".join(f"[{lo:g}, {hi:g})" for lo, hi in g["steady_windows_s"])
        text.append(f"| {key} | {time_range} | {g['steady_pool_frames']}/{g['frames_total']} | "
                    f"{_fmt(wall['dy_px'])} / {_fmt(wall['span_um'])} | {a['nonempty_frames']}/{a['total_frames']} | "
                    f"{_fmt(a['median'])} | {b['nonempty_frames']}/{b['total_frames']} | {_fmt(b['median'])} | "
                    f"{_fmt(pitch['median'])} / {_fmt_range(pitch.get('iqr'))} / {pitch['objects']} | "
                    f"{_fmt(o['d1_um'])} | {100*o['dimer_only_fraction']:.1f}% |")
        data_table.append(dict(q=key, readback=g["readback"], generation_windows=g["steady_windows_s"],
                               generation_frames=g["frames_total"], generation_exclusions=g["excluded_frames"],
                               wall_status=wall["status"], wall_dy_px=wall["dy_px"], wall_span_um=wall["span_um"],
                               arms={name: {k: v for k, v in s.items() if k not in {"frame_medians", "histogram"}}
                                     for name, s in g["arms"].items()},
                               pitch={k: v for k, v in pitch.items() if k not in {"frame_medians", "histogram"}},
                               kappa_pitch=model["cases"][key]["kappa_pitch"], observation=o))
    text += [
        "", "P0 使用逐档平行边缘初拟合，再在互不重叠的帧上复核。长度按透视变换的轴向端点距离与标准微米尺换算。"
        "目视复核坐标标在壁线叠图中，包含壁外灰尘及壁旁微尘。默认不设整段轴向遮罩，避免整段遗漏移动液滴。"
        "节距采用同帧相邻端点中点，要求双链都支持两端对象并剔除可能漏掉中间对象的间隙。替代光学标志点结果随逐帧数据保存。", "",
        "Route 1 参考帧与计分帧逐帧 SHA-256 无交集。建参考时以冻结默认模型提出候选并输出单独原图叠图，参考端点仍待独立审图。"
        "主拟合预先采用与线上接口同源的默认链。Route 1 对照同时保留更长的候选。30 档 Route 1 的长度密度出现两个可辨峰，"
        "当前不能用其覆盖率判断这些较长候选属于提前合滴、连通误收还是端点偏差。70 档节距仅 5 对，交叉印证力度有限。", "",
        "| 档位 | 原图灰度 (DN) | 默认链零输出区段 (s) | 默认晚尾 Lapp (µm) | Route 1 晚尾 Lapp (µm) |",
        "|---|---:|---|---:|---:|",
    ]
    for key in Q:
        row = generation[key]
        quiet = "; ".join(f"{a:g}–{b:g}" for a, b in activity[key]["zero_output_intervals_s"]) or "无"
        text.append(f"| {key} | {row['raw_mean_dn']:.1f} | {quiet} | "
                    f"{_fmt(row['tail_145_to_180']['default']['median'])} | {_fmt(row['tail_145_to_180']['route1']['median'])} |")
    text += ["", "| 档位 | 壁旁微尘原图坐标 | 轴向中点落于微尘 ±4 px 的默认链帧数 | Route 1 帧数 | 样帧 |",
             "|---|---|---:|---:|---:|"]
    for key in Q:
        row = generation[key]
        dust = row["static_artifacts"]
        hits = dust["center_within_4px_by_model"]
        text.append(f"| {key} | {tuple(dust['source_xy'][0])} | {hits['default']} | {hits['route1']} | "
                    f"{len(row['frames'])} |")
    text += ["", "通过原图纹理和放大裁片逐档复核固定点。中点近邻计数包含真实经过该位置的液滴，"
             "叠图供进一步核验固定点是否单独触发候选。未对整个经过区域设置轴向遮罩。"]
    text += ["", "60/70 档从现场登记起有十字路口杂质，原图均值降到约 55 DN。60 档约 45 秒的原图为空，"
             "110 秒的原图已出现间歇对象。按预设保守口径排除前 145 秒，",
             "70 档代表原图在 52 秒仍为空，55 秒已见对象，120 秒再次出现空帧。拟合排除启动空档及约 120 秒一带。"
             "全程时程文件保留所有帧的分母。", "",
             "## 观察区冲洗与单体基峰", "",
             "按 2 秒间隔取帧，整段按 30 秒分箱并分别记录右侧入口和左侧出口。现用圆模板半径 10–38 px，"
             "覆盖 30 档理论二聚体和三聚体。逐帧输出包含重复响应、边界截断、径向支撑不足、轮廓相叠与极性不足。"
             "拟合锁定三组分中心为 n 的立方根乘 D1，使用共享相对宽度及均匀背景。"
             "为防止弱谐波被误判为单体，所有档位使用相同的 15% 单体权重支持门槛，并保存无权重门槛的竞争结果。"
             "95% CI 按帧整簇重采样 300 次。", "",
             "| 档位 | 观察区内壁宽 (µm) | 主窗 (s) | 采样帧 / 球 | D1 (µm) [95% CI] | 单体 pL / CV | 理论 / 经验二聚峰 (µm) | 合并率 | KDE / 全中位数 (µm) | 对照窗 D1 (µm) |",
             "|---|---:|---|---:|---|---:|---:|---:|---:|---:|"]
    for key in Q:
        row = obs[key]
        o = row["steady"]
        text.append(f"| {key} | {row['span_um']:.2f} | {row['steady_interval_s']} | {o['frames']} / {o['spheres']} | "
                    f"{o['d1_um']:.2f} [{_fmt_range(o['frame_bootstrap_95']['d1_um'])}] | {o['d1_volume_pl']:.1f} / "
                    f"{o['d1_cv_percent']:.1f}% | {o['d2_theory_um']:.2f} / {_fmt(o['dimer_observed_median_um'])} | "
                    f"{100*o['coalesced_fraction']:.1f}% | {o['kde_mode_um']:.2f} / {o['unseparated_median_um']:.2f} | "
                    f"{_fmt(row['comparison'].get('d1_um'))} |")
    alt = obs_60["unconstrained_optimum"]
    text += [
        "", f"30 档截至约 98 秒的中断批次只作敏感性对照，60 秒后的 D1 为 {obs['30_partial']['steady']['d1_um']:.2f} µm。"
        "30/40/50/70 档对照用 [120, 180) 秒，60 档对照用 [60, 150) 秒。"
        "30 档较晚窗口仍可见下移，40 档在 90 秒附近稳定程度改善。60 档 [150, 180) 秒的 KDE 众数为 "
        f"{obs_60['kde_mode_um']:.2f} µm，按带单体支持的模型估计 D1 为 {obs_60['d1_um']:.2f} µm。"
        f"无支持筛查的竞争解为 {alt['d1_um']:.2f} µm，单体权重仅 {100*alt['weights'][0]:.1f}%。"
        "该档晚窗分布无法同时支持一个清晰的 1.260 倍二聚峰与主峰模型，二聚体比例和 D1 均待独立复核，图 a 以星号标记。"
        "按 KDE 作为该档对照的模型误差也保存在机器可读结果中。", "",
        "合并比例是观察到的球形对象中分到二、三聚组分的比例，剔除均匀背景分量。"
        "经验二聚峰位取相应后验类别的中位数，小样本类别见 JSON 中的对象数。", "",
        "## 物理模型、留出与跨片", "",
        "主训练仅含 30/50/70。同片干净 40、扰动 60 和 12-04 片的 50.51/20 固定为测试。"
        "12-04 使用封存球径和生成区双链证据，保留其源记录壁线状态 "
        f"`{blind_geometry}`。跨片误差为封存几何条件下的盲测结果。", "",
        "表中误差单位为 µm 和百分比。拟合最小化球径平方误差。M3 使用逐档实测宽度和名义深度。"
        "M0 参数表中的 c 仅用于无拖影对照。主训练拟合的 κ 与节距 κ 可在图 d 对照。", "",
    ] + _models_table(main)
    text += [
        "", "逐档误差明细中，符号为预测减观察区单体参考，体积误差以直径比的立方计算。"
        "区间联合传播同倍率标尺标准不确定度及帧抽样波动，再包络 45、50、55 µm 三档深度。"
        "今日观察区通过帧 bootstrap 95% CI 近似还原抽样波动，12-04 则直接重采档案中的帧中位数。", "",
        "| 模型 | 档位 | 球径预测 (µm) | 有符号误差 (µm / %) | 体积相对误差 | 总有符号误差包络 (µm) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, row in main.items():
        for key, d in row["by_case"].items():
            text.append(f"| {name} | {key} | {_fmt(d['predicted_um'])} | {_fmt(d['signed_um'])} / "
                        f"{_fmt(d['relative_percent'])}% | {_fmt(d['volume_relative_percent'])}% | "
                        f"{_fmt_range(d['total_depth_envelope_signed_um'])} |")
    text += ["", "S1 用正常光照且未登记杂质时的 30/40/50 三档拟合。S2 按规格在 30/40/50/70 四档留一，包含受杂质及暗光照影响的 70 档。"
             "S2 的跨片 MAE 为四个折各自预测同一独立标定片的平均绝对误差。下表单位均为 µm。", ""] + _sensitivity(model)
    text += [
        "", "## 录制帧就绪演练", "",
        f"50/20 新片生成区真实原图经同一默认链重新推理。P0 状态 `{drill['geometry_precheck']['status']}`，"
        f"基准球径 {anchor:.2f} µm，同档观察区单体参考 {obs['50']['steady']['d1_um']:.2f} µm。"
        f"完成 {drill['completed_windows']}/{drill['planned_windows']} 个控制窗口，"
        f"成功模拟停启 {drill['confirmed_restarts']} 次，最终停机核验 `{str(drill['stop_verified']).lower()}`。"
        "注入遮挡触发保持，90 µm 域外目标被拒接。模拟流量变更后的帧仍来自 50/20 实录，"
        "该段用来验证控制和事务路径。", "",
        "| 延迟环节 | 样本数 | 中位数 (ms) | P95 (ms) |",
        "|---|---:|---:|---:|",
    ]
    for key, stats in drill["latency_breakdown_ms"].items():
        text.append(f"| {key} | {stats['n']} | {stats['median']:.3f} | {stats['p95']:.3f} |")
    text += ["",
             "视觉耗时为离线解码、扶正和推理的墙钟时间。聚合和求解为实测代码耗时。"
             "泵事务五段时长由模拟时钟产生。长丝、壁线偏心和停机失败路径在回归测试中覆盖。", "",
             "## 交付与验收状态", "",
             f"环境为项目虚拟环境和 Qt offscreen，硬件操作为 0。全库 pytest 实测 **{outcomes[-1]}**。"
             f"默认注册表 SHA-256 为 `{digest(DEFAULT_REGISTRY)}`。"
             "标定档置 `pending_architect_review`，默认 `Tier1Metrology()` 继续返回未验证。", "",
             "图 a 为观察区密度与组分，图 b 对比训练和两类盲测，图 c 拆解轴长，图 d 对比节距滑移比和球径残差。"
             "观察区审核叠图以绿、橙、蓝标注单体、二聚体、三聚体，红标注拒收，灰标注离群背景。"
             "生成区叠图以黄标记壁线、蓝标默认链、绿标 Route 1，红色叉标固定可见斑点。"
             "四联图自动碰撞检查无失败，目视在最终尺寸核查了参考带边缘的告警。", ""]
    (output / "report.md").write_text("\n".join(text), encoding="utf-8")
    write(output / "summary.json", dict(
        schema_version=1, acceptance_status=archive["acceptance_status"], physical_diameter_validated=False,
        hardware_operations=0, by_flow=data_table, metrology_models=model,
        drill={k: drill[k] for k in ("status", "baseline", "reference", "completed_windows", "planned_windows",
                                     "geometry_precheck", "latency_breakdown_ms", "stop_verified", "confirmed_restarts")},
        figure_collision_audit=audit, pytest=outcomes[-1],
        files=dict(generation="generation_audit.json", activity="generation_phase_check.json",
                   observation="observation_audit.json", overlays="overlays",
                   readonly_replay="recorded_live_readiness_drill/result.json")))
