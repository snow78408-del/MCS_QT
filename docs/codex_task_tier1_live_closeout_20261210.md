# Codex 任务指令书：2026-12-10 真机闭环封印、论文真机主图、现场补丁合入与现存不足独立排查

> **编制人**：架构师（Antigravity）\
> **执行人**：Codex\
> **日期**：2026-12-10\
> **Git 基线**：分支 `sjr1`，`HEAD = 9c16c8d300fac3068f076889564627cddec13d42`\
> **上游依据**：
> - [control_tier1_paper_and_experiment_plan_20261206.md](control_tier1_paper_and_experiment_plan_20261206.md)
> - 批次二真机标定档：`E:\MCS_QT_Data\calibrations\tier1_batch2_in_chip_20261209\calibrated_metrology_batch2_in_chip.json`（G1 `M2_joint_blur_film`，`acceptance_status = "accepted_in_chip_bias_observed"`，`physical_diameter_validated = false`）
> - 2026-12-10 原始真机闭环目录（只读）：`E:\MCS_QT_Data\experiments\tier1_live_20261210\`

---

## 0. 执行红线（任何子任务不得违背）

1. **虚拟环境与测试环境**：所有 Python 与 `pytest` 命令必须使用 `E:\MCS_QT\.venv\Scripts\python.exe`，设置 `$env:QT_QPA_PLATFORM = 'offscreen'`；PowerShell 5.1 语法禁止 `&&`/`||`。
2. **全程纯离线、零硬件操作**：严禁打开串口泵（COM3）或工业相机。
3. **只读保护**：
   - 严禁修改 `E:\MCS_QT_Data\recognition\default.json` 及线上模型权重；执行前后均核验 `default.json` SHA-256 严格等于 `64a368a77dc610f001d08ad6b6dced7dc062bc0cd6e8bcbbda6f56963bed94fc`。
   - 严禁修改、移动或覆盖 `E:\MCS_QT_Data\experiments\tier1_live_20261210\` 及任何既有 `E:\MCS_QT_Data\analysis\*` 目录。
   - 本次全部离线汇总、原图审计、主图、pytest 日志与不足排查报告统一写入独立新目录：
     `E:\MCS_QT_Data\analysis\tier1_live_closeout_20261210\`
     并以 `manifest.json` 封印全部输入、输出与相关源码/文档 SHA-256。
4. **物理与安全口径红线**：
   - 保持 `physical_diameter_validated = False` 与 `acceptance_status = "accepted_in_chip_bias_observed"` 诚实口径，不得夸大为已通过跨片独立绝对球径验收。
   - 严格维持 `Q1 > Q2`、`Q1 - Q2 >= 0.2 µL/min`、`150 µL` 停机安全余量，以及所有硬视觉安全门控。
5. **暂不提交或推送 Git**：完成全部编码、封存与全库回归后保持更改可读可核验，等待架构师审阅后再执行 commit/push。

---

## 1. 任务清单（共 5 项，依次执行）

### 任务 T1：将 2026-12-10 真机实证有效的 3 项现场补丁规范合入主仓库

参考 `E:\MCS_QT_Data\experiments\tier1_live_20261210\` 中的临时脚本（`chip1_gateway.py`、`chip2_new_verified_gateway.py`、`chip2_new_recent_runtime.py`），**严禁把任何具体芯片数值（如 `60.562689...`）或实验路径硬编码进主仓库**，保持对所有既有 3,580 项测试 100% 向后兼容：

1. **新鲜识别帧覆盖率口径**（`backend/campaign/live_gateway.py`、`tools/run_control_tier1_experiment.py`）：
   - 在 `LiveOrchestratorGateway` 中增加显式可选参数：`fresh_frame_coverage: bool = False`、`min_fresh_frames: int = 5`、`min_fresh_span_s: float = 1.5`、`max_fresh_gap_s: float = 0.8`、`min_fresh_valid_ratio: float = 0.9`（默认 `fresh_frame_coverage=False` 兼容既有轮询槽位测试；在 `tools/run_control_tier1_experiment.py` 的 `--mode live` 快速控制路径下默认开启，并支持 CLI 参数配置）。
   - 仅当全部硬安全前提同时通过（`wall_status == "centered"`、`static_artifact is False`、`optical_fault is False`、`evidence_missing is False`、`filament_frames == 0`、`flow_unchanged is True`）且窗内去重后的新鲜识别帧满足：数量 `>= min_fresh_frames`、首末 `capture_monotonic` 跨度 `>= min_fresh_span_s`、相邻帧间隔均在 `(0, max_fresh_gap_s]`、有效帧比例 `valid_frames / len(fresh_stamps) >= min_fresh_valid_ratio` 时，按新鲜帧口径接受窗口并设 `expected_frames = len(fresh_stamps)`；同时在 `window.metrology` 记录 `poll_slots`、`fresh_frames`、`coverage_basis = "fresh_recognition_frames"`。
2. **多窗稳态基线锚定**（`backend/campaign/tier1_runtime.py`、`tools/run_control_tier1_experiment.py`）：
   - 在 `run_tier1_campaign()` 新增可选参数：`steady_baseline_windows: int = 1`、`steady_baseline_min_duration_s: float = 0.0`、`steady_baseline_max_duration_s: float | None = None`（默认单窗兼容所有既有调用）。
   - 当 `steady_baseline_windows > 1` 时，调用 `backend.campaign.gates.check_steady_windows()` 审核最近连续 `steady_baseline_windows` 个有效且流量回读匹配的基线窗：达到持续时长且 `audit["steady"] is True` 后，以稳态中位数作为 `baseline_um` 锚点并将 `steady_anchor_audit` 写入 `baseline[-1]`；若基线期触发 `safe_stop_required` 则立即中止；若超过 `steady_baseline_max_duration_s` 或尝试耗尽仍未稳态则以 `baseline_rejected` 退出。
   - 在 `tools/run_control_tier1_experiment.py` 暴露对应 CLI 参数（`--mode live` 搭配快速模式时默认 `steady_baseline_windows=5`、`steady_baseline_min_duration_s=15.0`、`steady_baseline_max_duration_s=180.0`）。
3. **上游液丝伸入视野距离阈值**（`backend/vision/special_case_gate.py`、`backend/campaign/live_gateway.py`、`tools/run_control_tier1_experiment.py`）：
   - 在 `generation_gate_evidence()` 中新增辅助函数计算并始终输出 `upstream_ribbon_reach`（右向左流向取 `(width - left) / width`，左向右流向取 `right / width`，对 `upstream_ribbons` 取最大值，无上游液丝为 `None`），并新增可选参数 `min_upstream_ribbon_reach: float | None = None`（默认 `None` 保持原逻辑）。
   - 在 `LiveOrchestratorGateway` 与 CLI 中支持 `min_upstream_ribbon_reach`（`--mode live` 可默认 `0.5`）：当帧级门控判为 `unbroken_filament` 但 `upstream_ribbon_reach` 为 `None` 或小于阈值时，**必须仍清空该帧液滴长度列表（绝不提交错误尺寸）**、将其降级为 `undetermined`（不触发连续射流停机），并在 `window.metrology` 留存 `ribbon_reach_threshold`、`maximum_ribbon_reach`、`subthreshold_or_unlocated_filament_frames`。
   - 必须使用 12-08 片 2 的 `70/20` 真实射流录制帧（复用 `tests/test_tier1_cleanup_live_bridge_20261208.py` 中的路径）验证在 `min_upstream_ribbon_reach = 0.5` 下仍能稳定触发连续两窗射流确认、回锚 `50/20` 与后续 `safe_stop_required`。

---

### 任务 T2：2026-12-10 真机闭环全分母封印与原图分层视觉审计

编写可复现脚本 `tools/closeout_tier1_live_20261210.py`，只读解析 `E:\MCS_QT_Data\experiments\tier1_live_20261210\`，输出至 `E:\MCS_QT_Data\analysis\tier1_live_closeout_20261210\`：

1. **全分母真机汇总**（`daily_summary.json`、`daily_summary.md`）：
   - 逐条收录目录中**全部运行 JSON**，明确区分正式有效运行（`chip1_fixed_flow_baseline_fresh_frames`、`chip1_proposed_main_validation`、`chip1_retest_120s`、`chip2_final_comparison_pi`、`chip2_final_comparison_standard_mpc_live`、`chip2_final_comparison_proposed_retry`）与全部早期失败/基线拒收/提前安全停机运行（`chip1_fixed_flow_baseline_live_industrial`、`chip2_pi_paired`、`chip2_replacement_pi`、`chip2_aligned_pi`、`chip2_new_support_pi` 等所有其余运行记录）。
   - 逐条统计：状态、失败或退出原因、确认停启次数、各台阶稳态中位数/MAE/达标窗数/稳态切片、累计耗油、终态 `Q1/Q2`、P50/P95 采→识耗时与控制器求解耗时、`stop_verified` 及原始文件 SHA-256。
   - 专题统计两项实机工程特征：① 全部确认停启事务的耗时分布与编码/回读误差；② 各臂每次确认停启后出现 `wall_evidence_blocked` 的持续窗口数与秒数。
2. **原图分层视觉审计**（`raw_frame_visual_audit.json`、`raw_audit_strip.png`）：
   - 从 Chip 1（`chip1_retest_120s`、`chip1_proposed_main_validation`）和 Chip 2（三臂正式对照）的 `.raw_frames\` 中分层抽样至少 **30 帧**（覆盖 Chip 1 两台阶稳态、20 s 纯黑遮挡中段、移开黑纸首恢复窗、`90 µm` 拒接段、Chip 2 三臂台阶 1/2 末段），记录文件名、帧号、阶段、灰度峰峰值/均值与 SHA-256，并拼出标注清晰的原图审核条 `raw_audit_strip.png`。
3. **封印清单**（`manifest.json`）：记录全部只读输入文件、全部产出文件、相关代码与文档 SHA-256，以及 `default.json` 前后 SHA-256。

---

### 任务 T3：生成 IEEE 一区出版级真机主图 Fig. 4 与 Fig. 5

编写可复现脚本 `tools/tier1_live_figures_20261210.py`，严格沿用 `tools/control_tier1_sim_figures.py` 的风格规范（Arial 字体、统一学术色板、去上右边框、600 DPI PNG + 矢量 SVG），并运行面板对齐、PDF 字号与文字碰撞自动质检（`audit_panel_alignment.py`、`audit_pdf_text.py`、`audit_figure_collisions.py`，要求 **0 failures、0 warnings**），输出至 `E:\MCS_QT_Data\analysis\tier1_live_closeout_20261210\figures\`：

1. **Fig. 4**（`fig4_chip1_live_adaptation_and_faults.{png,svg}`）：Chip 1 真机在线自纠偏 + 实机故障防护全功能主图
   - 面板 A/B：`chip1_retest_120s` 双台阶（`63.0 → 59.0 µm`）视觉去拖影直径轨迹 + 参考台阶 + `±1 µm` 容差带 + 量化 `Q1` 阶梯与确认停启三角标，清晰标出首步过冲后仅 1 次在线模型修正即稳态锁定的事件；
   - 面板 C/D：`chip1_proposed_main_validation` 真实 **20 s 黑纸遮挡自愈**（阴影带标注 0 次调泵 + 揭纸首 3 s 窗恢复）与 **1 min `90.0 µm` 域外目标拒接**（阴影带标注 `out_of_domain_rejected`、0 次调泵），并嵌入 2 张高对比原图小插图（正常完整柱塞帧 vs 纯黑遮挡帧 `raw_00138`）。
2. **Fig. 5**（`fig5_chip2_three_arm_live_comparison.{png,svg}`）：Chip 2 同片三臂实机对照主图（`discrete_pi` vs `standard_mpc` vs `proposed`，目标 `63.1 → 59.1 µm`）
   - 面板 A：三臂实测液滴直径时程叠加参考台阶与 `±1 µm` 容差带；
   - 面板 B：三臂量化油相流量 `Q1`（或 `Q1/Q2`）阶梯与确认停启事件标记；
   - 面板 C/D：定量对比柱状图（确认停启次数、两台阶稳态误差/达标状态、累计耗油量与终态 `Q1`）。

---

### 任务 T4：补齐回归测试、更新文档与全库验证

1. 新增 `tests/test_tier1_live_hardening_20261210.py`，完整覆盖：
   - 新鲜帧覆盖率的通过与拒收边界（帧数不足、时间跨度不足、间隔超限、有效率不足，以及遮挡/射流/壁线偏移/流读回不一致绝不放行）；
   - 多窗稳态基线锚定（瞬态漂移不提前锁锚、连续 5 窗稳态取中位数锚定、基线期射流立即 `safe_stop_required`、单窗默认兼容）；
   - 上游液丝伸入阈值（`< 0.5` 降级 `undetermined` 且清空尺寸、`>= 0.5` 判 `unbroken_filament`，以及 12-08 片 2 真实 `70/20` 射流录制帧回归验证稳定触发回锚与 `safe_stop_required`）。
2. 更新 `docs/INDEX.md` 与 `docs/control_tier1_paper_and_experiment_plan_20261206.md`，登记本任务书、2026-12-10 真机封印包及 Fig. 4 / Fig. 5 路径。
3. 运行专项测试与全库 `pytest`，将完整日志保存至 `E:\MCS_QT_Data\analysis\tier1_live_closeout_20261210\pytest.log`，要求 0 failed。

---

### 任务 T5：全项目现存不足与一区审稿人风险独立审视

以 **IEEE TIE / T-MECH 严格审稿人 + 资深系统工程审计员** 双重视角，逐项核对主仓库代码、`docs/control_tier1_paper_and_experiment_plan_20261206.md`、12-08 标定与 12-04 盲测、522 案 `v3_fixed` 仿真与 2026-12-10 真机闭环数据，输出带具体文件与数据证据的审视报告：
`E:\MCS_QT_Data\analysis\tier1_live_closeout_20261210\gap_and_reviewer_risk_audit.md`

必须覆盖 4 个维度：
1. **物理计量与跨片泛化不足**（12-04 盲测偏差、观察区 vs 生成区验证边界、`physical_diameter_validated=False` 论文合规边界、潜在未解耦误差源）；
2. **真机实验充分性与审稿人易攻击点**（独立芯片样本量、Chip 2 同片对比无反序对照、Chip 1 遮挡段与双台阶分卷、停启后 `wall_evidence_blocked` 延迟、真实 `70/20` 射流仅录制帧演练 vs 实机诱发等）；
3. **工程代码、实时性与可复现性隐患**（推理耗时波动、壁线瞬态、默认参数、文档/代码一致性等）；
4. **投稿物料与理论证明核验缺口**（距离一区完稿还缺哪些图表、表格、理论假设核对或代码整理）。

每条不足须按 **P0（投稿前必解硬伤）/ P1（高性价比加分项）/ P2（可在 Limitations 诚实说明、不必再补芯片）** 分级，并明确标出“纯离线/写作可解”还是“必须补跑真机”。

---

## 2. 完成后汇报格式

暂不执行 `git commit` 或 `git push`。完成后请简明汇报：
1. 主仓库改动文件清单与 T1 三项补丁验证结论；
2. 2026-12-10 全分母统计摘要（成功/失败数量及核心指标表）；
3. Fig. 4 / Fig. 5 与 `raw_audit_strip.png` 的自动质检结果（对齐/字号/碰撞）；
4. 专项与全库 `pytest` 结果、`manifest.json` SHA-256 及 `default.json` 前后 SHA-256；
5. T5 独立排查出的 P0 / P1 / P2 不足清单与直接建议。
