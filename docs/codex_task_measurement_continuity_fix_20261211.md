# Codex 任务指令书：生成区测量断窗根因修复、同帧空间隔离、覆盖口径统一与离线实证验证（2026-12-11）

> **编制人**：架构师（Antigravity）  
> **执行人**：Codex  
> **日期**：2026-12-11  
> **Git 基线**：分支 `sjr1`，`HEAD = 2a62a8837bc1c61b55ddc125250fa8cd580a7fcf`（工作区干净）  
> **问题溯源（经 2026-12-11 真机 JSON 与 60 帧原图真实视觉回放证实）**：
> 1. **主真凶（`chip5_session_01` 占 234/234 丢帧 = 100%）**：`x2 = 0.89–0.90` 贴近十字聚焦口，正常液滴周期性捏断时入口出现伸入比仅 `0.225–0.241` 的局部颈部（`< 0.5` 射流阈值）。当前门控把整帧降级为 `undetermined` 并连坐清空同帧下游 2–3 颗完全脱离、两端饱满的独立完整液滴（例如 `raw_00083_f017498.png` 含 3 颗完整柱塞却被清空）。
> 2. **次放大器（`Chip 4` 与 `Chip 5` 共同放大断窗）**：3 s 窗内产出约 10–11 个新鲜帧，`min_fresh_valid_ratio = 0.90` 意味着 `9/11 = 81.8%` 就整窗报废（仅允许丢 1 帧），直接打断连续 5 窗稳态并拖长基线等待；且网关新鲜帧门槛与 `FaultTolerantSupervisoryGate.min_coverage` / `check_steady_windows` 未统一。
> 3. **操作防呆缺口**：壁线抓拍未自动预留上游聚焦口捏断安全退距；CLI 未拦截“初始目标与基准差 `< tolerance_um` 导致只测保持”的误配。

---

## 0. 执行红线（任何子任务不得违背）

1. **虚拟环境与测试环境**：所有 Python 与 `pytest` 命令必须使用 `E:\MCS_QT\.venv\Scripts\python.exe`，设置 `$env:QT_QPA_PLATFORM = 'offscreen'`；PowerShell 5.1 语法禁止 `&&`/`||`。
2. **全程纯离线、零硬件操作**：严禁打开串口泵（COM12/COM3）或工业相机。
3. **只读保护**：
   - 严禁修改 `E:\MCS_QT_Data\recognition\default.json` 及线上权重；前后核验 `default.json` SHA-256 严格等于 `64a368a77dc610f001d08ad6b6dced7dc062bc0cd6e8bcbbda6f56963bed94fc`。
   - 严禁修改或覆盖 `E:\MCS_QT_Data\experiments\tier1_live_20261210\`、`E:\MCS_QT_Data\experiments\tier1_live_20261211\` 及任何既有 `E:\MCS_QT_Data\analysis\*` 目录。
   - 本次离线实证对比报告、审核叠图、pytest 日志与 `manifest.json` 统一写入新目录：
     `E:\MCS_QT_Data\analysis\tier1_continuity_fix_validation_20261211\`
4. **安全红线零退步**：
   - 任何 `optical_fault`（遮挡）、`wall_status != "centered"`、`static_artifact`、真射流（`upstream_ribbon_reach >= 0.5` 或高长径比贯穿长丝）、或流量回读变化，**必须继续一票否决整窗（0 容忍、0 尺寸提交）**。
   - 严禁把与局部入口液丝重叠或缺少洁净油间隔的未断液滴混入尺寸反馈。
   - 保持 `physical_diameter_validated = False`、`Q1 > Q2`、`Q1 - Q2 >= 0.2 µL/min`、`150 µL` 停机底线不变。
5. **暂不自动 commit/push**：完成后保持工作区可审阅，等架构师复核通过后再提交推送。

---

## 1. 任务清单（共 5 项，依次执行）

### 任务 F1（核心治本）：局部入口捏断（`reach < 0.5`）的同帧空间隔离（Spatial Isolation）

改造 `backend/vision/special_case_gate.py`、`backend/vision/rectified_measurement.py`、`backend/orchestrator/vision_adapter.py` 与 `backend/campaign/live_gateway.py`（遵守 `AGENTS.md` “同帧允许完整滴与长丝等类别共存”口径）：

1. **透出完整液滴在扶正条带上的轴向区间坐标**：
   - 在 `reviewed_measurement` / `PlugMeasurement`（及 `to_dict()`）中携带与 `plug_lengths_px` / `complete_plug_flags` 一一对应的扶正条带区间 `plug_intervals_view_px`（或 `accepted_intervals_px`，包含 `[left, right]` 与 `rectified_width_px`、`rectified_height_px`），并保持所有既有字段向后兼容。
2. **区分“真射流停机”与“局部入口捏断共存”**：
   - **真射流 / 贯穿长丝**（`reach is not None and reach >= min_upstream_ribbon_reach`，或存在未关联局部入口但触发高长径比 `aspect_ratio >= 4.0` 的 `hard_filament_evidence`）：**严格保持原行为**——整帧 `regime_label = "unbroken_filament"`、清空全部尺寸、计入连续 2 窗回锚与 `safe_stop_required`。
   - **局部入口捏断共存**（启用 `min_upstream_ribbon_reach` 如 `0.5`，且 `optical_fault is False`、`static_artifact is False`、`phase_sufficient is True`、全部 `upstream_ribbons` 均满足 `reach < min_upstream_ribbon_reach`）：
     - 计算入口排除边界（以扶正条带宽度 `W`、通道高度 `H` 和 `margin_px = 0.5 * H` 计，至少半个通道宽度 ~25 µm 洁净油间隔）：
       - `right_to_left` 流向：排除所有满足 `interval_right > min(rl for rl, _ in upstream_ribbons) - margin_px` 的上游候选；
       - `left_to_right` 流向：排除所有满足 `interval_left < max(rr for _, rr in upstream_ribbons) + margin_px` 的上游候选；
     - 同时只允许本身在 `special_case_gate` 逐候选判定中**非** `unbroken_filament` / `half_droplet` / `occlusion_or_low_snr` 且 `complete_plug_flags[i] is True` 的下游候选保留；
     - 若过滤后下游仍有 **`>= 1` 颗独立、空间隔离的完整液滴**：
       - 在 `LiveOrchestratorGateway::_tier1_frame()` 中仅使用这些**下游隔离完整液滴**的长度计算去拖影等效球径；
       - 保留审计字段：`coexisting_subthreshold_ribbon = True`、`upstream_ribbon_reach`、`excluded_upstream_plug_count`、`isolated_downstream_plug_count`；
     - 若过滤后下游无任何独立完整液滴（`0` 颗）或未提供区间坐标无法证明空间隔离：**必须清空尺寸并降级为 `undetermined`**（绝不盲放行）。
3. **默认向后兼容**：当 `min_upstream_ribbon_reach is None` 时，所有既有行为与测试保持 100% 不变。

---

### 任务 F2（源头减噪）：壁线抓拍自动预留上游聚焦口捏断退距

改造 `tools/capture_tier1_live_walls.py`：
1. 新增可选 CLI 与函数参数 `--upstream-pinch-margin-widths`（默认 `0.0` 保持既有调用向后兼容；提供推荐值如 `1.5`，以及 `--flow-direction {right_to_left,left_to_right}` 默认 `right_to_left`）。
2. 当 `upstream_pinch_margin_widths > 0` 且测量直段剩余长度仍 `>= max(36, 6 * span_px)` 时，沿直段拟合直线从上游入口端收缩 `upstream_pinch_margin_widths * span_px` 像素（例如 `right_to_left` 收缩 `x2`），再用收缩后的直段做奇偶帧独立居中复核与宽度检查，并在 `walls.json` 记录 `upstream_pinch_margin_widths` 与收缩前后 `x1/x2`。
3. 在 `_draw_wall_overlay()` 中用不同颜色虚线/标记标出上游安全退距区间（若启用），方便操作员肉眼确认测量框已安全避开十字聚焦口捏断区。

---

### 任务 F3（覆盖口径科学化与两级统一）：消除 3 s 窗 `9/11` 整数阶梯误杀

改造 `backend/campaign/live_gateway.py`、`backend/campaign/tier1_control.py`、`backend/campaign/tier1_runtime.py` 与 `tools/run_control_tier1_experiment.py`：
1. 在 `Tier1Settings.fast_live()` 及 live CLI 中，将 3 s 窗的新鲜帧覆盖门槛与监督器/稳态检查的 `min_coverage` **统一对齐**（解决昨日审计 `S3` 指出的两级门槛打架问题）：
   - live CLI 默认：`--min-fresh-frames 6`、`--min-fresh-valid-ratio 0.75`（同时保证有效帧硬底线 `valid_frames >= 5`，时间跨度 `>= 1.5 s`，相邻间隔 `<= 0.8 s`）；
   - 将 `Tier1Settings.fast_live()` 的 `min_coverage` 同步设为与新鲜帧有效比一致（支持显式传入 `min_coverage`，默认 `0.75`，离线 10 s 默认 `Tier1Settings()` 保持原 Git 基线值 `0.90` 不变，保证既有仿真与单测 100% 兼容）；
   - 在 `window.metrology` 中始终完整记录 `fresh_frames`、`valid_frames`、`fresh_valid_ratio`、`coexisting_subthreshold_ribbon_frames`、`subthreshold_or_unlocated_filament_frames`、`maximum_ribbon_reach`，确保每个窗口的丢帧与隔离原因 100% 可审计。
2. 再次硬核确认：**任何**故障信号（`optical_fault`、`wall_status != "centered"`、`static_artifact`、`filament_frames > 0`、`evidence_missing`、`not flow_unchanged`）继续整窗清零，不受 `0.75` 覆盖率影响。

---

### 任务 F4（流程防呆）：拦截误设目标与一键偏移生成

改造 `tools/run_control_tier1_experiment.py`：
1. **防误把基线当目标**：在 `--mode live` 且非 `--arm open_loop` 时，若已知基准（`--shared-baseline-um` 或其他显式基线参考）且首台阶目标 `abs(schedule.steps[0][1] - baseline_um) < tolerance_um`，预检/启动直接报错拦截（提示需偏离基线至少一个容差带，除非显式传入 `--allow-hold-only-target`）。
2. **一键偏移台阶参数**：新增可选参数 `--schedule-offsets`（例如 `--schedule-offsets "0:+2.0,120:-2.0"`，搭配 `--shared-baseline-um` 自动按一位小数生成对称目标台阶并校验全部落入 `--confirmed-band` 内，与 `--schedule` 互斥），彻底消除现场人工手算手抄偏差。

---

### 任务 F5（纯离线实证对比 + 回归单测 + 封印）：用今天真实原图证明彻底治好断窗且安全零退步

1. 新增回归测试 `tests/test_tier1_continuity_fix_20261211.py`，覆盖：
   - 同帧空间隔离：局部入口液丝（`reach = 0.23 < 0.5`）+ 下游油间隔 `>= 0.5 * H` 完整滴 → 仅保留下游完整滴尺寸，精准剔除上游相邻/重叠候选；
   - 安全边界：局部入口液丝 + 下游无独立滴（或候选紧贴入口液丝 `< 0.5 * H`）→ 0 尺寸提交、降级 `undetermined`；
   - 真射流边界：`reach >= 0.5`（即使下游有液滴）→ 整帧判 `unbroken_filament`、0 尺寸提交，并**回归验证 12-08 片 2 `70/20` 真实射流录帧依然稳定触发连续 2 窗回锚 + `safe_stop_required`**；
   - 两级覆盖口径统一（`9/11 = 0.818` 通过 `0.75` 且 `valid >= 5`，`5/11 = 0.45` 拒收，遇任一故障信号 0 容忍拒收）；
   - 壁线抓拍上游捏断退距计算与叠图输出；
   - `--allow-hold-only-target` 拦截与 `--schedule-offsets` 自动生成。
2. 编写可复现离线验证脚本 `tools/validate_tier1_continuity_fix_20261211.py`，输出至 `E:\MCS_QT_Data\analysis\tier1_continuity_fix_validation_20261211\`：
   - 只读回放今天 `chip5_session_01` 三臂全部 `.raw_frames` 与 `chip4_offset_proposed_fixed_view_02.raw_frames`、`chip4_offset_discrete_pi_fixed_view_02.raw_frames`，按真实控制窗口结构做 **修复前（2a62a88 旧口径）vs 修复后（F1+F3 新口径）** 定量对比：
     - 帧级有效率提升幅度；
     - 窗级接收率与连续 5 窗稳态达成情况；
     - **精度一致性硬核验**：修复后新挽回的“局部捏断共存帧”中下游独立滴直径中位数 vs 同阶段原无液丝洁净帧的直径中位数差值（核验偏差极小、无未断长丝尺寸污染！）；
   - 同步附上 **安全红线零退步验证**（12-08 `70/20` 真实射流录帧演练 + 12-10 `20 s` 遮挡回放）；
   - 导出 1 张直观对比审图（`continuity_before_after_audit.png`，标注局部入口捏断区、被剔除的上游候选和保留的下游独立完整液滴）+ `report.md` + `metrics.json` + `manifest.json`（含 `default.json` 前后 SHA-256）。
3. 更新 `docs/INDEX.md`（登记本任务书）与 `backend/campaign/README.md`，跑专项测试与**全库 `pytest`**（日志保存至 `E:\MCS_QT_Data\analysis\tier1_continuity_fix_validation_20261211\pytest_full.log`），要求 **0 failed**、`git diff --check` 通过。

---

## 2. 完成后汇报格式（暂不自动 commit/push）

请简明汇报：
1. 主仓库改动文件清单与 F1–F4 核心逻辑要点；
2. 今天 `chip5_session_01` 与 `chip4` 原图回放的**修复前 vs 修复后对照表**（帧有效率、窗接收率、稳态连续性、挽回帧与洁净帧的尺寸偏差）；
3. 安全红线回归结果（12-08 `70/20` 真实射流录帧、12-10 遮挡帧、空间隔离边界单测）；
4. 专项与全库 `pytest` 汇总、`manifest.json` SHA-256 及 `default.json` 前后 SHA-256。
