# Codex 离线冲刺任务指令书：观察区自由球标定、束流图库、12-04 视觉验收、母库曲线修复与 Fig. 3 归因干跑

- **日期**：2026 年 12 月 5 日（对应终版总纲 [nc_evolving_expert_library_outline_20261205.md](nc_evolving_expert_library_outline_20261205.md)）
- **协作分工**：架构设计、规格冻结与独立验收（Antigravity / Gemini）→ 编码、离线实验执行与结构化汇报（Codex CLI）
- **安全与运行硬红线**：
  1. 全程使用项目虚拟环境 `.venv/Scripts/python.exe`，严禁使用系统 Python；
  2. **零硬件操作**：不连接真实相机、串口或泵；不修改桌面默认前端入口；**绝不覆写** `E:\MCS_QT_Data\recognition\default.json` 与生产控制器授权状态；
  3. **绝不覆盖已有目录**：所有新分析产物必须写入本文指定的新建独立目录，目录已存在时报错退出；
  4. **严守计量与科学诚信红线**：
     - 12-04 实验分析统一采用标准线性微米尺实测尺度 **`1.6246665 ± 0.002859 µm/px`**（`E:\MCS_QT_Data\calibrations\hikrobot_stage_micrometer_20261204_213025\micrometer_scale_measurement.json`），**严禁沿用** `session_summary.json` 中旧误配值 `0.160353`；
     - 单档观察区配对仅记为 `single_flow_pilot_only = true`，不得宣称全范围修正系数 $c$ 已完成留出验证；
     - 所有算法输出均不得伪装为人工盲标真值；所有分母必须完整保留失败、低覆盖、未决与排除项；
  5. 保持 `from __future__ import annotations`、清晰类型标注，全部完成后运行专项与完整受影响测试并附实测证据与文件哈希。

---

## 任务 1：12-04 已采 `50.51/20` 生成区 ↔ `430 × 430 µm` 观察区自由球配对分析（直击 Fig. 1c / 1d）

### 背景与只读数据源
- 生成区 3,600 帧（180 s，20 Hz，`50.51/20 µL/min`，流向 `right_to_left`）：`E:\MCS_QT_Data\experiments\fixed_flow_generation_20261204_183437\`
- 观察区 3,600 帧（180 s，20 Hz，背靠背同流量）：`E:\MCS_QT_Data\experiments\fixed_flow_observation_20261204_183950\`
- 权威像素尺：`E:\MCS_QT_Data\calibrations\hikrobot_stage_micrometer_20261204_213025\micrometer_scale_measurement.json`（`1.6246665180270816 ± 0.002859046035696533 µm/px`）
- **原图实勘特征**（已人工查图确认）：观察区为浅灰明场宽通道，液滴呈**上暗下亮浮雕圆形单层密排**（传统简单阈值二值化会失效），上方通道外存在孤立杂物点，左端存在视野截断半圆；生成区右侧为十字聚焦口，左侧直道中上部有一颗固定挂壁杂点。

### 冻结实现规格
1. **新建通用观察区自由球测量工具 `tools/measure_observation_free_spheres.py`**（后续补测其余 3–4 档将直接复用）：
   - 自动从多帧中值图提取观察区上下内壁与多边形内部 ROI（支持显式 JSON 覆盖），**屏蔽通道外杂物**与左右边界截断区；
   - 针对明场斜照明浮雕圆特征实现稳健检测与**亚像素径向边缘圆拟合**（如梯度/Hough 初定位 + 径向梯度峰亚像素拟合），显式剔除：触碰 ROI 边界的截断液滴、非圆/重叠双峰、拟合残差超限候选；
   - 在稳态末段（`60–180 s`）按固定稀疏间隔抽样（如每 2–3 s 抽 1 帧，共 ≥40–60 帧，确保流过换批以降低重复计滴），输出：
     - 检出自由球总数、每帧中位滴数、自由球直径均值 / 中位数 / SD / 单分散 CV（`µm`）、等效球体积均值 / 中位数（`pL`）；
     - 异常大滴/疑似合并筛查统计（标注阈值依据、异常计数 `k/n`，并导出全部异常候选局部放大图供人工核查）；
   - **强制人工审核叠图**：导出至少 `6` 张不同时刻的观察区全帧拟合叠加图（标注 ROI 边界、采纳绿圈、剔除红圈及每滴直径 `µm`）以及 1 张单滴放大拟合校验拼图（`overlay_obs_*.png`）。
2. **新建生成区↔观察区配对标定脚本 `tools/analyze_generation_observation_pair.py`**：
   - 对 `fixed_flow_generation_20261204_183437` 末段 `60–180 s` 先确定并核验上下内壁（通过 `precheck_wall_centering()` 核验居中，显式标注固定杂点坐标、实测内壁跨度 `span_px` 及按 `1.624667 µm/px` 换算的实际通道宽 `W_meas_um`）；
   - 分别用当前默认链路与路线一候选（或同一验证壁线）计算生成区末段稳定柱塞轴长 $L$（像素、$L/W$ 及未修正 `c = 1.0` 条件等效球径），导出至少 `6` 张生成区叠框校验图（`overlay_gen_*.png`）供人工肉眼核对端点；
   - 分别按 **标称截面 `50 × 50 µm`** 与 **实测内壁宽 `W_meas × 50 µm`** 两种口径，使用 `backend/vision/plug_geometry.py` 统一公式反算首个实测体积修正系数 $c = V_{\text{obs,free}} / V_{\text{gen,plug}}(c=1.0)$ 及误差传递（纳入标尺 `±0.0029 µm/px`、测量波动及通道深度 ±5 µm 敏感性区间）；
   - 输出明确写入 `single_flow_pilot_only: true`、`physical_diameter_validated: false`（留出档验证前不得标为已验证），并登记所有输入原图/标尺/脚本 SHA-256。
3. **输出目录**：`E:\MCS_QT_Data\analysis\observation_pair_50p51_20261205\`（含 `summary.json`、`observation_droplets.csv`、`report.md`、`overlays/`）。

---

## 任务 2：梳理历史“生成区束流/射流/连续长丝”图库与相图台账，并压力测试视觉拒识（直击 Fig. 1b & Fig. 3c）

### 冻结实现规格
1. **新建历史流态与双边悬崖梳理工具 `tools/catalog_generation_regimes.py`**：
   - 严格核对换泵后来源与 `AGENTS.md` 芯片分组约定，扫描并汇总下列已确认换泵后目录中的生成区代表原图与工况元数据：
     - `E:\MCS_QT_Data\experiments\regime_scan_20261008\`（`B1–B7`，`50/70/90/100/20`）
     - `E:\MCS_QT_Data\experiments\flow_scan_20261102_preparation\`、`flow_scan_20261105_preparation\`（含 `G3_S80`、`G3_S90`、`S100`）
     - `E:\MCS_QT_Data\experiments\unknown_chip_20261112_1794465269865741400\`（含 `30–110/20`）
     - `E:\MCS_QT_Data\experiments\new_chip_20261113_online_60_70_80\` & `new_chip_20261113_online_90\`（含 `60–90/20`）
     - `E:\MCS_QT_Data\analysis\water_topology_20261118_v1\user_review_01\user_semantic_annotations.json`（19 帧用户口述复核的连续未断长丝与深度射流）
     - `E:\MCS_QT_Data\experiments\private_chip_20261119_01\` 补液后连续长丝原图
     - `E:\MCS_QT_Data\experiments\chapter3_generation_location_20261204_184820\` 确认空气段（`air_phase_review_30_original.json`）与正常成滴档
   - 每条记录保留：`chip_group`、换泵后依据、实读 `Q1/Q2`、流量比 $\phi = Q_1/Q_2$、总流量 $Q_{\text{tot}}$、已知人工/文档流态标签（不得凭模型空输出自动命名为射流或遮挡）、原图路径与 `source_sha256`；
   - 输出 `regime_catalog.json`、`regime_summary.md`（按低 $\phi$ 长丝 / 稳定滴落 / 深度射流 / 高 $\phi$ 失稳 / 空气气泡分类统计，并显式列出 Fig. 1b 相图还缺哪些空白工况）与高清拼版审查图 `regime_contact_sheet.png`。
2. **真实负样本 / 束流 / 空气泡视觉压力测试**：
   - 从上述已确认流态中固定一个可审计的压力测试集（至少包含：① 11-18 用户确认的 5 帧纯连续未断长丝 + 3 帧深度射流；② 11-19 补液后连续长丝帧；③ 11-05 `R023 90/20` 无完整滴及 `S100` 片段；④ 12-04 确认空气段 `capture_40_30_50_restart02` `Q1=30` 均匀抽样 30 帧）；
   - 分别用 **旧默认链路（`online_default_mpc_20261115_v15`）** 与 **路线一候选链路（微调 CNN + 物理拓扑守卫 + 训练版 DINO 灰区头 + Kymograph）** 跑实际推理；
   - 分子类报告：**假阳性提交帧数（污染率）、物理门控拦截数、DINO 拦截数、以及空气泡是否仍被误当液滴**；若空气泡仍有漏网，在报告中定量给出空气泡 vs 完整滴的光学特征差异（如边界暗带强度/中心透射比/灰度分位），提出无过拟合风险的改进建议（本轮不靠针对单帧硬编码刷分）。
3. **输出目录**：`E:\MCS_QT_Data\analysis\regime_catalog_and_stress_20261205\`。

---

## 任务 3：12-04 两片“零训练泄漏”全新芯片视觉诊断、路线一收口评估与 `isotropic` 缩水查因（直击识别算法完善度与 Fig. 3c）

### 冻结实现规格
1. **12-04 两片未见新芯片路线一对决回放（零训练泄漏）**：
   - 目标数据：`E:\MCS_QT_Data\experiments\chapter3_generation_location_20261204_184820\`（Chip A）与 `E:\MCS_QT_Data\experiments\new_chip_generation_private_20261204_204013\`（Chip B），首先用哈希审计确认两片全部原图与所有历史模型（YOLO / CNN / 端点 MLP / DINO 头）训练及选择集 **零交集**；
   - 先对两片各档运行 `precheck_wall_centering()` 核验几何居中状态（偏心段单独记账，不静默纠偏）；
   - 在两片 `30/40/50/60/70` 末段 30 选审帧上对比：**旧默认包（`online_default_mpc_20261115_v15`）** vs **路线一候选（12-02 微调 CNN + 物理拓扑守卫 + 训练版 DINO 灰区头）**；
   - **重点解剖 12-04 失败根因**：逐帧拆解 Chip B `30/20`（旧模型 29/30 未决）与 `40/20`（旧模型 12/30 未决）分别卡在 YOLO 置信度、CNN 相位支持还是旧 DINO `extent` 门槛；检验路线一能否在**不放进长丝/裁边/空气污染**的前提下显著恢复有效覆盖；导出逐档覆盖率对照表与代表帧双臂叠框对比图（`overlay_compare_*.png`）；
   - **生成前瞻盲标准备包（对齐 [chapter2_three_chip_acceptance_20261202.md](chapter2_three_chip_acceptance_20261202.md)）**：为 Chip A、Chip B 各生成 30 帧标准化盲标模板清单（10 常规 + 10 低对比 + 10 难例，含源图路径、SHA-256、扶正视图及空白待标字段），**严禁把模型预测写入盲标真值**。
2. **查明 `isotropic_percentile_1_99` 缩水 >10% 增多的根因**：
   - 分析 `E:\MCS_QT_Data\analysis\yolo_scaling_20261205\frames.json` 中全部 33 个缩水 >10% 的匹配液滴，对照原模式 `percentile_1_99` 逐项验证：
     - 坐标正反映射误差（必须 `< 1e-4 px`）；
     - 缩水是发生在 YOLO 原始框、还是发生在后端 CNN/端点阶段（按 `span_px` 分桶统计轴向偏差与缩水来源）；
   - 在报告中给出明确结论：换其他通道宽度时是否推荐启用 `isotropic_percentile_1_99`，以及是否需要配套端点校准或轻微阈值调整。
3. **路线一可选加载契约核查（不动 `default.json`）**：
   - 核对 `backend/vision/route1_recognition.py` 与现有权重路径，提供清晰只读的路线一候选包清单（记录每个组件权重路径与 SHA-256），确认单帧/批量推理和观察器接口可零报错加载；不修改 `E:\MCS_QT_Data\recognition\default.json`。
4. **输出目录**：`E:\MCS_QT_Data\analysis\vision_1204_route1_audit_20261205\`。

---

## 任务 4：修复 Fig. 2d 学习曲线目标阶段质量先验脱钩缺陷、扩充 12-04 干净档位与版本化回流门禁预演（直击 Fig. 2d & Fig. 4c）

### 审核发现的必须修复缺陷
- 在 [tools/benchmark_library_size_curve.py](file:///e:/MCS_QT/tools/benchmark_library_size_curve.py#L110) 第 110 行，目标执行阶段 `select_decoupled_target_index(...)` 将 `quality` 硬编码为 `np.full(len(COMMON_GRID), 0.5)`，导致母库学到的可测性质量先验在选目标阶段完全未生效！同时仅报告 5 档粗网格 `±2%` 二值命中导致 `N=0..6` 呈平线。

### 冻结实现规格
1. **升级母库规模学习曲线基准（保留原 `library_size_curve_20261205` 目录不动）**：
   - 修复目标执行阶段接入母库学习到的 `quality` 先验（沿用 `decoupled_quality_mpc.py` 的可行性门限 `floor_gate = 0.45`，当 `N=0` 无历史先验时退回中性 `0.5`）；
   - 同时在两个网格与多预算下运行固定外层留出评估：
     - **A. 原 5 档常规网格（`30–70/20`，预算 `B = 1, 2, 3`）**；
     - **B. 宽网格（`30–110/20`，预算 `B = 2, 3`）**；
   - 增报更能反映真实物理收益的连续与风险指标（全部保留完整分母与芯片级配对 bootstrap 95% CI）：
     - ① `exploration_failure_rate`（探索阶段踩进不可测/低覆盖/失稳档的比例）；
     - ② `predicted_relative_lw_mae` 与 `median_abs_rel_err`（附明确可评分分母，不隐藏缺测）；
     - ③ `hit`、`joint_hit`、达标平均估算耗油量（`µL`）与**逐组最差芯片组表现**；
   - **双队列对照**：先在原 12 组 `cohort.json`（7 donor）上运行以与旧版公平对比；再审核并构造独立扩展队列 `expanded_cohort_20261205.json`（纳入 12-04 两片排除空气与偏心后的干净扫描档，并查明 `private_chip_20261120_170615` 未设为 donor 的原因与资格），输出扩库后学习曲线，仍如实标注 `physical_diameter_validated = false`。
2. **实现并单元测试版本化原始证据回流门禁（`G_k → G_{k+1}`）**：
   - 在 `backend/pid_control/model_library/` 下新增轻量、高内聚模块（如 `versioned_feedback.py`），严格落实总纲规则：
     - **仅接收带 `chip_id`、原图/会话 `source_sha256`、`metrology_version` 与质量分类（合格响应 / 确认失稳风险 / 测量未决）的原始洁净证据，显式拒绝拟合后的特化模型参数对象**；
     - 新代母库 `G_{k+1}` 晋升时按芯片等权聚合，并在冻结外层留出测试集上运行**逐组最差芯片回归门禁**（出现最差组退化超容限时自动拒绝晋升，保留 `parent_version = G_k` 可一键回滚）；
   - 在原/扩展归档队列上做一次离线 `G_0 → G_1` 回流门禁预演，写入 `versioned_feedback_replay.json`。
3. **输出目录**：`E:\MCS_QT_Data\analysis\library_size_curve_v2_20261205\`。

---

## 任务 5：打通 Fig. 3 唯一变量开关（`prior_mode = library | none`）并完成 12-04 真实录制帧零硬件全流程干跑（锁死下一次真机准备）

### 冻结实现规格（零硬件、不改变现有生产控制授权）
1. **统一 Fig. 3 归因对照控制器契约与域外目标拒接**：
   - 检查并扩展 [backend/campaign/decoupled_controller.py](file:///e:/MCS_QT/backend/campaign/decoupled_controller.py)（保持所有既有测试与行为兼容）：
     - 显式支持**权限边界与域外目标安全拒接**：当设定目标超出本片已证实可达带与安全支持域（且无可行的有界路径支撑）时，显式返回保持动作并记录 `out_of_domain_rejected` 审计事件（不盲目撞崖）；
     - 确认三处流量约束 `Q1 > Q2` 且 `Q1 - Q2 >= 0.2 µL/min` 与 `volume_correction_factor` 透传完整记录在决策跟踪中；
2. **新建零硬件归因干跑脚本 `tools/run_fig3_attribution_dryrun.py`（不改动 `run_chapter3_live_arm.py` 现有生产护栏）**：
   - 提供清晰的唯一变量开关 `--prior-mode library | none`（两组强制锁定完全相同的 `DecoupledQualityMPCController` 参数、同一视觉链路哈希、同一计量版本与同一 6 窗达标门槛；唯一差异是是否传入母库 `prior_quality` 与 `donor_reference`）；
   - 使用 12-04 真实录制 PNG 帧序列（如 `fixed_flow_generation_20261204_183437` 或 `chapter3_generation_location_20261204_184820`）驱动 `LiveBenchGateway`，跑通 5 项场景并全部产出原子哈希审计包（`manifest.json`）：
     1. `prior_mode = library` 闭环演练；
     2. `prior_mode = none` 同起点同目标配对闭环演练（输出 Fig. 3b 同口径耗油账本：探索/切换/保持/失败分项耗油、尝试数、停启数、纠偏数）；
     3. **保持期注入连续 20 s 光学遮挡窗**（验证静默保持 0 误调泵、遮挡解除后恢复有效观测）；
     4. **域外目标拒接场景**（验证安全拒接、0 调泵事务）；
     5. **管壁偏心阻断场景**（验证 `geometry_offset_unresolved` 拦截不喂脏数据）。
3. **输出目录**：`E:\MCS_QT_Data\analysis\fig3_attribution_dryrun_20261205\`。

---

## 交付、测试与独立验收标准

### Codex 必须执行的回归测试
全部完成后，必须使用项目虚拟环境运行专项与受影响回归测试（离屏 Qt），并在汇报中附真实通过数与命令输出：

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider `
  tests/test_offline_compatibility_20261205.py tests/test_sjr1_upgrades.py `
  tests/test_campaign_kernel.py tests/test_chapter3_local_mpc.py `
  tests/test_yolo_recognition.py tests/test_chapter2_acceptance.py `
  <新增测试文件>
```

### Antigravity / Gemini 独立验收清单一览（Codex 汇报后逐条核审）
1. **任务 1 验收**：亲眼抽查 `overlay_obs_*.png` 与 `overlay_gen_*.png`，核实无通道外杂物混入、无截断半圆混入、真实标尺为 `1.624667 µm/px`、$c$ 公式与误差传播无重复乘除、`single_flow_pilot_only=true`；
2. **任务 2 验收**：亲眼检查 `regime_contact_sheet.png` 核实束流/长丝/空气分类真实准确、无换泵前数据混入，检查路线一与旧包在负样本与空气泡上的实测拦截率分母；
3. **任务 3 验收**：核实 12-04 两片训练零交集哈希审计、抽查 `overlay_compare_*.png` 核实 `30/20` 恢复是否无假阳性污染、审阅 `isotropic_percentile_1_99` 缩水查因的坐标精度与根因证据、核实 `default.json` 未被改动；
4. **任务 4 验收**：核实 `benchmark_library_size_curve` 目标阶段已真实接入母库 `quality`、原队列与扩展队列分母透明、连续指标与最差片均如实呈现（无挑好报喜）、`G_k → G_{k+1}` 回归门禁阻断与回滚单测有效；
5. **任务 5 验收**：核实 `library` vs `none` 除母库先验外其余参数/视觉/计量完全锁定一致、20 s 遮挡 0 误调泵、域外目标 0 调泵拒接、三处 `Q1 - Q2 >= 0.2` 核验、原子 `manifest.json` 哈希齐全且零硬件操作。

---

### 一键派发给 Codex 执行的主命令（待用户确认后运行）

```powershell
$codex = (Get-Command codex -ErrorAction Stop).Source
& $codex exec -C "E:\MCS_QT" --sandbox workspace-write "请严格按照 docs/codex_task_offline_sprint_20261205.md 中的五项冻结规格、安全与计量红线及验收标准逐项实现、执行离线分析并补充单元测试；全程零硬件操作，不覆写 E:\MCS_QT_Data\recognition\default.json 或任何已有分析目录；完成后按五项任务逐一汇报关键量化结果、发现的问题、改动文件清单、输出路径、哈希摘要及实测 pytest 结果，等待架构师独立验收。"
```
