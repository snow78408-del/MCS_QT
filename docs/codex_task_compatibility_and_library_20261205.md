# Codex 开发任务指令书：管壁防 0 覆盖、跨宽度视觉缩放、计量契约与母库学习曲线预演

- **日期**：2026 年 12 月 5 日（结合 Gemini 架构设计与 Codex 独立审评冻结规格）
- **协作分工**：架构与规格设计（Antigravity/Gemini）→ 编码实现与离线回归验证（Codex CLI）
- **安全与运行硬红线**：
  1. 全程使用项目虚拟环境 `.venv/Scripts/python.exe`；
  2. **零硬件操作**（不连接真实相机、串口或泵，不修改桌面默认前端入口与生产控制器授权状态）；
  3. 严禁覆盖已有实验或分析输出目录，所有新分析产物写入新建独立目录；
  4. 保持 `from __future__ import annotations`、清晰类型标注，并在修改后运行完整受影响回归测试。

---

## 任务 1：管壁画偏检测、告警与可控居中校偏（根治 2026-12-04 0 覆盖事故）

### 背景证据
2026-12-04 21:03 与 21:14 实机闭环中，芯片正常产出 4 个清晰独立液滴，但因 `registered_geometry.json` 参考管壁相对实际通道暗壁偏下约 `3–4 px`，导致 YOLO 置信度由 `0.75+` 断崖跌至 `0.069 / 0.000`（连续 17–20 窗覆盖率为 0）。此外，`backend/vision/rectified_measurement.py:453` 现有默认中线偏移阈值是 `6 px`，未能拦截 `~4 px` 的致命偏心。

### 冻结实现规格
1. **复用并收紧既有管壁诊断模块**：
   - 核对并复用 [backend/vision/rectified_measurement.py](file:///e:/MCS_QT/backend/vision/rectified_measurement.py) 与 [backend/pid_control/model_library/geometry_recovery.py](file:///e:/MCS_QT/backend/pid_control/model_library/geometry_recovery.py)（注意解除 `geometry_recovery.py:29` 写死的 `18 <= geometry[2] <= 80` 宽度限制，改由 `expected_span_px_range_for_geometry` 或调用方显式边界参数化以兼容不同宽度芯片）。
2. **新增首帧/短时多帧管壁偏心预检器**（默认只告警，**绝不静默覆盖人工原始壁线**）：
   - 利用多帧中值图（滤除运动液滴，只保留静止通道壁）在多个轴向位置联合估计上下暗壁纵剖面；
   - 必须校验**双壁同向平移、通道跨度与倾角一致**，排除强反光、固定污点与液丝边缘干扰；
   - 同时输出：**源图像素偏移 `dy_px`、相对通道跨度偏移 `dy_fraction = dy_px / span_px`、置信度、建议校正墙线 `suggested_walls`**，以及严格门禁阈值（例如 `|dy_px| >= 2.0 px` 或 `|dy_fraction| >= 0.07` 即触发偏心告警，替代过宽的 `6 px`）。
3. **显式可控纠偏与安全阻断**：
   - 默认模式：`warn_and_block`——检测到高风险偏心且未获显式自动居中授权时，标记几何状态为 `geometry_offset_unresolved`，**阻断无效数据进入尺寸反馈与母库入库**，按既有失测安全路径保持静默；
   - 仅当调用方显式开启 `auto_center=True`、且满足高置信、受限平移（如 `|dy_px| <= max_auto_shift_px`）与复核一致时，才应用 `suggested_walls` 并完整保留 `original_walls` 与偏移审计日志。
4. **验收测试（不以单看 YOLO 分数上升为准）**：
   - 编写回归测试覆盖：2026-12-04 故障样本/等价合成偏心帧、正确居中墙线（确认不被误改）、强反光/伪壁干扰样本（确认拒绝乱移）、跨宽度通道样本；
   - 如有本地 `21:03` / `21:14` 归档样本离线核验，同步检查全链路（含未断长丝不漏入、端点不退化）。

---

## 任务 2：YOLO 跨通道宽度等比缩放模式（离线双候选比较）

### 背景证据
[backend/vision/yolo_recognition.py](file:///e:/MCS_QT/backend/vision/yolo_recognition.py#L25-L65) 的默认 `percentile_1_99` 模式只把图像高度 resize 到 `128 px` 而保持原始宽度 `gray.shape[1]` 不变，换 `30 µm` 或 `80/100 µm` 不同宽度芯片时会导致液滴长宽比发生 ~2× 畸变；而现有 `channel_model_view` 会执行逐行减中位数与 `2–98` 拉伸，偏离原 YOLO 权重训练灰度分布。

### 冻结实现规格
1. **保持线上默认 `percentile_1_99` 不变**，在 `YOLO_PREPROCESS_MODES` 与 `axial_yolo_input()` 中新增两种显式离线候选模式供公平比较：
   - **`isotropic_percentile_1_99`（适配旧权重习惯）**：先用 [recognition_preprocess.py](file:///e:/MCS_QT/backend/vision/recognition_preprocess.py#L16) `model_view(gray, dict(channel_span_px=31, row_center=False))` 对原灰度等比归一化到统一通道跨度（记录真实矩阵比例 `x_scale = float(matrix[0, 0])`，**不用名义 `31/span` 代替取整后的真实比例**），做严格冻结的 `1–99` 分位灰度拉伸后纵向 resize 到 `128 px`，返回精确 `(bgr_image, x_scale)`；
   - **`isotropic_padded_1_99`（保形等比 + 填充候选）**：等比缩放到固定高度或等比缩放加边界填充，记录精确仿射/缩放参数与坐标偏移回映射。
2. **坐标闭环与训练导出一致性核查**：
   - 检查 `yolo_recognition.py`、`recognition_training.py` 中所有将 YOLO 框映回原图坐标的位置，确保 `x_scale` 与任何平移偏移严格闭环（误差 `< 1e-4 px`）；若未来用于训练导出，框标签走同一变换契约。
3. **离线评估验收（严守 `AGENTS.md` 优先级：准确率 → 漏检 → 速度）**：
   - 编写坐标闭环与多宽度合成/真实原图单元测试；
   - 在已有跨芯片归档原图上离线对比 `percentile_1_99`、`isotropic_percentile_1_99` 与 `isotropic_padded_1_99`，按芯片汇报误检、相位完整性、左右端点误差 P95、漏检率与耗时，不默认宣称“零重训必然有效”。

---

## 任务 3：计量契约统一接入体积修正系数 $c$、无量纲 $\phi$ 优先跨尺度投影与上线防呆修复

### 冻结实现规格
1. **全链路统一复用 [plug_geometry.py](file:///e:/MCS_QT/backend/vision/plug_geometry.py#L129) 接入体积修正系数 $c$**：
   - 检查并同步以下三处，确保反馈观测、锚点、漂移重锚、目标带与预测日志共用同一几何与计量版本（严防重复乘 $c$）：
     - [backend/campaign/decoupled_controller.py](file:///e:/MCS_QT/backend/campaign/decoupled_controller.py#L40-L66)：`diameter_um_to_log_ratio` 与 `log_ratio_to_diameter_um` 改为复用 `plug_geometry.py` 正反换算并接入 `volume_correction_factor: float = 1.0`（强校验有限且 `> 0`），控制器元数据记录该系数与计量版本；
     - [backend/campaign/live_gateway.py](file:///e:/MCS_QT/backend/campaign/live_gateway.py#L345)：核对条件直径换算，显式透传 `volume_correction_factor`（默认 `1.0` 保持向后兼容）并记录至观测/审计元数据。
2. **跨尺度迁移的 $\log\phi$ 优先投影与支持域护栏**（[decoupled_quality_mpc.py](file:///e:/MCS_QT/backend/pid_control/model_library/decoupled_quality_mpc.py)）：
   - 将 $\log\phi = \ln(Q_1 / Q_2)$ 作为跨通道宽度稳态形状的**优先投影轴**，同时保留 $Q_{\text{tot}}$（或等效毛细数 $Ca$ 代理）与几何尺度作为**支持域检查**；
   - 修正当前 `_evaluate_donor_shape_scale_invariant` 中“全网格有两个有限点即可通过”却可能漏掉锚点、或把任意二维 donor 误投到固定 `Q2` 支路的缺陷：必须明确验证锚点本身与当前支路支持域兼容，缺乏支持证据时安全退回本片物理趋势先验，不放宽支持域。
3. **修复两处高危上线防呆 bug**（[decoupled_controller.py](file:///e:/MCS_QT/backend/campaign/decoupled_controller.py#L97-L156)）：
   - **缺测 `baseline_um` 不得用目标值冒充锚点**：当 `context` 缺失有效 `baseline_um` 时，必须报错或显式进入等待/未就绪状态，严禁 `context.get("baseline_um", self._target_um)` 把目标冒充当前实测直径；
   - **缺失 `prior_quality` 不得默认全 `1.0` 当作完全安全**：当未提供显式质量先验时，区分“中性/未知先验”与“已验证高可测性”，避免误把未知高风险流态档当成 100% 安全点；
   - 同步确认所有请求、编码、回读路径均严守 `Q1 > Q2` 且 `Q1 - Q2 >= 0.2 µL/min`，选点同时校验目标可达概率与有界可行路径。
4. **顺手核查实机入口臂标识冲突**：
   - 检查 `tools/run_chapter3_live_arm.py`（解决 2026-12-04 21:03 `adaptive_mpc` 目录写出 `arm=pi` 的标识混淆，以及为后续 `DecoupledQualityMPCController` 实机验证预留干净、不混用的明确臂标识与入口契约，**不改变现有生产控制授权状态**）。

---

## 任务 4：母库规模学习曲线离线预演脚本（Library-Size Learning Curve）

### 冻结实现规格（严格遵守统计严谨性，不预设单调、不虚称 Scaling Law）
1. **数据源与分母诚实标注**：
   - 读取 `E:\MCS_QT_Data\analysis\quality_calibration_20261128_v1\cohort.json`（核实共 12 个任务组、7 个 donor-eligible、60 次归档尝试、41 个 usable，全库 `physical_diameter_validated=false`）；
   - 尺寸口径严格限定为归档支持的**轴向 `L/W`（及明确标注为未物理验收的条件口径）**，绝不宣称 `N=15+` 物理球径进化律。
2. **复用 `tools/benchmark_sjr1_decoupled_mpc.py` 评估口径新建预演脚本**（如 `tools/benchmark_library_size_curve.py`）：
   - **固定外层整片/整日留出测试集**：所有母库规模 $N = 0, 1, 2, \dots, N_{\max}$ 使用**完全相同的测试片、目标、探索预算、规则与分母**（若外层测试片属于 7 个 donor 之一，则该折兼容候选上限至多为 `6`；独立测试片至多 `7`）；
   - 同时输出两条互补曲线：① 固定种子的**嵌套随机 donor 子集**（如 20–50 次重复，报告中位数与芯片级配对区间）；② **按真实实验时间顺序逐步入库**的时序扩库回放；
   - 保留全部低覆盖、未决、未采档与中断在分母中（未采档不当命中），输出逐片明细、最差芯片组、覆盖率、来源与代码/数据 SHA-256 哈希；
   - 输出写入 `E:\MCS_QT_Data\analysis\library_size_curve_20261205\`（目录存在则报错拒绝覆盖）。

---

## 交付与测试验收命令

全部完成后，必须使用项目虚拟环境运行专项与完整回归测试，并向用户汇报逐项改动、测试通过数及实测曲线摘要（含回落或最差片情况）：

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider `
  tests/test_sjr1_upgrades.py tests/test_campaign_kernel.py `
  tests/test_yolo_recognition.py tests/test_chapter2_acceptance.py
```

### 一键派发给 Codex 执行的主命令（待用户确认后运行）

```powershell
$codex = (Get-Command codex -ErrorAction Stop).Source
& $codex exec -C "E:\MCS_QT" --sandbox workspace-write "请严格按照 docs/codex_task_compatibility_and_library_20261205.md 中的四项冻结规格、安全红线和验收标准逐项实现并完成测试验证，零硬件操作，不覆盖已有数据目录。"
```
