# Codex 第 3 批精准热修与物理计量升级指令书：管壁斜照明修复、运动拖影物理拆解、摊薄耗油曲线与空气泡跨片诊断

- **日期**：2026 年 12 月 5 日（基于第 2 批独立验收揪出的 P0 阻塞 Bug 与用户确认的 `50×50 µm` / `430×430 µm` 物理几何制定）
- **协作分工**：架构设计、规格冻结与独立验收（Antigravity / Gemini）→ 编码、离线分析与结构化汇报（Codex CLI）
- **核心物理前提（用户于 2026-12-05 14:35 明确确认）**：
  - 生成区直段全部为 **`50 × 50 µm`**，观察区全部为 **`430 × 430 µm`**（`58.4 µm ≪ 430 µm`，观察区为无挤压自由球）；
  - 12-04 相机实测标准微米尺尺度 **`1.6246665 ± 0.002859 µm/px`**，曝光时间 **`80.0 µs`**。
- **安全与运行硬红线**：
  1. 全程使用项目虚拟环境 `.venv/Scripts/python.exe`；
  2. **零硬件操作**；绝不修改 `E:\MCS_QT_Data\recognition\default.json` 与线上生产控制器授权状态；
  3. **绝不覆盖任何已有分析输出目录**，全部写入本文指定新目录；
  4. 保持 `from __future__ import annotations`、清晰类型标注，全部完成后运行专项与完整受影响回归测试。

---

## 任务 1（P0 上真机前必修）：修复 `precheck_wall_centering()` 斜照明壁线误杀，同时保持 21:03/21:14 故障 100% 拦截

### 独立验收查明的源码根因
1. [backend/vision/rectified_measurement.py](file:///e:/MCS_QT/backend/vision/rectified_measurement.py#L513-L522) 中 `darkness = np.minimum(profile[:-16], profile[16:]) - profile[8:-8]` 要求上下两壁**都必须是双侧亮、中间暗且谷深 ≥7 DN 的对称暗谷**。
2. 实测 12-04 真实纵剖面显示：斜照明明场下，Chip A 暗谷深仅 `5–6 DN`，而 Chip B 上壁是纯“外亮内暗”负阶跃边（根本无暗谷）、下壁是纯“内暗外亮”正阶跃边；但**全部 12-04 正常与故障帧都共同拥有清晰、稳定的双壁梯度极性特征**：
   - 上壁（外→内）：强负梯度峰值；下壁（内→外）：强正梯度峰值；
   - 12-04 正常 Chip A/B 双壁梯度峰值在 `dy ≈ +0.5 ~ +1.5 px`（完全居中）；
   - 12-04 真实故障 `21:03` 双壁梯度峰值在 `dy ≈ -3 ~ -5 px`（中位 `-4.0 px`），`21:14` 在 `dy ≈ -5 ~ -6 px`（中位 `-5.5 px`）。
3. 此外，原第 538–551 行在 `estimate()` 返回 `None` 时，仅当 `coarse` 检测到超限偏心才返回偏心告警；即使 `coarse` 确认完全居中，也落入第 551 行一刀切返回 `wall_evidence_unresolved`（`feedback_allowed=False`），导致正常芯片 100% 锁死。

### 冻结实现规格
1. **升级 `precheck_wall_centering()` 双模式刚性双壁定位**（[backend/vision/rectified_measurement.py](file:///e:/MCS_QT/backend/vision/rectified_measurement.py)）：
   - 保留既有**模式 A（对称暗谷）**，并新增**模式 B（斜照明内外边界梯度极性对：上壁负梯度 peak + 下壁正梯度 peak）**，两种模式共享同样严格的刚性双壁一致性校验：
     - 沿 7 个轴向分段分别定位上/下壁偏移，要求至少 `5/7` 分段双壁同时有效、跨度一致（`|upper - lower| <= min(1.25, 0.10 * span)`）、沿程平稳（`ptp <= 1.5`）、单峰显著性防伪壁（竞争峰抑制）、且偏移在搜索半径内；
     - 在返回字典中显式记录 `wall_evidence_mode`（如 `"dark_trough_pair"` 或 `"signed_edge_polarity_pair"`），便于审计；
   - **绝不放宽风险门禁与自动居中护栏**：
     - `|dy_px| >= 2.0 px` 或 `|dy_fraction| >= 0.07` 仍严格判 `geometry_offset_unresolved`（默认 `warn_and_block` 阻断反馈）；
     - 仅当 `auto_center=True` 且满足 `|dy_px| <= max_auto_shift_px`、高置信 `>= 6/7` 且交错帧双子集复核一致时，才允许 `auto_centered`；
     - `coarse`（`verify_reused_walls`）依然保持 warn-only 拦截高风险偏心，**绝不用 `coarse` 放行未通过刚性局部证据校验的模糊/伪壁图**。
2. **双侧真实数据复核与人工审图产物**：
   - 在以下全部真实数据上运行更新后的 `precheck_wall_centering()`：
     1. 12-04 真实故障：`21:03`（`adaptive_mpc`）与 `21:14`（`pi`）——**必须 100% 阻断**（默认 `feedback_allowed=False`），并记录刚性检出的 `dy_px`、`confidence` 与 `wall_evidence_mode`；
     2. 12-04 正常采集：`fixed_flow_generation_20261204_183437`、Chip A（`40/50/60/70/30_retest`）、Chip B（`30/40/50/60/70`）——如实汇报每档的 `status`、`dy_px`、`feedback_allowed`、`wall_evidence_mode`；**若某一档确实存在 ≥2.0 px 真实偏心，必须诚实阻断，绝不为了放行而放宽门限**；
     3. 历史旧片抽检（至少涵盖 `20261127` 三片、`20261119_01`、`20261105` 各代表档），确认不误杀既有正常居中片；
   - 导出至少 `6` 张壁线叠图（`overlay_wall_*.png`，同时画出 `original_walls`、局部检测出的实际壁线与 `dy_px` 标注），供架构师肉眼核验。
3. **输出目录**：`E:\MCS_QT_Data\analysis\wall_centering_hotfix_20261205\`（含 `summary.json`、`report.md`、`overlays/`、`manifest.json`）。

---

## 任务 2（重大物理机制离线定量验证）：高速生成区 `80 µs` 曝光运动拖影拆解与油膜系数分离

### 物理机制背景（来自任务 1 实测 + 连续性方程推演）
- 在 `50 × 50 µm` 通道、`50.51/20 µL/min` 下，总流量 $Q_{\text{tot}} = 70.51\text{ µL/min}$ 对应的通道平均流速为 $\bar{v} = \frac{Q_1 + Q_2}{W H} \approx 470.1\text{ mm/s} = 0.470\text{ µm/µs}$；
- 在相机实测曝光时间 $t_{\text{exp}} = 80.0\text{ µs}$ 内，高速液滴沿轴向移动 $\bar{v} \cdot t_{\text{exp}} \approx 37.6\text{ µm}$（考虑滑移速度 $v_d > \bar{v}$ 后约 `40–45 µm`），直接叠加在生成区柱塞的表观投影长度 $L_{\text{app}}$ 上：
  $$L_{\text{true}} = L_{\text{app}} - \kappa \cdot \frac{Q_1 + Q_2}{W H} \cdot t_{\text{exp}}, \qquad V = c_{\text{film}} \cdot A_e \left(L_{\text{true}} - \frac{W}{3}\right)$$
- 这从第一性原理同时解释了两个谜团：① 为何 `50.51/20` 未修正柱塞算出的 `75.1 µm`（`221.6 pL`）远大于 `430 × 430 µm` 观察区实测自由球 `58.4 µm`（`104.3 pL`）；② 为何 `30/20 → 70/20`（$Q_{\text{tot}}$ 由 `50` 增至 `90 µL/min`）表观直径看似只缩窄 ~4–5 µm（高流量增大拖影掩盖了大部分真实液滴缩小）。

### 冻结实现规格
1. **向后兼容的去运动拖影计量公式**（[backend/vision/plug_geometry.py](file:///e:/MCS_QT/backend/vision/plug_geometry.py)）：
   - 新增纯函数 `motion_blur_length_um(total_flow_ul_min, channel_width_um, channel_height_um, exposure_time_s, velocity_factor=1.0)` 与 `motion_blur_compensated_plug_length_um(...)`（显式校验非负且补偿后长度严格大于 `W/3`，否则抛出 `ValueError`）；
   - **默认既有函数行为与调用零改动**（等价 `exposure_time_s=0.0`），确保所有旧测试与口径向后兼容。
2. **新建离线物理验证脚本 `tools/analyze_motion_blur_metrology.py`**：
   - **① `50.51/20` 单档质量守恒与滑移速度定量拆解**：
     - 在 `fixed_flow_generation_20261204_183437` 末段 60 帧上，直接从生成区同帧相邻独立液滴中心距实测液滴节距 `pitch_px` / `pitch_um`（至少统计 ≥100 对相邻滴，附叠图与中位数/IQR）；
     - 结合观察区实测自由球体积 $V_{\text{obs,free}} = 104.31\text{ pL}$ 与标称 `Q2 = 20.0 µL/min`，用质量守恒推算：
       - 推算生成频率 $f_{\text{est}} = Q_2 / V_{\text{obs,free}}$；
       - 推算液滴速度 $v_{d,\text{est}} = f_{\text{est}} \cdot \text{pitch}_{\text{um}}$ 及滑移比 $\kappa_{\text{est}} = v_{d,\text{est}} / \bar{v}$；
       - 对比扣拖影前（$\kappa=0$：$c \approx 0.47$）与扣拖影后（分别报告 $\kappa = 1.0$ 理想平均流速与 $\kappa = \kappa_{\text{est}}$ 连续性估计滑移比）的真实瞬时柱塞长 $L_{\text{true}}$ 和真实油膜截面积系数 $c_{\text{film}}$！
   - **② `30/20 → 70/20` 跨流量拖影掩盖效应定量敏感性分析**：
     - 读取 Chip A 与 Chip B 的 `30/40/50/60/70`（`t_exp = 80 µs`，排除空气段）表观轴长，分别计算未扣拖影直径、扣拖影（$\kappa=1.0$ 与 $\kappa=\kappa_{\text{est}}$，配合对应 $c_{\text{film}}$）的推算物理直径跨度与斜率对比；
     - 明确在输出与报告中标注：`single_flow_calibration_only = true`、`multi_flow_and_exposure_ablation_required = true`（明确列出下一次真机需补 `20 µs` vs `80 µs` 双曝光 + 3–4 档观察区配对以独立解耦 $\kappa$ 与 $c_{\text{film}}$）。
3. **输出目录**：`E:\MCS_QT_Data\analysis\motion_blur_metrology_20261205\`（含 `summary.json`、`report.md`、`pitch_overlays/`、`manifest.json`）。

---

## 任务 3：升级母库学习曲线全分母摊薄耗油指标，并用修复后的壁线门禁重验 12-04 扩库曲线

### 冻结实现规格
1. **在 [tools/benchmark_library_size_curve.py](file:///e:/MCS_QT/tools/benchmark_library_size_curve.py) 中补充全分母摊薄耗油指标**（保留已有 `hit_mean_estimated_oil_ul` 供对照）：
   - 对每个案例无论命中、失败还是删失，记录该案例实际消耗的估算油量 `total_case_estimated_oil_ul`（含探索尝试与执行切换）；
   - 新增三项全分母无生存者偏差指标（均附芯片级配对 bootstrap 95% CI 与可评分分母）：
     - `mean_total_estimated_oil_ul`：全分母单次任务平均估算耗油；
     - `amortized_oil_per_hit_ul`：全分母总估算耗油 ÷ 总普通命中数（零命中记 `null`）；
     - `amortized_oil_per_joint_hit_ul`：全分母总估算耗油 ÷ 总联合命中数（零命中记 `null`）；
2. **用任务 1 修复后的壁线门禁重新核验 12-04 Chip A / Chip B 干净扫描档准入资格**：
   - 检查排除确认空气段后，通过修复后壁线居中检验且 6/6 窗合格的 12-04 扫描档能否按统一标准入库成为新 donor（若某片因某档确实画偏 ≥2 px 或节点不足仍不满足 donor 条件，如实记录并保持原资格，绝不降低门槛硬塞）；
   - 运行完整双队列（原 12 组 vs 扩充 14 组）、两网格（常规/宽网格）、多预算（`B=1,2,3`）曲线及 `G_0 → G_1` 版本化回流预演；
3. **输出目录**：`E:\MCS_QT_Data\analysis\library_size_curve_v3_20261205\`（严禁覆盖 `library_size_curve_20261205` 或 `library_size_curve_v2_20261205`）。

---

## 任务 4：空气泡未拉伸原图光学特征跨片零误杀诊断验证（纯离线，不改动线上识别主链）

### 冻结实现规格
1. **新建离线诊断脚本 `tools/benchmark_air_bubble_guard.py`**（不修改默认识别链或路线一决策逻辑）：
   - 在**未做 `1–99%` 局部拉伸的原始灰度图**中，对已定位候选提取以下简洁、可解释的物理光学特征（全部相对同一帧同通道局部油相背景归一化以消除曝光/增益漂移）：
     - `dark_rim_contrast_dn` 与 `dark_rim_ratio`（边界暗环相对局部油相背景的暗度差与相对衰减比）；
     - `center_transmission_ratio`（候选核心亮区相对局部油相背景的透射亮度比）；
     - `rim_gradient_ratio`（边界径向梯度相对通道背景噪声/内壁对比的比值）；
   - **跨片评估池（零泄漏，按芯片分报与报最差片）**：
     - 空气泡正例：`chapter3_generation_location_20261204_184820` 确认空气段 30 帧中所有被路线一/旧链误检的候选；
     - 真实完整液滴负例（防误杀）：跨多日多片——① 12-04 Chip A & Chip B 正常成滴档（`40/50/60/70` + `30_retest`）；② 11-27 三片（含低对比 `new_02`）；③ 11-19 芯片；④ 11-05 历史诊断芯片；
   - 输出：每个单特征及简单双特征组合的跨片 ROC AUC、在 **全真实完整滴跨片误杀率 = 0% 与 ≤1%** 两个严格护栏下的空气泡拦截率、逐片误杀统计、以及特征分布散点/箱线汇总图（`air_vs_droplet_features.png`）；明确标注“当前仅有单片空气段正例，跨芯片空气泛化仍待后续新片空气记录复核”。
2. **输出目录**：`E:\MCS_QT_Data\analysis\air_bubble_guard_eval_20261205\`。

---

## 交付、测试与独立验收标准

### Codex 必须执行的回归测试
全部完成后，使用项目虚拟环境（离屏 Qt）运行定向回归与全量受影响测试，并附真实命令与实测结果：

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider `
  tests/test_offline_compatibility_20261205.py tests/test_offline_sprint_20261205.py `
  tests/test_sjr1_upgrades.py tests/test_campaign_kernel.py `
  tests/test_chapter3_local_mpc.py tests/test_yolo_recognition.py `
  tests/test_chapter2_acceptance.py <新增测试文件>
```

### Antigravity / Gemini 独立验收清单
1. **任务 1 验收**：亲眼审核 `overlay_wall_*.png`，确认 `21:03` / `21:14` 真实偏心故障 100% 阻断、12-04 真实居中正常档准确放行且无降低门限作弊、历史回归片不误杀；
2. **任务 2 验收**：亲眼审核 `pitch_overlays/` 确认节距量测准确，独立验算连续性方程、滑移比 $\kappa_{\text{est}}$、扣拖影后 $c_{\text{film}}$ 与 `30–70/20` 跨度变化，核实无破坏既有 `plug_geometry.py` 行为；
3. **任务 3 验收**：核实 `amortized_oil_per_hit_ul` / `amortized_oil_per_joint_hit_ul` 在 `N=0 → N_max` 随母库增大呈现真实的避坑省油账本，核实 12-04 扩库准入严格按门禁执行；
4. **任务 4 验收**：核实未拉伸原图特征在跨多日真滴（尤其低对比 `11-27 new_02` 和 `11-05`）上的误杀率与空气拦截率，核实线上默认与 `default.json` 零改动。

---

### 一键派发给 Codex 执行的主命令

```powershell
$codex = (Get-Command codex -ErrorAction Stop).Source
& $codex exec -C "E:\MCS_QT" --sandbox workspace-write "请严格按照 docs/codex_task_hotfix_and_blur_physics_20261205.md 中的四项冻结规格、安全与计量红线及验收标准逐项实现、执行离线分析并补充单元测试；全程零硬件操作，不覆写 E:\MCS_QT_Data\recognition\default.json 或任何已有分析目录；完成后按四项任务逐一汇报关键量化结果、发现的问题、改动文件清单、输出路径、哈希摘要及实测 pytest 结果，等待架构师独立验收。"
```
