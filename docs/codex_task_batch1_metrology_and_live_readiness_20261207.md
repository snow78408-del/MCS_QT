# Codex 执行指令书：批次一 5 档配对等效体积标定、观察区合并双峰解耦、跨片盲测与批次二真机闭环就绪

- **任务编号**：`CODEX-BATCH1-METROLOGY-LIVE-20261207`
- **制定日期**：2026 年 12 月 7 日
- **架构师 / 验收方**：Antigravity (Gemini)
- **执行方**：Codex CLI
- **上位依据**：
  - [AGENTS.md](../AGENTS.md)（最高优先级开发规范、原图复核口径与 MPC 三项准则）
  - [control_tier1_paper_and_experiment_plan_20261206.md](control_tier1_paper_and_experiment_plan_20261206.md)（控制一区顶刊蓝图与批次一/二验收标准）
  - [control_tier1_peer_review_20261206.md](control_tier1_peer_review_20261206.md)（审评 `P0-1`、`P1-3`、`P2-1` 解除条件）
  - [control_tier1_theory_and_stability_20261206.md](control_tier1_theory_and_stability_20261206.md)（控制理论模型与符号定义）

---

## 零、全局不可逾越红线（全程逐项核验）

1. **零硬件操作**：本轮任务全程离线执行（数据分析、建模验证、网关打通与录制帧回放演练），严禁连接或操控真实相机、TS 注射泵或任何串口设备。
2. **环境与 Shell 约束**：所有 Python 与 `pytest` 命令必须通过 `.venv\Scripts\python.exe` 执行，且设置 `$env:QT_QPA_PLATFORM = 'offscreen'`；Windows PowerShell 5.1 严禁使用 `&&` 或 `||`。
3. **只读保护**：
   - 严禁修改或覆写 `E:\MCS_QT_Data\recognition\default.json`（执行前后核验其 SHA-256 仍为 `64a368a77dc610f001d08ad6b6dced7dc062bc0cd6e8bcbbda6f56963bed94fc`）；
   - 严禁修改 `E:\MCS_QT_Data\experiments\*20261207*` 下的任何原始图像、日志与现场笔记；
   - 严禁覆写 `E:\MCS_QT_Data\analysis\` 下任何既有历史分析目录；本轮全部新分析产物必须写入独立新目录 `E:\MCS_QT_Data\analysis\batch1_paired_metrology_20261207\`。
4. **物理诚实与授权红线**：
   - 无参默认 `Tier1Metrology()` 的 `physical_diameter_validated` 必须继续保持 `False`；
   - 本轮拟合产出的计量参数写入独立版本化标定档案 `calibrated_metrology_v1.json`，在架构师完成原图/叠图独立复核前，档案中 `acceptance_status` 固定为 `"pending_architect_review"`、且不自动改动线上默认生产配置；
   - 如实保留并单独登记 60/70 档十字路口纤维杂质、60 档长时间无滴延迟恢复、60/70 档整体光照变暗（均值灰度由 `90.4` 降至 `55.2 DN`）、30 档初版 `observation` 98 s 中断与 `observation_180s` 补采、以及 5 档观察区液滴合并双峰现象，**严禁隐瞒异常或悄悄删改分母**。

---

## 一、已核实的 2026-12-07 批次一实采数据清单与关键先验发现（避免踩坑！）

2026-12-07 已在固定 `80.0 µs` 曝光、`gain = 0.0`、`720 × 540 Mono8`、`1.6246665 ± 0.002859 µm/px` 同倍率下采齐 5 档背靠背配对数据（流向：生成区自右向左；每完整段 `180 s / 20 Hz / 3600` 帧）：

| 档位 | 实验目录（`E:\MCS_QT_Data\experiments\`） | 实际回读 `Q1 / Q2` (µL/min) | 观察区采用目录 | 已预检核实的现场细节（必须显式处理） |
| --- | --- | :---: | --- | --- |
| **30/20** | `new_chip_30_paired_20261207_162532` | `30.030 / 20.000` | `observation_180s`（`observation` 98 s 中断仅作辅查） | 生成区稳定成滴；观察区跨度 `~428.4 µm`，显著存在单体（`~62.5 µm`）+ 二聚体合并（`~80–86 µm`）双峰 |
| **40/20** | `new_chip_40_paired_20261207_163744` | `40.000 / 20.000` | `observation` | 生成区稳定成滴；观察区单体峰 `~59 µm` + 二聚体合并峰 `~73–74 µm`（恰好 $2^{1/3} \approx 1.260\times$） |
| **50/20** | `new_chip_50_paired_20261207_164846` | `50.000 / 20.000` | `observation` | 生成区稳定成滴；观察区单体峰 `~57.5 µm`（与 12-04 独立标定片 `58.4 µm` 吻合）+ 二聚体合并峰 `~71–72 µm` |
| **60/20** | `new_chip_60_paired_20261207_170158` | `59.880 / 20.000` | `observation` | 见 `operator_notes.md`：十字路口出现纤维杂质；背景均值灰度由 `90.4` 降至 `55.2 DN`；**生成区约 `0–125 s` 为空通道无液滴，约 `125–145 s` 后恢复成滴**；观察区直到 `150–180 s` 才冲刷收敛至 `54–56 µm` 主峰 |
| **70/20** | `new_chip_70_paired_20261207_171450` | `69.930 / 20.000` | `observation` | 延续十字路口杂质与 `55.2 DN` 暗光照；生成区约 `0–55 s` 为启动空通道（且 `~120 s` 附近存在短暂中断）；观察区单体峰 `~49 µm` + 二聚体合并峰 `~61–62 µm` |

**架构师预检确认的两大核心物理事实**：
1. **观察区 $2^{1/3}$ 合并双峰陷阱**：5 档观察区均有大量液滴离开生成区直道进入喇叭口/宽观察区后发生两两合并（形成精确满足 $D_2 = 2^{1/3} D_1 \approx 1.2599 D_1$ 的二聚体大球），导致全样本 CV 高达 `10%–15%`。**严禁直接拿观察区全样本中位数对接生成区单个柱塞**（否则体积高估 25%–55%），必须采用物理约束的 $n^{1/3}$ 混合模型解耦单体基峰 $D_1$ 并透明并列报告两套口径。
2. **80 µs 运动拖影掩盖效应实锤**：生成区表观轴长在 `30 → 70/20` 几乎横盘（`~104.8 → 99.9 µm`），而观察区单体球径从 `~62.5 µm` 单调降至 `~49.0 µm`（体积跨度 `> 2×`）；按物理公式扣除 `80 µs` 运动拖影位移后，五档与 12-04 独立标定片立刻实现高度物理闭合。

---

## 二、4 阶段精准执行任务规格

### Phase 1：5 档生成区全时程审计、逐档独立壁线核验、双识别链轴长与节距实测

新建可复现分析脚本 `tools/analyze_batch1_paired_metrology.py`（可拆分清晰子模块，严禁超长难维护单函数），执行以下生成区审计：

1. **全时程流态与稳态成滴子区间审计（全 180 s，绝不盲套 `60–180 s`）**：
   - 对 5 档 `generation` 全 3600 帧按 `2–5 s` 滑窗统计通道动态活动度与成滴帧率，自动检测并记录每档的启动无滴段、瞬时中断段与稳定成滴起止时间；
   - 为每档输出全时程活动度曲线数据与明确审定的稳态取样窗口（例如 30/40/50 档同时比较 `[60, 180) s` 与 `[145, 180) s` 一致性；60 档严格仅在恢复稳态成滴段如 `[145, 180) s` 取样；70 档剔除启动无滴段与 `~120 s` 短暂空档并保留完整分母记录）；
   - 导出 60 档空通道 vs 恢复成滴对比原图拼图、以及 5 档时间轴活动图，供人工核验。
2. **逐档独立平行内壁提取、P0 居中预检与固定微尘点排查**：
   - 因 5 档无 `registered_geometry.json` 且每次回移载物台通道 `y` 坐标与倾角不同（如 30 档 `y≈227–285` vs 60/70 档 `y≈310–349`），**逐档独立检测直道平行内壁**（限定直道区间、避开左侧喇叭口与右侧十字路口），并调用修复后的 `precheck_wall_centering()` 核验 `status == "centered"`、`dy_px`、`span_px` 与 `span_um`；
   - 显式检查直道中段下壁附近小微尘点与上壁外侧固定灰尘是否触发伪候选，记录坐标并决定是否需 `ignored_ranges`；
   - 为 5 档分别导出壁线叠图与候选框叠图（`overlays/gen_{30,40,50,60,70}_wall_and_fit.png`）。
3. **双识别链交叉核验 + 单峰分布核实 + 同帧相邻节距（Pitch）实测**：
   - 在每档审定稳态帧（建议每档均匀采样 `≥ 40–60` 帧）上并行评估：
     - **基线链**：冻结默认 YOLO 链（`DEFAULT_REGISTRY`，核验权重哈希）；
     - **Route 1 候选链**：`tools/offline_sprint_vision.py` 的 Route 1（YOLO + 颈部守卫 + DINO 灰区复核，使用与测试帧严格不重叠的独立参考帧初始化）；
   - 分别统计每档的帧覆盖率、检出对象数、表观轴长 $L_{\text{app}}$ 的中位数、均值、SD、IQR 与分布直方图（**定量检验生成区直道是否为干净单峰分布**，排除生成区已提前合并的假设！）；
   - 复用/升级 `tools/analyze_motion_blur_metrology.py` 的标志点节距测量方法，在 5 档稳态生成区分别量测同帧相邻独立液滴中心节距 $\text{pitch}_i$（每档输出叠图与 IQR），为 Phase 3 提供**独立于拟合的连续性方程滑移比交叉验证** $\kappa_{\text{pitch}, i} = (Q_2 / V_{1,i}) \cdot \text{pitch}_i / \bar{v}_i$！

---

### Phase 2：5 档观察区“单体基峰 vs $2^{1/3}$ 合并峰”物理解耦与自由球径真值提取

对 5 档观察区（30 档主用 `observation_180s`，另附 98 s `observation` 敏感性对比；40/50/60/70 用 `observation`）执行：

1. **ROI 跨度与冲洗滞后（Washout Lag）时程审计**：
   - 用 `measure_observation_free_spheres.py` 的 `observation_roi()` 核验 5 档宽通道跨度（验证稳定在 `~426–429 µm`，无倍率漂移）；
   - 按 20–30 s 时间片统计 5 档观察区直径分布演进与左右分区（入口侧 vs 出口侧）对比，重点确定每档进入稳态后的采样区间（如 60 档必须识别前段残留/干扰并对比 `[60, 150) s` vs `[150, 180) s` 稳态收敛段，30/40/50/70 档检验 `[60, 180) s` vs `[120, 180) s` 稳定性）；
   - 核查 `find_spheres()` 的 `radius_range` 上限是否覆盖 30 档最大二聚体/三聚体（例如扩至 `(10, 38)` px 防高尾截断），检查并报告拒收候选原因分布。
2. **物理守恒约束的 $n^{1/3}$ 合并混合模型解耦（严禁手工拍阈值！）**：
   - 在每档稳态观察区采纳的自由球径集合 $\{D_k\}$ 上，构建物理约束高斯混合模型（EM / 极大似然）：
     - 组分中心严格受质量守恒约束为 $\mu_n = n^{1/3} D_1,\; n \in \{1, 2, 3\}$（允许对单体/二聚体使用共享相对宽 $\sigma_n = \sigma_{\text{rel}} \mu_n$ 或受约束方差，并允许可选均匀/低权重离群背景项吸收卫星微滴或前档残余）；
     - 同时用**无参数核密度主峰（KDE Mode）**与**不解耦全样本中位数**作为独立对照，并计算帧级 cluster bootstrap 95% 置信区间（按帧重采样而非按球独立重采样，避免帧内空间相关性低估不确定度！）；
   - 逐档输出：单体基峰 $D_{1,\text{obs}}$（µm）、对应单体体积 $V_{1,\text{obs}}$（pL）、单体 CV（%）、二聚体峰位检验（对比理论 $2^{1/3} D_1$ 实测偏差）、估算合并比例 $\alpha_{\text{coalesced}}$（%）、未解耦全中位数与偏差量；
   - 导出 5 档观察区彩色分类核验叠图（`overlays/obs_{30,40,50,60,70}_classified.png`：绿=单体、橙=二聚体、蓝=三聚体、红=未通过圆拟合）及 5 档合并直方图拟合图，供架构师肉眼逐档确认解耦准确无误！

---

### Phase 3：多档等效体积换算标定、严格留出盲测与 12-04 独立跨片盲测（彻底解除审评 `P0-1`）

严格遵循“训练 / 同片留出 / 跨片独立盲测零泄漏”纪律：

1. **冻结的数据划分与多维盲测矩阵**：
   - **主训练集（仅 3 档）**：2026-12-07 片 1 的 **`30/20, 50/20, 70/20`**；
   - **同片留出盲测集（2 档，完全不参与拟合与选参）**：
     - 干净留出档：**`40/20`**；
     - 恶劣扰动留出档（杂质 + 暗光照 + 延迟恢复）：**`60/20`**（与干净留出分开统计并同时列出全分母）；
   - **跨芯片独立盲测集（完全不同实验日、不同芯片、零合并干净观察区）**：
     - 2026-12-04 独立标定片 **`50.51/20`**（复用已封存的 `observation_pair_50p51_20261205/relief_verified` 与 `generation_route1_comparison` 源证据，冻结调用今日 `30/50/70` 拟合参数零微调盲测！）；
   - **额外防偏敏感性对照**：
     - 对照 S1：仅用无杂质且正常光照的 `30/20, 40/20, 50/20` 三档拟合 → 外推盲测 `60/20, 70/20` 与 12-04 `50.51/20`；
     - 对照 S2：剔除 60 档后在干净 4 档（`30/40/50/70`）上做留一交叉验证（LOOCV）并外推 12-04。
2. **多物理模型公平对照（全部同划分评估）**：
   - **`M0_no_blur`**：$\kappa = 0$，仅拟合单参数 $c$；
   - **`M1_mean_velocity`**：固定 $\kappa = 1.0$（理想平均流速），仅拟合单参数 $c_{\text{film}}$；
   - **`M2_joint_blur_film`（主候选模型）**：物理约束联合拟合 $(\kappa, c_{\text{film}})$（约束 $\kappa \in [0.80, 1.50],\; c_{\text{film}} \in [0.50, 1.05]$），并与 Phase 1 节距质量守恒独立测得的 $\kappa_{\text{pitch}}$ 交叉印证；
   - **`M3_measured_width`**：与 M1/M2 同构，但将通道宽由标称 `50 µm` 替换为逐档实测内壁宽 `W_meas`（仍以 `50 µm` 标称深度为基准，并给出深度 `45 / 50 / 55 µm` 敏感性误差棒）。
3. **误差预算、论文级出图与版本化标定档案落盘**：
   - 对每一模型、每一档位、每一盲测集，严格分开报告：**绝对误差（µm）**、**相对误差（%）**、**体积相对误差（%）**、总不确定度（传播标尺误差 `±0.00286 µm/px` + 帧级 bootstrap 波动 + 通道深度敏感性）；
   - 生成高清出版级 4 子图汇总图 `calibration_validation_figure.png` 与 `.svg`（带无文字碰撞校验）：
     - Panel (a)：5 档观察区直径直方图与 $n^{1/3}$ 物理约束混合分解（标注 $D_1$ 与 $2^{1/3} D_1$ 理论线及合并率）；
     - Panel (b)：不扣拖影 `M0` vs 去拖影 `M1/M2` 预测球径对观察区真值 1:1 散点对照（区分训练档 `30/50/70`、同片留出 `40/60`、12-04 独立跨片 `50.51/20`，绘出 `±1.0 µm` 与 `±2.0 µm` 带）；
     - Panel (c)：5 档生成区 $L_{\text{app}}$ 拆解堆叠图（真实柱塞长 $L_{\text{true}}$ vs `80 µs` 运动拖影位移 $\kappa \bar{v} T_e$）；
     - Panel (d)：各档滑移比 $\kappa$ 交叉印证（拟合 $\kappa$ vs 节距连续性 $\kappa_{\text{pitch}}$）与逐档残差图；
   - 输出独立版本化计量标定档案 `E:\MCS_QT_Data\analysis\batch1_paired_metrology_20261207\calibrated_metrology_v1.json`，记录最佳推荐模型参数、`scale_um_per_px`、适用域（`exposure_us = 80.0`, `channel_um = [50, 50]`, `q2 = 20.0`, `q1_range = [30, 70]`）、训练/留出/跨片误差明细、全部源输入 SHA-256，并将 `acceptance_status` 置为 `"pending_architect_review"`、`physical_diameter_validated` 置为 `false`（待架构师独立审图验收后由正式签发步骤切换）。

---

### Phase 4：打通批次二真机闭环网关断点 + 录制帧端到端演练（全离线，零硬件）

经架构师源码审计，当前 `backend/campaign/live_gateway.py` 中 `LiveOrchestratorGateway.observe_window()`（第 697–751 行）尚未把 `Tier1Metrology` 标定参数、去拖影换算、壁线居中状态与 `SpecialCaseGate` 门控证据透传进 `WindowObservation`，导致无法直接驱动 `run_tier1_campaign(..., mode="live")`。本阶段必须将该断点 100% 补齐并经录制帧回放验证：

1. **受控标定档案加载（`backend/campaign/tier1_supervision.py`）**：
   - 为 `Tier1Metrology` 增加类方法 `from_calibration_file(path, *, allow_unaccepted=False)`：
     - 校验档案字段完整、有限正参数、适用曝光与通道尺寸；
     - 只有当档案中 `acceptance_status == "accepted"` 且 `physical_diameter_validated is True` 时，才返回 `physical_diameter_validated=True` 的实例；若未验收且 `allow_unaccepted=False`，返回 `physical_diameter_validated=False`（或按显式模式拒绝 live 放行），绝不静默越权！
     - 保留无参 `Tier1Metrology()` 默认行为 100% 不变。
2. **补齐 `LiveOrchestratorGateway` 的 Tier-1 门控与延迟分解（`backend/campaign/live_gateway.py`）**：
   - 在 `LiveOrchestratorGateway.__init__` 中新增向后兼容的可选参数：`tier1_metrology: Tier1Metrology | None = None`、`wall_status_provider: Callable[[], str] | None = None`、`special_case_checker: Callable[[Any], dict[str, Any]] | None = None`（或复用 snapshot 中的识别/门控状态）；
   - 当提供 `tier1_metrology` 时：
     - `observe_window()` 严格按当前回读总流率 `cur` 将窗口识别结果（优先读取原始/扶正柱塞轴长字段或受控换算接口，避免二次重复换算！）经 `tier1_metrology.diameter_um()` 计算物理球径；
     - 统计并输出 `filament_frame_fraction`、`regime_label`（`complete_droplet / unbroken_filament / occluded / undetermined`）、`measurement_quality` 与完整 `metrology = tier1_metrology.evidence(...)`（含实时 `wall_status`、`static_artifact`、`optical_fault` 与帧溯源）；
     - 新增轻量延迟探针，逐窗记录 `capture_to_recognition_ms`、`window_aggregate_ms`、`controller_solve_ms` 与事务五段耗时（直接回应审评 `P0-1 / P1-3` 的端到端延迟分解需求）；
     - 保持不传 `tier1_metrology` 时与所有既有单元测试 100% 向后兼容！
3. **批次二真机闭环预演入口与新芯片真图端到端回放验证**：
   - 在 `tools/run_control_tier1_experiment.py` 中支持 `--calibration <json>` 加载标定参数（支持 `recorded` 模式使用 Phase 3 产出的候选参数进行端到端测试，同时对 `mode="live"` 仍保持强制 `physical_diameter_validated=True` + 五步上机预检护栏 + `try/finally verify_stop()`）；
   - 以 2026-12-07 实采的 `new_chip_50_paired_20261207_164846\generation` 真实稳态帧为视觉输入（配合 `MockTSPumpPlant` 与今日实测壁线及 Phase 3 候选标定参数），运行一次**零硬件录制帧闭环演练**，产物落盘至 `E:\MCS_QT_Data\analysis\batch1_paired_metrology_20261207\recorded_live_readiness_drill\`，核验：
     - 全链路无报错、P0 壁线居中放行、去拖影物理球径输出与观察区单体真值一致、遮挡/域外拒接正常、单步求解 P95 `< 5 ms`、停机核验 `stop_verified = True`。

---

## 三、交付物清单、回归测试与验收标准

### 必交产物目录（`E:\MCS_QT_Data\analysis\batch1_paired_metrology_20261207\`）
1. `report.md`：中文结构化完整分析报告（含 5 档生成区审计表、5 档观察区单体/二聚体解耦表、M0–M3 多模型训练/留出/12-04 跨片盲测误差对比表、敏感性对照表、异常事件诚实记录与录制帧演练摘要）；
2. `summary.json`：完整机器可读统计与不确定度结果；
3. `calibrated_metrology_v1.json`：候选版本化标定档案（`acceptance_status = "pending_architect_review"`）；
4. `calibration_validation_figure.png` & `.svg`（含布局/防重叠检查元数据）；
5. `overlays/`：每档生成区壁线与检测框叠图、60 档空通道 vs 复滴对比图、5 档节距叠图、5 档观察区单体/二聚体彩色分类叠图；
6. `recorded_live_readiness_drill/`：基于 2026-12-07 新片真图的闭环回放演练记录；
7. `manifest.json`：覆盖全部脚本源码、输入原始帧/配置及所有输出文件的 SHA-256 封印清单。

### 自动化测试要求
- 新增测试 `tests/test_batch1_metrology_and_live_gateway_20261207.py`，覆盖：
  - $n^{1/3}$ 物理约束混合模型在合成单峰/双峰（含 $2^{1/3}$ 二聚体）数据上的单体恢复精度测试；
  - `Tier1Metrology.from_calibration_file()` 对已验收/未验收/越界档案的严格权限与 fail-closed 校验；
  - `LiveOrchestratorGateway` 注入 `Tier1Metrology` + 门控证据 + 延迟分解，配合 `run_tier1_campaign(..., mode="live")` 在 mock orchestrator 下的完整闭环（含遮挡、长丝、壁线偏心、域外目标拒接与安全停机）测试；
- 执行全量回归（使用 `.venv\Scripts\python.exe` + `$env:QT_QPA_PLATFORM = 'offscreen'`）：
  - `tests/test_batch1_metrology_and_live_gateway_20261207.py`
  - `tests/test_control_tier1_architecture_20261206.py`
  - 全库 `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider`，要求 **0 失败**。

### 提交纪律与架构师独立验收
- **本轮完成后暂不 `git push`**，也不修改 `default.json` 或线上默认开关；
- 向架构师（Antigravity）汇报：
  1. 5 档生成区 $L_{\text{app}}$、节距与观察区单体峰 $D_1$ / 二聚体合并率总表；
  2. M0 / M1 / M2 / M3 在训练集（`30/50/70`）、干净留出（`40`）、杂质留出（`60`）与 **12-04 独立跨片盲测（`50.51/20`）** 上的绝对/相对误差对照表；
  3. 录制帧闭环演练与延迟分解摘要；
  4. 新增/修改文件清单、`manifest.json` SHA-256、`default.json` 哈希核验与完整 `pytest` 实测结果；
- 待架构师亲自审图（生成区壁线/检测框 + 观察区单体/二聚体分类叠图 + 4 子图汇总图）并验收通过后，再决定：① 是否正式签发 `calibrated_metrology_v1.json` 置 `physical_diameter_validated = True`；② 是否先花 15 分钟补 1 片干净标定片（片 2）做三档跨片复核或直接进入批次二真机闭环实验（实验 2–4）！
