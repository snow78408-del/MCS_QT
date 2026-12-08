# Codex 任务指令书：控制一区全链路纠错、手画近似标注清零与批次二真机桥接就绪（2026-12-08）

> **编制人**：架构师（Antigravity）  
> **执行人**：Codex CLI  
> **日期**：2026-12-08  
> **Git 基线**：分支 `sjr1`，`HEAD = 8717d36`（工作区干净）  
> **上游依据**：
> - [control_tier1_paper_and_experiment_plan_20261206.md](control_tier1_paper_and_experiment_plan_20261206.md)
> - [codex_task_pancake_geometry_and_chip2_calibration_20261208.md](codex_task_pancake_geometry_and_chip2_calibration_20261208.md)
> - 标准微米尺标定：`E:\MCS_QT_Data\calibrations\hikrobot_stage_micrometer_20261204_213025\optical_calibration.json`（`1.624667 ± 0.002859 µm/px`）与 `micrometer_scale_measurement.json`（`1.624666518 ± 0.002859046 µm/px`）
> - 片 2 待审标定档：`E:\MCS_QT_Data\analysis\chip2_pancake_exposure_metrology_20261208_m2_review\calibrated_metrology_pancake_v2.json`（G1 `M2_joint_blur_film`：`κ = 0.9324509343`，`c_film = 0.8478699892`）

---

## 0. 执行红线（任何子任务不得违背）

1. **虚拟环境与测试环境**：所有 Python 与 `pytest` 命令必须使用 `E:\MCS_QT\.venv\Scripts\python.exe`，设置 `$env:QT_QPA_PLATFORM = 'offscreen'`；PowerShell 5.1 语法禁止 `&&`/`||`。
2. **全程零硬件操作**：严禁打开真实串口泵（COM3）或真实工业相机；所有验证在离线样本、录制帧与 `MockTSPumpPlant` 上完成。
3. **只读保护**：
   - 严禁修改 `E:\MCS_QT_Data\recognition\default.json` 及线上模型权重文件；执行前后均核验 `default.json` 的 SHA-256 严格等于 `64a368a77dc610f001d08ad6b6dced7dc062bc0cd6e8bcbbda6f56963bed94fc`。
   - 严禁覆盖或删除任何既有 `E:\MCS_QT_Data\analysis\*` 目录与既有 `E:\MCS_QT_Data\experiments\*` 原始数据。
   - 本次全部离线分析、叠图、仿真与日志输出统一写入独立新目录：
     `E:\MCS_QT_Data\analysis\tier1_cleanup_and_live_bridge_20261208\`
     并以 `manifest.json` 封印全部产出文件 SHA-256。
4. **物理与安全口径红线**：
   - 严禁擅自将任何标定档改为 `physical_diameter_validated = true` 或 `acceptance_status = "accepted"`（须保持 `pending_architect_review`，由架构师复核后签字）。
   - 严格保持 `Q1 > Q2`、`Q1 - Q2 >= 0.2 µL/min`（请求/编码/回读三口径一致）及 `150 µL` 停机安全余量。
5. **暂不推送 Git**：完成全部编码、离线重算与全库回归后，保持结果可读可核验，等待架构师独立审核后再提交与推送。

---

## 1. 任务清单（共 6 项，按 P0 → P1 顺序执行）

### 任务 T1（P0-1）：打通真实 `VisionAdapter` / `SystemOrchestrator` → `LiveOrchestratorGateway` 闭环契约

**现状缺陷**：
- `backend/campaign/live_gateway.py::_tier1_frame()`（L744–855）要求 `rec.generation_measurement` 明确提供：`wall_status == "centered"`、`exposure_us`（与 `Tier1Metrology.exposure_s` 容差 ≤ 0.5%）及完整 `special_case_gate` 字典（`bool(static_artifact)`、`bool(optical_fault)`、`regime_label` 等），缺任一项即 `evidence_missing = True` 清空整窗样本。
- 当前 `backend/orchestrator/vision_adapter.py::measure_generation_zone()`（L961–1095）与 `backend/vision/rectified_measurement.py::PlugMeasurement.to_dict()`（L295–342）均未产出上述三项字段，且 L1048 调用的是旧粗检 `verify_reused_walls()` 而非 P0 `precheck_wall_centering()`。
- `backend/vision/rectified_measurement.py`（L1069–1083）在非 reviewed 分支产出的是扶正视图像素，而 reviewed 分支产出的是源图像素（`ratio * separation`），长度坐标口径未统一。

**改造要求**：
1. 在 `backend/vision/rectified_measurement.py` 与 `backend/orchestrator/vision_adapter.py` 中：
   - 统一 `PlugMeasurement.plug_lengths_px` 坐标语义为**源图像素**（非 reviewed 分支显式乘以 `axial_source_px_per_view_px`；在 `to_dict()` 中输出明确字段 `length_coordinates = "source_pixels"` 与 `axial_source_px_per_view_px`）。
   - 在 `measure_generation_zone()` 中接入基于 `precheck_wall_centering()` 的无偏壁线居中校验（单帧或近邻缓冲帧），将真实检查结果写入 `payload["wall_status"]` 与 `payload["wall_centering"]`（未通过时原样输出拒绝状态，严禁硬编码 `"centered"`）。
   - 当运行 `yolo_reviewed` 或传入扶正条带与候选时，在 `measure_generation_zone()` 内调用 `backend/vision/special_case_gate.py::evaluate_special_case_gate()`（复用同帧 `prepared` 的 `candidates` 与 native CNN 概率），将结构化结果写入 `payload["special_case_gate"]`，至少包含：
     `regime_label`、`optical_fault`（明确 `bool`）、`static_artifact`（明确 `bool`）、`upstream_ribbons`、`phase_sufficient`、`category_counts`、`source_sha256`。
   - 从帧采集元数据或相机当前已应用参数透传真实 `exposure_us` 至 `payload["exposure_us"]`；缺失或未知时显式为 `None`（保持 fail-closed，严禁默认硬写 `80.0`）。
2. **端到端真适配器验证**（严禁再写手工伪造字段的 `Chip2RecordedOrchestrator` 来绕过 `VisionAdapter`）：
   - 编写自动化集成测试，让**真实的 `VisionAdapter`**（加载本地离线帧序列与 `default.json` 指向的只读冻结模型）经 `SystemOrchestrator` 或直接作为 `orchestrator` 接入 `LiveOrchestratorGateway` + `MockTSPumpPlant`，实测三条真实录制路径：
     1. 12-08 片 2 `50/20 @ 80 µs` 正常帧：窗口正常接收、产出物理去拖影球径，无 `evidence_missing` 拒收；
     2. 20 s 恒定灰帧遮挡注入：正确判 `optical_fault = True` / `regime_label = "occluded"` 并保持不调泵，恢复后重新收敛；
     3. 12-08 片 2 `70/20 @ 80 µs` 后段射流帧：正确判 `unbroken_filament`、有效尺寸提交 `0`，连续两窗确认后触发回锚与安全停机。
   - 将端到端录制演练记录输出到 `E:\MCS_QT_Data\analysis\tier1_cleanup_and_live_bridge_20261208\real_adapter_live_bridge_drill\`。

---

### 任务 T2（P0-2）：锁定标准微米尺最高优先级，防止通道宽自动反推覆盖微米尺

**现状缺陷**：
- `frontend/qt_app.py`（L639）与 `backend/orchestrator/vision_adapter.py`（L1469）中 `channel_calibration_enabled` 默认值仍为 `True`。
- `backend/orchestrator/vision_adapter.py`（L892–905、L1109–1178、L2082–2086）中，`generation_channel_width`（用 `50 µm / wall_separation_px` 反推比例尺）优先级高于 `calibration_file`（标准微米尺），开启后会静默覆写 `self._pixel_to_micron`。
- `backend/vision/camera_profiles.py`（L9–15）中海康相机默认曝光仍为 `3000.0 µs`。

**改造要求**：
1. 将 `frontend/qt_app.py`（L639）与 `backend/orchestrator/vision_adapter.py`（L1469）中 `channel_calibration_enabled` 的默认值改为 `False`。
2. 在 `backend/orchestrator/vision_adapter.py` 中强制尺度优先级：**有效 `calibration_file`（标准微米尺） > 显式配置光学比例 > 通道宽度反推**。
   - 只要 `self._calibration_metadata` 含有效正数 `pixel_to_micron`（或 `calibration_id` 已绑定标准微米尺），`_try_channel_calibration()` **严禁覆写** `self._pixel_to_micron`；
   - `generation_measurement_scale()` 与 `RecognitionSnapshot.scale_source` 优先返回 `"calibration_file"` 并带出 `calibration_id` 与 `uncertainty_um_per_px`；
   - 保留实测通道宽 `measured_channel_width_um = width_px * self._pixel_to_micron` 作为**只读几何自检字段**（检查相对标称 `50 µm` 的偏差，默认 `±3.0 µm` 内通过，超限时在诊断/日志告警而不篡改比例尺）。
3. 在 `backend/vision/camera_profiles.py` 中补充 `HIKROBOT_TIER1_GENERATION_PARAMETERS`（`exposure=80.0`, `gain=0.0`, `frame_rate=100.0`, `width=720`, `height=540`），保持旧常量向后兼容避免破坏既有测试，同时在 Tier-1 预检中核验实际曝光与 `80.0 µs` 的一致性。
4. 补充单元测试覆盖：“已加载微米尺 + 开启 `channel_calibration_enabled=True` 时，比例尺依然锁定微米尺且只产出宽度自检诊断”。

---

### 任务 T3（P0-3）：纯离线清除 12-04 手画歪壁线与手画近似端帽，无偏重算 12-04 洁净片盲测

**现状缺陷**：
- `tools/analyze_generation_observation_pair.py`（L25–31）硬编码了手画歪壁线 `GEN_WALL_ENDPOINTS = (((30, 195), (598, 214)), ((30, 225), (598, 243)))`（跨度仅 `29.40 px` / `47.77 µm`，未通过 P0 居中检查）及手画近似端帽 `GEN_STARTUP`（注释写明 `"approximate endcaps"`）。
- `tools/chip2_pancake_calibration.py`（L53）与 `tools/batch1_metrology_calibration.py` 仍间接使用该歪壁线对应的 `110.33 µm` 生成区表观长度，造成 12-04 洁净盲测存在系统偏移。

**改造要求**：
1. 保持既有旧封存目录 `observation_pair_50p51_20261205` 不动；新增离线无偏重算脚本（或升级模块并保留旧常量仅作显式对比基准），直接读取原始采集目录：
   - 生成区原图：`E:\MCS_QT_Data\experiments\fixed_flow_generation_20261204_183437`
   - 观察区封存真值参考：`E:\MCS_QT_Data\experiments\fixed_flow_observation_20261204_183950`（投影径 `58.405 µm`，并同步核验微米尺 `1.6246665 µm/px` 下 G1/G2 各自等效球径真值）。
2. 使用与 12-08 片 2 **完全一致的无偏自动流程**：
   - `parallel_inner_walls` 自动提取上下内壁 + 奇偶独立帧 `precheck_wall_centering` 严格居中检查（**零手画坐标、零硬编码像素偏移**）；
   - 自动检测并排除固定静态伪影区间（原 `FIXED_ARTIFACT` 位置用基于时间中位数背景差的自动检测复核，不依赖魔法坐标）；
   - 分别计算默认 YOLO、Route 1 与原图 50% 梯度端帽（`native_caps`）在全部稳态有效帧上的中位数、IQR 与 95% Bootstrap 区间。
3. 基于 12-08 片 2 标定模型（G1 `M2_joint_blur_film`、G1 `M1_mean_velocity`、G2 `M2`、G2 `M1`），重新计算 12-04 无偏跨片盲测误差（带符号 µm、相对误差 %、体积相对误差 %），并给出与旧手画歪壁线结果的**逐项前后对照表**（含通道实测宽 `px`/`µm`、表观长 `µm`、去拖影球径 `µm`、与观察区真值差值）。
4. 将全部结果、逐帧 CSV 与可视化审核叠图（原图叠加无偏壁线、YOLO 区间、50% 梯度端帽）输出至 `E:\MCS_QT_Data\analysis\tier1_cleanup_and_live_bridge_20261208\blind_1204_unbiased\`，并生成更新版待审标定档 `calibrated_metrology_pancake_v3.json`（保持 `acceptance_status = "pending_architect_review"`、`physical_diameter_validated = false`）。
5. 标记/隔离 `tools/analyze_generation_observation_pair.py` 中的 `GEN_WALL_ENDPOINTS` 与 `GEN_STARTUP` 为废弃历史基准，确保 `tools/chip2_pancake_calibration.py` 等主分析链路不再引用歪壁线结果。

---

### 任务 T4（P0-4）：统一实时测量与快照中的“表观长度 vs 去拖影控制球径”双口径

**现状缺陷**：
- `backend/vision/rectified_measurement.py`（L1098–1108）和 `backend/orchestrator/vision_adapter.py`（L1998–2017）当前仅输出静态未去拖影 `equivalent_diameters_um`（50/20 档约 `75 µm`），而 `Tier1Metrology` 扣除 `80 µs` 运动拖影与油膜系数后为 `~59 µm`，实机闭环时屏幕显示与控制器目标相差 `~15 µm`。

**改造要求**：
1. 在 `PlugMeasurement` 与 `VisionAdapter` 快照输出中，保留原有 `plug_lengths_px` / `plug_lengths_um`（明确标识为表观长度）以及向后兼容字段，同时新增显式字段：
   - `diameter_metrology_mode`: `"deblurred_tier1_sphere"`（已接入 `Tier1Metrology` 且具备有效 `exposure_us` 与当前总流量回读时）或 `"apparent_static_uncorrected"`（无流量或未去拖影时）；
   - `deblurred_equivalent_diameters_um`（仅在具备有效 `Tier1Metrology` + 流量回读 + 匹配曝光时产出，否则为 `[]` / `None`）。
2. 当 `VisionAdapter` 配置了有效 `Tier1Metrology` 且接收到当前泵流量回读时，实时控制口径展示/快照能清楚区分“表观静态等效径”与“去拖影物理等效球径”，杜绝现场操作误判。
3. 补充回归测试，验证同一帧在不同总流量（如 `30/20` vs `60/20`）下，`apparent_plug_lengths_um` 与 `deblurred_equivalent_diameters_um` 的换算与 `Tier1Metrology.diameter_um()` 严格一致（误差 `< 1e-9 µm`）。

---

### 任务 T5（P1-3）：全面清除辅助训练与离线评估中的“手画近似标注”误差源 + 剪枝在线冗余计算

**改造要求（逐项落实并补测试）**：
1. **端点位置回归辅助训练严禁使用近似手画标注**：
   - 修改 `tools/fit_endpoint_residual.py`（L44–55）、`tools/train_reviewed_endpoint.py`（L118）、`tools/train_recognition_reviewers.py`（L340）：
     - 将端点回归默认参数 `approximate_weight` 从 `0.25` 改为 `0.0`（支持 `0.0 <= approximate_weight <= 1.0`；当为 `0.0` 时彻底跳过所有 `assistant` / `approximate` 样本，不让粗标端点污染任何端点回归权重）。
     - 若某些旧单元测试显式传 `approximate_weight=0.25`，保持显式传参兼容；新增测试验证默认策略下 0 条近似样本进入端点回归梯度。
2. **灰区复核脚本硬隔离分类 vs 回归边界**：
   - 修改 `tools/train_chapter2_dino_gray_review.py`（L30–85）：显式注释并断言 `CONNECTED_HEADS` 与 `ROI_TRUNCATED` 仅用于形态/连通性/裁切分类头训练，严禁用于端点回归或尺寸标定；同时增加离线自检函数，用原图梯度端帽报告该 14 个区间的坐标偏移统计供追溯。
3. **空气泡离线评估去手读近似坐标**：
   - 修改 `tools/benchmark_air_bubble_guard.py`（L30–45）：将主评估输入从手读整数 `NEW_REFERENCES` 升级为自动居中壁线 + `native_caps` 50% 梯度端帽（保留旧手读字典仅作为显式 `--legacy-hand-references` 对照选项），并输出自动端帽版本下的离线评估指标至本次分析目录。
4. **清除 12-08 片 2 `40_80` 壁线硬编码 `+2.0 px` 魔法偏移**：
   - 修改 `tools/chip2_pancake_generation.py`（L27–45）：移除 `upper + [0., 2.], lower + [0., 2.]` 硬编码偏移，改为基于多候选有符号内壁梯度对齐（如 `dy ∈ [-3, +3]` 的无偏对称搜索 + 奇偶帧严格分离验证），确认片 2 全部 6 组（含 `40_80`）均无偏通过 `precheck_wall_centering`，并核对跨度与柱塞长变化幅度（记录在报告中）。
5. **在线 `raw` 模式跳过无用 `endpoint_mlp` 计算**：
   - 修改 `backend/vision/yolo_recognition.py`（L218 及 `_correction_maps`）：当 `self.parameters["variant"] == "raw"` 时跳过 `_correction_maps()`，并在 `model_calls` 中诚实上报 `endpoint_mlp = 0, endpoint_ridge = 0`；
   - 补充严格比特级一致性测试（`raw` 模式下跳过前后，检测区间与置信度 100% 一致），并在片 2 录制帧上实测汇报单帧推理 P50/P95 耗时改善。

---

### 任务 T6（P1-1 + P1-2 + P1-4）：同步仿真基准 `v3`、真实历史先验、批次二真机入口与一区文档

1. **升级控制仿真基准 (`v3`)**：
   - 修改 `tools/benchmark_control_tier1_sim.py`：移除硬编码的 `Tier1Metrology(volume_correction_factor=.80, slip_ratio_kappa=1.10)`（L42）与旧 `motion_blur_metrology_20261205`（L38），改为通过命令行参数 `--calibration` 加载 12-08 标定 JSON（默认指向最新待审 G1 `M2` 标定档，并同时输出 G1 `M1` 对照）。
   - 重跑完整配对仿真并封存至 `E:\MCS_QT_Data\analysis\tier1_cleanup_and_live_bridge_20261208\control_tier1_sim_benchmark_v3\`，在总报告中给出 `v2`（旧猜值）与 `v3`（12-08 标定值）的关键指标对照表（达标误差、重启次数、耗油量、遮挡恢复、ISS 数值核验）。
2. **替换 `tools/run_control_tier1_experiment.py` 硬编码假先验，并补齐批次二真机安全入口**：
   - 抽离可复用的真实历史先验构建函数（基于 `expanded_cohort_20261205.json` + 当前 `Tier1Metrology`，按芯片严格留出拟合 `HistoricalPrior`），替换 `run_control_tier1_experiment.py` L75–100 的假斜率 `-16.0` 与硬编码 `example_mapping`；
   - 新增 `--mode live` 入口（强制要求 `--confirm-live-hardware`、`--calibration`、`--optical-calibration` 与明确端口/相机参数；默认无此标志绝不触发硬件 I/O），直接组装真实 `SystemOrchestrator` + `VisionAdapter` + `LiveOrchestratorGateway` + `PriorGuidedRestartMPCController`；提供 `--preflight-only` 模式用于上机前零调泵静态核验配置、微米尺、曝光与壁线。
3. **同步现行一区文档**：
   - 修正 `docs/control_tier1_peer_review_20261206.md`（L11、L18）：将旧 `430²/50²=73.96` 改为实际单层蚀刻 `430×50 / 50×50 = 8.6×`；将旧 `30/50/70 拟合` 更正为 `30/50/60 拟合、40 留出、70 射流边界验证`；
   - 更新 `docs/control_tier1_paper_and_experiment_plan_20261206.md`（L99–105 等位置）：同步 12-08 片 2 标定、12-04 无偏重算盲测与本次代码清理就绪状态；
   - 更新 `docs/INDEX.md` 本任务书条目状态。

---

## 2. 强制交付物与验收标准

在 `E:\MCS_QT_Data\analysis\tier1_cleanup_and_live_bridge_20261208\` 下必须完整交付：
1. `report.md`：汇总 T1–T6 全部实证结果、12-04 歪壁线 vs 无偏自动壁线对照表、片 2 `40_80` 无偏壁线复核结果、在线 `raw` 跳过 `local_mlp` 延迟前后对比、仿真基准 `v2` vs `v3` 对照表、真适配器录制帧演练日志摘要；
2. `blind_1204_unbiased/`：12-04 无偏重算 JSON、CSV、审核叠图 `overlays/` 及 `calibrated_metrology_pancake_v3.json`；
3. `real_adapter_live_bridge_drill/`：真实 `VisionAdapter` 驱动 `LiveOrchestratorGateway` 的正常 / 遮挡 / 射流三条录制演练完整 JSON；
4. `control_tier1_sim_benchmark_v3/`：基于 12-08 标定参数重跑的全场景控制仿真封存包；
5. `pytest.log`：新增专项回归测试 + 全库 `pytest` 完整日志（要求 **0 failed**）；
6. `manifest.json`：含全部输出文件及 `default.json` 前后 SHA-256 校验记录。

完成后请直接回报：
- T1–T6 改动文件列表与关键结果数字；
- 12-04 无偏自动壁线重算后的实测通道宽与 G1/G2 跨片盲测误差变化；
- 真实 `VisionAdapter` 端到端演练（正常/遮挡/射流）通过情况；
- 专项测试与全库 `pytest` 通过数、`default.json` SHA-256 与 `manifest.json` SHA-256；
- 确认全程零硬件操作、未推送 Git。
