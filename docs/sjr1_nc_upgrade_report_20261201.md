# `sjr1` 主分支（拟冲 *Nature Communications*）算法突破、视觉门控、尺度核对与真机演练综合汇报

- **日期**：2026 年 12 月 1 日
- **分支与 Git 状态**：已提交并同步至 `origin/sjr1`（零硬件操作）
- **硬件操作**：`0` 次（全部基于归档队列、全历史原图与真实归档时序 PNG 帧）
- **本机复现产物**：
  - 解耦物理趋势 MPC 基准：`E:/MCS_QT_Data/analysis/sjr1_upgrade_20261201/decoupled_mpc_benchmark.json`
  - 视觉门控与全语料 IQR 评估：`E:/MCS_QT_Data/analysis/sjr1_upgrade_20261201/vision_upgrades_eval.json`
  - 真实时序帧慢视频演练与原子审计包：`E:/MCS_QT_Data/analysis/sjr1_upgrade_20261201/frame_dryrun/`（含 `chronological_preview_slow.mp4`、`dryrun_summary.json`、`dryrun_audit_bundle/manifest.json`）

---

## 一、先说真话（不附和）：对你几项想法的客观评估与更优建议

### 1. 关于“用已知芯片通道宽 `W` 反算微米/像素系数，替代不准的相机/显微镜名义参数”
- **你抓对的地方**：显微镜名义倍率（含 C 接口/转接镜公差）确实不准。我们用新增的 `reconcile_optical_scale()`（[calibration.py](file:///e:/MCS_QT/backend/vision/calibration.py)）实测了 `private_chip_20261126_chapter4_new_03`（海康 MV-CS004-10UM 像元 6.9 µm、名义 4× 物镜，通道标称宽 50 µm、实测内壁跨度 26.0 px）：
  - 光学名义换算：`1.725 µm/px`；
  - 内壁跨度反算：`1.923 µm/px`（等效倍率 `3.588×`），两者表观偏差 `+11.48%`。
  - **2026-12-04 标尺实测修正**：2026-12-04 21:30 使用 100 格 × 10 µm 标准线性微米标尺（`hikrobot_stage_micrometer_20261204_213025`）五帧亚像素回归测得相机真实像素尺度为 **`1.6247 ± 0.0029 µm/px`**（真实有效倍率 `4.247×`）。可见名义光学参数（`1.725 µm/px`）相对真实标尺的实际偏差为 **`+6.18%`**；而此前按标称 `50 µm / 26.0 px` 反算出的 `+11.48%` 主要混入了芯片个体通道宽加工公差与内壁标注口径差异（按真实标尺回测多片实测内壁宽在 `43.8–57.7 µm` 间波动）。后续所有物理尺寸计算统一以 `1.6247 µm/px` 标准标尺为准，不再以“名义倍率差 11.48%”作为论文卖点。
- **我必须直指的隐患（不能替代独立物理标定）**：
  1. PDMS 芯片标称通道宽 `W = 50 µm` 本身存在光刻/固化收缩/溶胀公差（通常 ±2–5 µm，即 **±4%–10% 系统尺度误差**）；
  2. 方形流道内的柱塞等效球径换算不仅依赖 `W`，更依赖**通道深度 `H`**（SU-8 旋涂常有 5%–15% 偏差），仅靠俯视内壁宽测不到 `H`；
  3. 因此，**正确用法**是：日常上机用 `reconcile_optical_scale()` 同时核对名义光学参数与 `W / span_px`（防止切错物镜或扶正失败，并显式传播 ±2 µm 加工公差得到 `±0.085 µm/px` 尺度不确定度），但**论文正文中仍必须保持 `independent_physical_verification_required = True`**，直到用标准微米尺 + 出口收集自由球形液滴（≥30 滴/多档）做 Bland-Altman 校验后才允许声称物理精度。

### 2. 关于“YOLO 检液滴 → CNN/端点测长 → 特例复核只查长丝等异常、常规默认休眠”
- **大方向非常对**：这直接避免了旧版全量 DINO 在 2026-11-05 域偏移下把 294 个真滴误杀到 111 个（误杀 183 滴）的灾难。
- **我必须直指的两个坑（以及推荐替代方案）**：
  1. **不能只靠“YOLO 置信度低”来唤醒特例复核**：未断长丝前端的膨大水头外形极像完整液滴，YOLO 可以给出高置信度（0.85+）误检；如果仅在低置信度唤醒，高置信度连丝会直接漏进闭环。
  2. **现有 DINO 整滴裁剪头本身根本分不开完整滴和连丝**：我们在已有直接挑战集 `connected_challenge.json`（11 个完整滴 vs 8 个连丝裁剪）上核对，现有 DINO 头的 `object_score` 中位数为真滴 `0.639` vs 连丝 `0.722`（AUC = **0.432**，反向！），`extent_score` AUC = **0.443**。原因是只看液滴主体的纹理语义，膨大水头和完整滴本来就长得一样。
  3. **我的推荐方案（已实现并实测验证）——“常驻 <0.3 ms 物理拓扑守卫 + 休眠式特例深审”**：
     - 区分完整滴与未断长丝的真正物理信号不在滴头内部，而在**上游端帽外侧 `[0.2H, 0.9H]` 的颈部拓扑**：独立液滴上游必然有一段清晰的连续油相间隙，而未断长丝的上游存在一条连续水丝——在明场显微镜下，水丝因折射率圆柱透镜效应呈现**“亮芯 + 两侧暗壁”**（`center_band - flank_ref` 强正对比度）！
     - 我们将其实现为 [special_case_gate.py](file:///e:/MCS_QT/backend/vision/special_case_gate.py)（四类显式分类：完整滴直接放行、未断长丝 / 半滴 / 遮挡低信噪比硬拦出闭环尺寸反馈、弱框/YOLO-CNN 分歧灰区才唤醒深度复核），**未重训任何权重即取得突破性实测结果**（详见第三节）。
     - **后续训练建议**：如果后续要训练专用特例深度复核器，**不要再裁液滴主体喂给 DINO**，而应专门裁**“上游端帽 + 上游 1.5 倍通道宽颈部区域”**做二分类/四分类（完整断离间隙 vs 连续液丝桥 vs 视野截断半滴 vs 遮挡模糊），且训练输入做局部通道归一化以防跨日倒挂。

### 3. 对我上一轮 `robust_interior_iqr` 结论的自我纠偏（全语料实测打脸局部样本）
- 上一轮只在最差 2 片（14 帧、37 滴）看到 IQR 提升召回，本轮我们用线上默认 YOLO（`11296aef...`）在 **`known.json` 全部 447 张非局部标注帧、22 个芯片组、1,302 个参考滴**上按统一 1:1 计分重跑，暴露了**重大跨片退化风险**：
  - `@0.75`：总 TP 从 `965` 升至 `993`（+28 TP），但总计分 FP 从 `27` 升至 `41`（+14 FP）；且在未重训历史低对比片上严重退化——`20261016` 从 `24 → 2 TP`（**-22 TP**）、`20261013` 从 `5 → 0 TP`、`20261126_chapter4_new_03` 从 `32 → 28 TP`；
  - `@0.25`：总 TP 从 `1139` 降至 `1112`（**-27 TP**），总 FP 从 `53` 暴涨至 `86`（**+33 FP**，仅 `20261105` 单日 FP 就从 19 涨到 45）。
- **明确结论**：**绝不能仅在推理端把默认预处理从 `percentile_1_99` 切成 `robust_interior_iqr`**。若要引入 IQR 抗壁面反光，必须**训练与推理统一使用 IQR（或仅当壁面反光比 `wall_glare_to_iqr_ratio` 超限时触发）**，并在全 22 组整片留出上确认最差片不退化。

---

## 二、核心算法突破（解决你让我攻关的第 3 点）：物理趋势 Universal Kriging + 两阶段解耦质量引导 MPC

### 1. 揪出的深层根因（为什么原 `shared_quality_only` 在宽网格 `grid110 ±1% B=3` 跌到 4/21？）
对 `private_chip_20261117_02`（留出 `50/20 = 74.76 µm`，实测 `40/20 = 75.14 µm`、`60/20 = 74.46 µm`、`70/20 = 74.37 µm`）解剖后，我们抓出了现有 [goal_calibration_design.py](file:///e:/MCS_QT/backend/pid_control/model_library/goal_calibration_design.py) 的两个致命结构缺陷：
1. **反物理的平坦均值回归（Flat-Baseline GP Reversion）**：原局部 GP 以起点 `40/20` 为平坦常数均值（`np.full(len(grid), baseline)`），短程 Matérn-3/2 相关长度仅 `0.16`。当外推到高油相 `Q1 = 80, 90, 100, 110` 时，GP 均值**反常地向上回弹回 `40/20`（预测 `D(80) = 74.83 µm > D(70) = 74.37 µm`！）**，违背十字流动聚焦最基本的流体力学单调标度律（固定 $Q_2$ 时，增大连续油相 $Q_1$ 使液滴柱塞长度单调减小），导致模型在目标明确介于 `40–60` 之间时荒谬地选择了 `80/20`！
2. **探索质量权重硬耦合进目标排序**：在目标选择时直接计算 `band_prob * prior_quality`，把原本已被本片节点夹逼锁定的内点目标拉偏到了先验质量略高的外推档位。

### 2. 我们的第一性原理解决方案（[decoupled_quality_mpc.py](file:///e:/MCS_QT/backend/pid_control/model_library/decoupled_quality_mpc.py)）
- **一阶流体标度趋势 Universal Kriging**（Rasmussen & Williams Ch. 2.7，精确闭式共轭 GP，**零留出调参、零数据泄漏**）：
  在流比对数坐标 $\Delta x_i = \ln(Q_{1,i}/Q_{2,i}) - \ln(Q_{1,0}/Q_{2,0})$ 上施加线性斜率共轭先验 $\beta \sim \mathcal{N}(\mu_\beta, \sigma_\beta^2)$，只需在均值与协方差中增加一阶趋势项（在起点 $\Delta x_0 = 0$ 精确锚定）：
  - 测得 2–3 个本片节点后，GP 自动学出该芯片自己的负斜率，外推到 `80–110` 严格保持单调递减，**彻底消灭高油相“回弹幻觉”**；
- **两阶段显式解耦**：
  - **Stage 1（探索阶段）**：用历史测量质量先验 `prior_quality × E[ΔBandWidth]` 选点避坑（保持相对带宽对称性，不让历史尺寸斜率或未验证斜率把探索拉进脆弱低油相边缘 `30/20`）；
  - **Stage 2（目标执行阶段）**：改用**可行性安全门限（`floor_gate = 0.45`，只过滤已知高风险不可测档，不扭曲高可靠区内的概率比）+ 物理趋势 GP 预测 + `AGENTS.md` 低油水比 `Q1/Q2` 决胜**，并提供多步受限步幅路径规划器 `plan_bounded_oil_trajectory()`。

### 3. 全 8 工况（168 案次）+ 15 案六窗保持严格留一片对比结果（[benchmark_sjr1_decoupled_mpc.py](file:///e:/MCS_QT/tools/benchmark_sjr1_decoupled_mpc.py)）

| 策略臂（全部零留出调参） | `g70 ±1% B2` | `g70 ±1% B3` | `g70 ±2% B2` | `g70 ±2% B3` | `g110 ±1% B2` | **`g110 ±1% B3`（原反例）** | `g110 ±2% B2` | `g110 ±2% B3` | **8 工况总分** | **最差工况下限** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_private` | 3/21 | 10/21 | 9/21 | 12/21 | 3/21 | 10/21 | 9/21 | 12/21 | 68/168 | 3/21 |
| `shared_size` | 3/21 | 10/21 | 9/21 | 12/21 | 3/21 | 10/21 | 9/21 | 12/21 | 68/168 | 3/21 |
| `local`（平坦 GP） | 11/21 | 16/21 | 14/21 | 17/21 | 11/21 | 8/21 | 14/21 | 10/21 | 101/168 | 8/21 |
| `shared_size_quality` | 15/21 | 17/21 | 17/21 | 12/21 | 15/21 | 9/21 | 17/21 | 9/21 | 111/168 | 9/21 |
| `shared_quality_only` | 15/21 | 17/21 | 17/21 | 17/21 | 15/21 | **4/21** | 17/21 | 14/21 | 116/168 | **4/21** |
| `decoupled_uk0_local_tgt`（零斜率趋势） | 14/21 | 17/21 | 17/21 | 17/21 | 14/21 | 10/21 | 17/21 | 14/21 | 120/168 | 10/21 |
| **`decoupled_phys_local_tgt`（流体趋势 -0.15）** | 14/21 | **17/21** | **17/21** | **17/21** | 14/21 | **13/21** | **17/21** | 15/21 | **124/168** | **13/21** |
| **`decoupled_sym_explore_phys_tgt`（对称探索+物理预测）** | 14/21 | **17/21** | **17/21** | **17/21** | 14/21 | **12/21** | **17/21** | **17/21** | **125/168** | **12/21** |

- **15 案六窗保持基准**（`sealed_pair` 与 `full_unmeasured_grid` 两个评测域完全一致）：新解耦算法在 $B=2$ 达到 **`10/15` 联合通过、`15/15` 首步六窗保持**（对照 `local` 6/15、`shared_size` 5/15），且平均命中油水比 `Q1/Q2 = 2.70`，低于 `shared_size_quality`（`2.83`）。
- **诚实记录细节**：在 `g70 ±1% B2` 中解耦组为 `14/21`（相对 `shared_quality_only` 15/21 差 1 案），原因在于严格沿用了 `probability_equivalence = 0.05` 低油水比决胜准则（在 1 个边界案中选了更省油的相邻档位），我们刻意**未做留出调参**以保持评估纯净；而在最难工况 `g110 ±1% B3` 上直接把最差下限从 **4/21 抬升至 13/21（提升 +225%）**。

---

## 三、视觉“默认休眠、特例唤醒”门控与端帽不对称实测（[evaluate_sjr1_vision_upgrades.py](file:///e:/MCS_QT/tools/evaluate_sjr1_vision_upgrades.py)）

1. **直接连丝挑战集（`connected_challenge.json`，11 个完整滴 vs 8 个连丝裁剪）**：
   - 原冻结 DINO 线性头：`phase` AUC = 0.557、`object` AUC = **0.432**、`extent` AUC = **0.443**；
   - 新 `SpecialCaseGate`（圆柱透镜亮芯桥 `center - flank` + CNN 上游间隙 + `unclosed_axial_ranges`，耗时 <0.3 ms）：
     - 亮芯桥中位信噪比：完整滴 **+0.71** vs 连丝 **+7.16**（**10 倍光学分离度**，AUC = **0.750**）；
     - **完整滴误拦：0 / 11（100% 特异性）**；**连丝成功拦截：6 / 8（75.0%）**。
2. **2026-11-05 跨日域偏移集（121 帧、294 TP + 34 FP）**：
   - 旧版全量 DINO：仅保留 **111 / 294 TP（37.8%）**，误杀 183 个真滴，100% 唤醒 DINO；
   - 新 `SpecialCaseGate`：干净放行 **287 / 294 TP（97.6%，救回 +176 真滴）**，同时零重训直接拦下 **17 / 34 FP（50.0%）**不进入尺寸反馈，深度复核唤醒率从 100% 压至 **7.3%**。
3. **近期五片（39 帧、111 TP、0 FP）**：
   - 干净放行 **107 / 111 TP（96.4%）**，唤醒率仅 **3.6%**，错误反馈帧 `false_candidate_feedback_frames = 0`。
4. **近期两片反向端点偏置的光学根因（EXP 2D）**：
   - 在 `20261126_new`、`replacement_02`、`chapter4_new_03` 三片上，**下游左端帽**内外亮度阶跃中位数仅 `+0.03 至 +0.29`（极弱边缘），而**上游右端帽**阶跃达 `-1.43 至 -3.15`（强暗弯月面）。这解释了为何左右端需要**按流向分侧特征与分侧难例训练**，而非全局常数偏移。

---

## 四、基于真实归档时序 PNG 帧的慢视频与 `LiveBenchGateway` 全链路演练（[live_gateway.py](file:///e:/MCS_QT/backend/campaign/live_gateway.py)）

已用 `private_chip_20261126_chapter4_new_03/capture_30_50_40` 真实归档时序 PNG 帧（`target_0` 相位，按 `host_monotonic_s` 排序抽取 120 帧并沿 `registered_geometry.json` 扶正为 `27×490` 通道条带，合成 80 帧 8 FPS 慢视频 `chronological_preview_slow.mp4`）跑通全部 4 类 campaign runner 与故障注入演练：

| 演练项目 | 结果 | 关键审计证据 |
| --- | --- | --- |
| 双源光学尺度核对 | **演练检出表观 +11.48% 偏差（已由 2026-12-04 标尺修正）** | 当时按名义 `1.725` vs 内壁反算 `1.923 µm/px`（不确定度 `±0.085 µm/px`）；2026-12-04 21:30 标准线性微米尺已实测确认真实尺度为 **`1.6247 ± 0.0029 µm/px`**（真实倍率 `4.247×`） |
| 封存扫描 + 盲选预言机 | **完成 & 安全停泵核验通过** | `50/20` 通过稳态准入（`77.95 µm`, 覆盖 1.0）；保留验证档越权查询被 `PermissionError` 拦截；真实帧中干净放行 15 次、特例唤醒 47 次 |
| 孤立原流量重启 | **完成 & 精准识别原流量重启** | `same_flow_restart = True`, `stop_verified = True` |
| 同起点配对闭环 | **按 P1 门禁如实判不可比** | 因未成滴基线覆盖不足，严格输出 `comparable = False, winner = "incomparable"`（不虚报单边胜率） |
| 长时运行 + 注入遮挡窗 | **零脏帧污染** | 注入的 3 帧全遮挡窗产生 `clean_bypass = 0`，自动静默放弃反馈不误调泵 |
| 停泵核验失败故障注入 | **安全标定失败终态** | `completed = False, stop_verified = False, aborted_reason = "stop_verification_failed"` |
| 原子哈希审计包 | **一次性落盘 7 份 SHA256 文件** | `manifest.json` 绑定 `protocol_sha256`、`git_sha` 与全部 7 个产物哈希 |

同时已在 [live_gateway.py](file:///e:/MCS_QT/backend/campaign/live_gateway.py) 写好面向真机编排服务的生产适配器 `LiveOrchestratorGateway`（不直接碰串口/相机/GUI 线程），上真机时只需对接编排层公开接口即可直接复用同一套 campaign 内核。

---

## 五、对标 *Nature* / *Nature Communications* / *Lab on a Chip* 同类顶刊：我们该如何破局？

调研同类已发表顶刊后，可以看到清晰的竞争格局与我们的真正突破口：

| 标杆工作（顶刊） | 别人做到了什么 | 他们的盲区（也是我们的切入点） | 我们怎么借力并超越 |
| --- | --- | --- | --- |
| **DAFD 1.0 / 3.0**（Lashkaripour 等, *Nature Communications* 2021 & 2024） | 用大规模数据库 + ML 自动设计十字流动聚焦单/双乳液芯片，预测直径与频率 | **开环静态设计**，换片后加工/润湿漂移仍产生显著误差，无实时视觉闭环与非理想廉价泵控制 | 把 DAFD 作为引言核心对比：说明“开环设计预测”与“跨未知芯片原位闭环自主适配”是互补的上下游；我们直接解决**跨芯片部署最后一公里** |
| **Self-Driving Fluidic Labs**（Abolhasani 等, *Nat. Commun.* / *Nat. Synth.*；deMello / Weitz 组闭环微流控） | 昂贵压力泵/高精度光谱 + 贝叶斯优化（BO）自主探索反应或液滴条件 | 通常默认视觉/光谱观测始终有效、且执行器响应理想；未处理**廉价停启泵 + 跨芯片直接迁移尺寸触发负迁移**的问题 | 提炼可跨领域复用的普适定律：**“Transfer Observability Before Physics（先迁移可观测性/测量质量分布，再结合一阶物理趋势原位适配物理映射）”** |
| **SafeOpt / Constrained BO**（Sui 等 ICML 2015；微流控可行域约束 BO） | 在线学习安全/可行边界以避开堵塞或失稳区 | 通常从零学习可行域（冷启动仍需较多探索尝试），未结合**历史跨器件质量先验 + 物理拓扑拒识视觉** | 将“历史测量质量先验 + 物理趋势 Universal Kriging + 明场圆柱透镜连丝门控”统一成一个**理论有闭式表达、硬件成本低、全链路可审计**的闭环范式 |

### 写给 *Nature Communications* 的 3 个最关键破局动作（接下来上真机前/后的发力点）
1. **把这次的两个新发现直接升格为论文核心方法论（不只是工程技巧）**：
   - **发现 A（控制与迁移论）**：揭示并证明了跨芯片低预算探索的**“探索陷阱”** + 局部 GP 的**“平坦均值外推回弹”**，提出**物理趋势 Universal Kriging + 两阶段解耦质量引导**（仅靠第一性原理，最差宽网格工况 `4/21 → 13/21`）；
   - **发现 B（光学与视觉拒识论）**：揭示通用视觉语义头（DINO 整滴裁剪）在跨日偏移和膨大水头连丝上失效的物理原因，提出**明场圆柱透镜亮芯拓扑守卫 + 默认休眠特例复核**（零重训实现 11/11 完整滴保真 + 6/8 连丝拦截 + 97.6% 跨日 TP 保全）。
2. **用你在第 5 点提到的“不同尺寸芯片”把 NC 的普适性彻底坐实**：
   - 等第 4 点（50 µm 芯片主实验 + 离线自由球径物理校准）做完后，只要补 **1–2 片不同通道宽（如 80 µm 或 100 µm）芯片**，用完全相同的 `reconcile_optical_scale()` + 物理趋势解耦框架跑通冷启动多梯级控径，再加离线自由球径 CV 验证，就能堵死审稿人关于“只适用于单一 50 µm 芯片”的最大质疑。
3. **补 1 个小而精的“上游颈部特例复核”训练实验（离线可做）**：
   - 目前物理拓扑门控已拦住 6/8 连丝（剩下 2 个在 `J01` 上属于极弱对比或近界面边缘）；如果你后续补标 30–50 张含明确长丝/半滴/遮挡的原图，把“上游颈部 1.5H 裁剪 + 局部通道归一化”喂给轻量 CNN/DINO 仅在门控唤醒的 3%–7% 候选上复核，Fig. 2 会非常无解。

---

## 六、离线阶段 A 增补交付（路线一 AnomalyDINO、Kymograph、分侧端点 LOCO 与解耦控制器）

1. **路线一单芯片免训练 AnomalyDINO（[per_chip_anomaly_dino.py](file:///e:/MCS_QT/backend/vision/per_chip_anomaly_dino.py)、[evaluate_sjr1_route1_dino.py](file:///e:/MCS_QT/tools/evaluate_sjr1_route1_dino.py)）**：
   - 完全流量无关（任意首个稳定成滴工况即可用 5–10 个干净液滴建本片记忆库，不绑定 `40/20`），采用双视角（液滴主体 + 上游 `1.4H` 颈部）与留一法共形阈值；默认休眠，仅灰区触发唤醒；
   - **直接连丝挑战（留一帧）**：连丝区分 AUC 从旧全局 DINO 头的 **`0.432`（反向）跃升至 `0.977`（颈部）与 `1.000`（联合距离，零重训完美分离）**；
   - **2026-11-05 跨日域偏移**（仅最早 4 帧 10 滴建库）：本体 AUC 从 **`0.172` 拉正至 `0.746`**；路线一休眠合体保住 **97.5% 真滴（275/282）**、拦下 **50% 误检（17/34）**，DINO 唤醒率仅 **7.6%**。
2. **Kymograph 多帧时空守卫（[kymograph_guard.py](file:///e:/MCS_QT/backend/vision/kymograph_guard.py)、[benchmark_sjr1_kymograph_and_controller.py](file:///e:/MCS_QT/tools/benchmark_sjr1_kymograph_and_controller.py)）**：
   - 在真实连续帧 + 注入固定污点测试中，真实运动液滴保留 **15/15（100%）**，静止污点（$v=0$）4 帧预热后拦截 **17/17（100%，零泄露）**。
3. **分侧端点精修严格 5 折 LOCO（[evaluate_sjr1_side_aware_endpoints.py](file:///e:/MCS_QT/tools/evaluate_sjr1_side_aware_endpoints.py)）**：
   - 最差片 `20261126_new` 轴长 P95 从 **20.93% 降至 14.69%**（MAE 4.72→3.84 px），但 4 片小样本拟合导致反向片 `replacement_02` 微退、五片合并 P95 15.40%，暂不切上线默认。
4. **解耦物理趋势控制器产品化（[decoupled_controller.py](file:///e:/MCS_QT/backend/campaign/decoupled_controller.py)）**：
   - 封装为标准 `DecoupledQualityMPCController`，通过配对闭环与遮挡静默演练，达标提速 20 s（73.6 s vs 93.6 s）。
5. **中英文 *Nature* 级在线视觉架构图生成脚本（[render_nature_vision_flowchart.py](file:///e:/MCS_QT/tools/render_nature_vision_flowchart.py)）**：
   - 支持 `--lang en / zh / both` 一键输出 600 DPI PNG、可编辑 SVG 与印刷级 PDF（本机产物位于 `E:/MCS_QT_Data/analysis/sjr1_upgrade_20261201/figures/`）。

---

## 七、本次提交清单与回归测试验证

- **新增模块**：
  - [backend/pid_control/model_library/decoupled_quality_mpc.py](file:///e:/MCS_QT/backend/pid_control/model_library/decoupled_quality_mpc.py)
  - [backend/vision/special_case_gate.py](file:///e:/MCS_QT/backend/vision/special_case_gate.py)
  - [backend/vision/per_chip_anomaly_dino.py](file:///e:/MCS_QT/backend/vision/per_chip_anomaly_dino.py)
  - [backend/vision/kymograph_guard.py](file:///e:/MCS_QT/backend/vision/kymograph_guard.py)
  - [backend/campaign/live_gateway.py](file:///e:/MCS_QT/backend/campaign/live_gateway.py)
  - [backend/campaign/decoupled_controller.py](file:///e:/MCS_QT/backend/campaign/decoupled_controller.py)
- **增量增强**：
  - [backend/vision/calibration.py](file:///e:/MCS_QT/backend/vision/calibration.py)（新增 `OpticalScaleReconciliation` 与 `reconcile_optical_scale()`）
  - [backend/campaign/__init__.py](file:///e:/MCS_QT/backend/campaign/__init__.py)（导出新网关、时序流与解耦控制器接口）
- **离线基准、演练与制图脚本**：
  - [tools/benchmark_sjr1_decoupled_mpc.py](file:///e:/MCS_QT/tools/benchmark_sjr1_decoupled_mpc.py)
  - [tools/evaluate_sjr1_vision_upgrades.py](file:///e:/MCS_QT/tools/evaluate_sjr1_vision_upgrades.py)
  - [tools/evaluate_sjr1_route1_dino.py](file:///e:/MCS_QT/tools/evaluate_sjr1_route1_dino.py)
  - [tools/evaluate_sjr1_side_aware_endpoints.py](file:///e:/MCS_QT/tools/evaluate_sjr1_side_aware_endpoints.py)
  - [tools/benchmark_sjr1_kymograph_and_controller.py](file:///e:/MCS_QT/tools/benchmark_sjr1_kymograph_and_controller.py)
  - [tools/dry_run_sjr1_frame_sequence.py](file:///e:/MCS_QT/tools/dry_run_sjr1_frame_sequence.py)
  - [tools/render_nature_vision_flowchart.py](file:///e:/MCS_QT/tools/render_nature_vision_flowchart.py)
- **新增回归测试与全库验证**：
  - [tests/test_sjr1_upgrades.py](file:///e:/MCS_QT/tests/test_sjr1_upgrades.py)
  - 专项回归（9 个测试文件）：**70 passed**；
  - 全库测试收集（`pytest --collect-only`）：**3,397 tests collected**（零导入/收集错误）。
