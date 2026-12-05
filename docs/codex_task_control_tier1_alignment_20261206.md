# Codex 执行指令书：Git 基线上传、控制一区顶刊方案审评、三支柱代码重构与全场景离线仿真收官

- **任务编号**：`CODEX-CTRL-T1-20261206`
- **架构师 / 验收方**：Antigravity (Gemini)
- **执行方**：Codex CLI
- **上位依据**：
  - [AGENTS.md](../AGENTS.md)（最高优先级红线与开发规范）
  - [control_tier1_paper_and_experiment_plan_20261206.md](control_tier1_paper_and_experiment_plan_20261206.md)（当前主用控制方向国外大类一区 Top 论文蓝图与务实方案）
  - [restart_predictive_control_20261111.md](restart_predictive_control_20261111.md)、[diameter_mpc.md](diameter_mpc.md)（已有停启恢复残差与预测控制模块）

---

## 零、全局不可逾越红线（全程逐项核验）

1. **零硬件操作**：全程严禁连接或操控真实相机、TS 注射泵或任何串口设备（所有验证均在离线/离屏环境执行）。
2. **环境约束**：所有 Python 与 `pytest` 命令必须通过项目虚拟环境 `.venv\Scripts\python.exe` 执行，且设置 `$env:QT_QPA_PLATFORM = 'offscreen'`；PowerShell 5.1 严禁使用 `&&`/`||`。
3. **只读保护**：
   - 严禁修改或覆写 `E:\MCS_QT_Data\recognition\default.json`（执行前后均须核验其 SHA-256 仍为 `64a368a77dc610f001d08ad6b6dced7dc062bc0cd6e8bcbbda6f56963bed94fc`）；
   - 严禁覆写 `E:\MCS_QT_Data\analysis\` 下任何已有历史分析目录，本轮新产物必须全部写入独立新目录 `E:\MCS_QT_Data\analysis\control_tier1_sim_benchmark_20261206\`。
4. **物理诚实原则**：在批次一多档观察区真机标定尚未完成前，代码中 `physical_diameter_validated` 默认必须保持 `False`（仿真与条件物理模型须显式标明 `simulation_only` / `provisional_blur_physics`，绝不虚报真实物理已验收）；保留完整失败、未决与最差片分母。
5. **流率与安全不变量**：所有控制路径（请求、TS 泵编码、回读三处）必须严格保持 `Q1 > Q2` 且 `Q1 - Q2 >= 0.2 µL/min`；单管氟化油仿真必须严格扣除 `150 µL` 停机安全底线。

---

## Phase 0：既有成果安全审核、Git 提交与远程推送（必须最先完成！）

在改动任何一行新代码之前，先把当前 `sjr1` 分支截至 2026-12-06 已验收的全部代码、测试、工具与文档打成干净的里程碑基线并上传至 `origin/sjr1`：

1. **提交前全量体检**：
   - 检查 `git status -sb` 与 `git diff --stat`，确认暂存区只包含受控源码（`backend/`、`frontend/`、`tools/`、`tests/`、`docs/`），**绝不包含** `.venv/`、`output/`、临时日志、大型媒体/视频、模型权重 `.pt/.pth`、缓存或个人隐私密钥；
   - 核验 `E:\MCS_QT_Data\recognition\default.json` SHA-256 未变；
   - 运行核心冻结专项测试，确保待提交基线 100% 通过：
     ```powershell
     $env:QT_QPA_PLATFORM = 'offscreen'
     .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider `
       tests/test_hotfix_blur_physics_20261205.py `
       tests/test_offline_compatibility_20261205.py `
       tests/test_offline_sprint_20261205.py `
       tests/test_chapter3_local_mpc.py `
       tests/test_sjr1_upgrades.py
     ```
2. **提交与推送**：
   - 将当前全部已审核的改动与新增文件提交到 `sjr1` 分支（提交说明清晰概括：Route 1 视觉升级、P0 稳健线性壁线门禁、80 µs 运动拖影物理计量、摊薄耗油学习曲线与控制一区顶刊方案定稿）；
   - 执行 `git push origin sjr1`（**严禁 `--force`**）；
   - 若因网络/SSH 鉴权导致 `git push` 失败，**立即如实汇报错误并停止**，不得绕过权限或跳过基线上传直接改代码；
   - 推送成功后记录基线 commit SHA 及干净的 `git status -sb`，再进入 Phase 1。

---

## Phase 1：以 *IEEE TIE / IEEE/ASME T-MECH / IEEE TII* 苛刻审稿视角独立审评新版方案

精读 [control_tier1_paper_and_experiment_plan_20261206.md](control_tier1_paper_and_experiment_plan_20261206.md)，并交叉核对仓库现有控制与视觉代码（`backend/campaign/decoupled_controller.py`、`backend/campaign/chapter3_controllers.py`、`backend/campaign/runners.py`、`backend/pid_control/restart_response.py`、`backend/pid_control/adaptive_predictive.py`、`backend/pid_control/predictive_feedback.py`、`backend/vision/plug_geometry.py`、`backend/vision/rectified_measurement.py`）：

- 产出独立审评文档 `docs/control_tier1_peer_review_20261206.md`，内容必须包含：
  1. **审稿人视角的拒稿/大修隐患清单（按严重度 P0/P1/P2 分级）**：逐项指出论文宣称与现有代码之间的脱节处（例如当前 `DecoupledQualityMPCController` 尚未接入 `RestartResidualModel` 双阶段恢复曲线、尚未实现三态长丝容错监控状态机、缺少递归可行性与 ISS 理论证明、缺少多台阶与参数失配敏感性仿真、基线公平性细节等）；
  2. **代码-公式-论文一致性映射表**：明确论文 Section II / III / IV 的每一条公式与算法步骤在代码中的唯一对应模块与类；
  3. **离线可彻底补齐项 vs 必须等待真机批次一/二补齐项的严格边界划分**（绝不混淆离线仿真与真机实测结论）。

---

## Phase 2：三支柱代码一体化重构（让仿真与未来真机共用同一套核心代码）

消除此前 `restart_response.py / predictive_feedback.py` 与 `campaign/decoupled_controller.py / chapter3_controllers.py` 之间的割裂，在不破坏现有公开接口与历史回归测试的前提下，完成以下核心改造：

### 2.1 支柱 ① 对接：统一视觉计量契约 + 容错监控状态机
- **统一物理等效换算接口**：在 `backend/campaign/` 侧对接 `backend/vision/plug_geometry.py` 的运动拖影 + 油膜等效换算函数（保留 `volume_correction_factor`、`exposure_s`、`slip_ratio_kappa`、`physical_diameter_validated` 元数据，未完成真机标定前 `physical_diameter_validated` 严禁默认为 `True`）。
- **实现 `FaultTolerantSupervisoryGate`（容错监控状态机）**：
  - 任何帧/窗触发**长丝/射流、20 s 光路遮挡、低覆盖、壁线偏心（`precheck_wall_centering() != "centered"`）或静止污点告警**时，**强制切断该窗尺寸进入 MPC 偏差观测器与私库模型更新**；
  - 区分并可审计地处理三类长丝事件：
    1. **探索建库期稳态确认长丝**：将该 `(Q1, Q2)` 登记为确认失稳边界并更新可行域，规划器按先验安全地图切向安全方向候选档；
    2. **刚停启恢复窗内的瞬态长丝**：静默等待恢复窗口结束（`restart_transient_hold`），禁止二次盲目停泵；
    3. **稳态保持期突发持续长丝（连续 $K_{\text{fil}}$ 窗确认）**：最多允许受控尝试退回已证实安全锚点核验 1 次；若回退锚点仍持续长丝，则触发 `safe_stop_required`（强制安全停机并保留完整原图与失效审计记录）。

### 2.2 支柱 ② + ③ 合体：`PriorGuidedRestartMPCController`（统一核心控制器）
- 在 `backend/campaign/` 既有 `CampaignController` 协议下，构建或升级统一控制器（兼容现有调用方，不破坏 `DecoupledQualityMPCController` 与 `chapter3_controllers.py` 已有测试），真正把三大机制无缝融合：
  1. **历史可观测性先验快速建私库（1–2 锚点热启动）**：利用历史芯片解耦的可观测性质量概率先验 + 无量纲 $\ln(Q_1/Q_2)$ 物理趋势斜率，在新芯片仅采 1–2 个锚点时迅速建立带不确定性边界的初始稳态模型 $D_{\text{ss}}(Q_1, Q_2)$ 与安全权限边界 `TargetAuthority`；
  2. **双阶段停启恢复残差预测与稀疏事务代价**：显式集成双阶段恢复模型 $r(t) = A_1 e^{-t/\tau_1} + A_2 e^{-t/\tau_2}$（支持与 `backend/pid_control/restart_response.py` 复用核心数学定义），在每次规划时同时评估**保持分支（$u_{\text{hold}}$，零停启代价）**与**可行调泵分支（计入真实停启事务惩罚 $\lambda_{\text{tx}}$ + 未来恢复暂态积分 + 低耗油比 $\lambda_{\text{oil}} (Q_1/Q_2)$ 偏好）**，严格满足 TS 泵编码量化与三处 `Q1 - Q2 >= 0.2 µL/min`；
  3. **在线偏差观测与有界自适应修模**：待停启死区与恢复窗口通过且视觉门控放行后，由标量卡尔曼偏差观测器 + 投影有界增益更新实时吸收初始私库建模误差与缓慢漂移，用极少次微调钉死目标，同时在进入目标带且无持续偏差时静默保持；
  4. **域外目标安全拒接与动态多台阶目标切换**：原生支持运行中动态更新参考目标序列（多台阶跟踪 `set_target()` / `ReferenceSchedule`），目标超出本片已证实安全权限边界时返回 `out_of_domain_rejected` 且 0 调泵。

### 2.3 统一 5 臂公平对比接口 + 未来实机就绪入口
- 在同一协议与接口下提供 5 组完全公平、共享同一视觉门控（除专门对比无门控故障场景外）与同一物理约束的控制器臂：
  1. `open_loop`：固定经验流量开环基线（取历史芯片平均映射流量）；
  2. `discrete_pi`：IMC 整定传统离散 PI（含/不含重启恢复补偿对照，沿用并对齐 `CalibratedPIController`）；
  3. `standard_mpc`：消融版标准 MPC（保留基本预测控制框架，**关闭停启恢复残差 $r(t)$ 与停启事务惩罚**）；
  4. `no_prior_mpc`：无历史先验冷启动的停启恢复 MPC（中性质量先验 `0.5`、无历史趋势先验）；
  5. `proposed`：完整三支柱架构（容错视觉门控 + 历史先验热启动 + 双阶段停启恢复残差稀疏自适应 MPC）。
- 新增/对齐统一实验运行入口 `tools/run_control_tier1_experiment.py`（默认仅支持离线/录制帧 dry-run 仿真，预留清晰的真机网关注入接口以便批次一标定完成后零改动接实机），并覆盖多台阶轨迹、遮挡注入、域外目标拒接与全分母审计落盘。

---

## Phase 3：补齐控制一区理论证明与自动化数值核验（堵死“无理论分析”拒稿点）

编写独立、严谨、可直接用于论文 Section III 的数学分析文档 `docs/control_tier1_theory_and_stability_20261206.md`，**严禁出现与代码脱节的“纸面假设”**：

1. **统一符号与混合动态数学模型**：给出与代码完全一致的离散采样、五阶段停启死区、双阶段恢复残差 $r(t)$、编码量化集合 $\mathcal{U}_q$、三处流量安全约束、视觉容错门控指示器 $\gamma_k \in \{0, 1\}$ 及卡尔曼偏差估计方程；
2. **Proposition 1（递归可行性与非 Zeno 稀疏停启保证）**：
   - 证明保持分支 $u_{\text{hold}} \in \mathcal{U}_q$ 在所有合法运行状态下恒可行，从而严格保证有限时域优化的**递归可行性（Recursive Feasibility）**；
   - 结合最小响应等待死区 $T_{\text{dead}}$ 与正停启事务代价 $\lambda_{\text{tx}} > 0$（触发门槛），给出任意有限运行时间 $[0, T]$ 内停泵重启次数的显式解析上界（严格无 Zeno 抖振）；
3. **Theorem 1（有界测量与建模残差下的闭环输入到状态终态有界稳定 ISS）**：
   - 在有界视觉测量误差 $|e_m| \le \bar{e}_m$、有界恢复模型失配 $|\Delta r| \le \bar{e}_r$、有界缓慢漂移以及投影有界增益估计下，严格推导卡尔曼偏差估计误差收缩率与闭环跟踪误差的终态不变集显式上界；
   - 如实写明每条假设的物理边界与失效条件（例如当持续长丝或极端漂移超出安全域时，由容错状态机触发安全停机而非硬证稳定）；
4. **代码自动化数值核验**：在测试与基准脚本中实测并输出每条理论条件的数值检验报告（如 100% 递归可行率、实测观察器收缩系数 $\rho < 1$、实际停启次数严格小于理论非 Zeno 上界、实测稳态误差包络与理论 ISS 界对比）。

---

## Phase 4：全场景高保真离线仿真基准跑透（先彻底跑通离线，再做真机）

编写可复现的离线基准脚本 `tools/benchmark_control_tier1_sim.py`，将全部结果写入新目录 `E:\MCS_QT_Data\analysis\control_tier1_sim_benchmark_20261206\`（含 `report.md`、`summary.json`、逐案次 CSV、高清出版级对比图 PNG 以及覆盖全部输入/代码/输出 SHA-256 的 `manifest.json`）：

### 高保真被控对象要求（杜绝“拿控制器自己的模型去考控制器”的同源作弊！）
- 从已验收历史换泵后真实芯片曲线库抽取独立测试芯片群（严禁数据泄漏：测试芯片绝不进入该折历史母库先验！），并额外构建跨片偏移合成压力群；
- 仿真被控对象必须包含**独立于控制器名义模型的真实物理失配**：
  - 真实非线性流体稳态曲面（含个体芯片截距/斜率偏移）+ 低/高 $\phi$ 真实长丝/射流概率边界；
  - 五阶段停启物理时间表 + 双阶段恢复脉冲（幅度与时间常数与控制器名义值存在刻意失配）；
  - 真实 TS 泵流量编码量化、`Q1 - Q2 >= 0.2 µL/min`、单管 `1 mL` 油量消耗扣减与 `150 µL` 安全底线；
  - 真实量级视觉观测噪声（结合已测 `80 µs` 拖影物理换算量级与历史窗口噪声）；
  - 可编程事件注入：20 s 光学遮挡、域外目标指令、重启暂态短时长丝、稳态突发持续长丝、以及接入 12-04 真实壁线偏心故障窗检查。

### 必跑 4 大控制顶刊标准仿真场景
1. **场景 A（跨未知芯片定值拉齐，5 臂全量同台对照）**：
   - 多片存在个体偏移的独立测试芯片统一跟踪同一物理目标直径（如 `58.0 µm`，多种子重复）；
   - 汇总每臂：主动达标保持率、上升/调节时间 $t_s$、稳态 MAE / RMSE、最大超调量、探索尝试数、确认停泵重启次数 $N_{\text{restart}}$、全过程累计耗油量 $V_{\text{oil}}$（含按芯片配对差值与 95% CI、最差芯片表现）。
2. **场景 B（单管 `1 mL` 油内多台阶动态参考跟踪，5 臂对照）**：
   - 在单管可用油量（`≤ 850 µL`）内连续执行 3 台阶参考轨迹（如 `62.0 → 54.0 → 58.0 µm`，按当前芯片真实物理范围自动缩放并封存）；
   - 输出高清出版级多子图时间轴对比（参考轨迹、真实球径、视觉观测球径、离散泵输入阶梯 $Q_1/Q_2$、停启事件标记与累计耗油曲线）。
3. **场景 C（强扰动与容错监控状态机闭环压力测试）**：
   - ① 稳态期 `20 s` 光路遮挡：对比“无视觉门控标准 MPC”与“本文容错门控架构”（验证本文 `0` 误调泵、撤开自动恢复）；
   - ② 域外目标安全拒接（验证 `0` 调泵、`out_of_domain_rejected`）；
   - ③ 重启暂态短时长丝（忍住不二次停泵、自动恢复）vs 稳态突发持续长丝（受控退回安全锚点核验并在持续失效时触发 `safe_stop`）；
   - ④ 串联 12-04 真实壁线偏心故障窗复核（验证 `100%` 门控阻断、控制器 `0` 误动作）。
4. **场景 D（鲁棒性、参数敏感性、Pareto 权衡与计算实时性评估）**：
   - **恢复模型失配扫描**：在被控对象恢复幅度与时间常数失配 `0%, ±15%, ±30%` 与视觉噪声增大 `1×, 2×, 3×` 下评估性能退化曲线；
   - **权重 Pareto 扫描**：扫描事务惩罚 $\lambda_{\text{tx}}$ 与耗油权重 $\lambda_{\text{oil}}$，绘制“稳态跟踪精度 vs 停启次数 vs 总耗油”的 Pareto 权衡图；
   - **理论 ISS 上界与实测包络对照图**（直接对应 Phase 3 数值核验）；
   - **实时计算耗时统计**：实测控制器单步决策耗时（均值、P95、最大值 ms），证明对 10 s 控制周期与实时闭环具有充足算力裕度。

---

## 五、回归测试、验收交付与提交纪律

1. **新增自动化测试**：新增 `tests/test_control_tier1_architecture_20261206.py`，全面覆盖容错监控状态机（探索长丝 / 重启暂态长丝 / 稳态持续长丝 / 遮挡 / 偏心）、`PriorGuidedRestartMPCController`（先验初始化 / 双阶段恢复 / 多台阶 / 域外拒接 / 流量编码与 `Q1 - Q2 >= 0.2`）、理论数值核验与离线基准冒烟测试。
2. **全量回归**：
   - 运行本次新增专项测试 + 原冻结专项测试；
   - 运行完整全库回归 `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider`（`$env:QT_QPA_PLATFORM = 'offscreen'`），要求 **0 失败**。
3. **第二次提交节奏控制**：
   - **Phase 0 完成后立即 `git commit` 并 `git push origin sjr1`**（完成用户要求的历史基线上传）；
   - **Phase 1–4 完成后先暂不 push**，完整汇报所有产物路径、关键量化指标对比表、理论核验结论、manifest SHA-256、测试结果及 `default.json` 哈希校验，等待架构师（Antigravity）独立审图、审理论证明、审 diff 并复跑测试验收通过后，再统一提交推送本轮重构成果！
