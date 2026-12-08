# 控制一区方案与冻结基线的独立审评

审评基线 `55bd7d64fbf8fca4778b53c82d21e328a7cd6157`。对象为 2026-12-06 方案、基线代码、既有离线记录及冻结任务书。以下是从三种期刊视角形成的一份审评意见。期刊范围用于判断论证重点，投稿决定与分区认定由相应机构负责。

TIE 的主要说服力取决于低成本执行器、视觉计量与故障行为均有独立实验可追溯。T-MECH 应突出停写启事务、流体恢复、观测窗口与机电闭环的因果一致性。TII 的核心证据是按整片留出的可迁移性、对数据缺失及时序错误的防护、对照组可比性及实时实现。若按基线现状投稿，建议大修。[IEEE IES 期刊范围](https://iten.ieee-ies.org/externalrssfeed/2024/call-for-nominations-for-open-editor-positions-deadline-5-june-2024/) · [IEEE/ASME T-MECH 范围](https://technav.ieee.org/topic/ieee-transactions-on-mechatronics/)

## 主要问题

| ID / 级别 | 主张定位 | 冻结基线证据与审稿问题 | 解除条件 |
| --- | --- | --- | --- |
| P0-1 | II，80 µs 去拖影和油膜体积换算可供物理球径反馈 | `plug_geometry.py` 有拖影、截面和球径函数，`live_gateway.py::plug_lengths_to_conditional_diameters_um` 只做条件换算。首个 50.51/20 配对亦有壁线争议。缩短运输延迟的论断需要时标实测，体积精度需要独立球径参考。 | 统一计量元数据和来源约束。片 2 用 30/50/60 拟合，40 留出，70 验证射流边界。报告独立片盲测、区间和失效分母。 |
| P0-2 | II，长丝三种上下文及测量污染隔离 | `WindowObservation.is_valid` 按聚合标签和覆盖筛查，`runners.py::_run_single_closed_loop_arm` 会跳过无效窗，`chapter3_runtime.py::accepted_window` 仍允许阈值以下的混合窗。状态机若收不到拒绝窗，就无法计数或处理持续长丝。 | 所有窗进入监督层，只有批准窗进入数值更新。复核探索边界、恢复静默、一次回锚和停机的完整动作序列。历史偏心窗及静止污点独立计数。 |
| P0-3 | III，统一模型对每次停启的双指数恢复重计价 | `RestartResidualModel` 已被 `PredictiveFeedbackController` 复用，`DecoupledQualityMPCController` 和 `FixedModelMPCController` 走另一路径，恢复等待与双指数代价缺少联动。 | 在同一 `CampaignController` 中用已确认事务计算历史残差，以各编码候选计算未来残差并逐项计价。共享执行端验证。 |
| P0-4 | III，递归可行性和 ISS | 基线有目标权限、可达流量与响应死区，缺少同一闭环下的证明对象和数值前提。正惩罚不能单独推出停启次数上界。任意长遮挡与漂移也不能保证观察器持续收缩。 | 证明正常运行域中的保持分支、显式最小时间间隔和聚合计数上界。给出被接受观测次数上的收缩式，并明确有限失窗、增益误差、目标可达性和停机退出条件。 |
| P1-1 | III，1–2 锚点热启动，III–IV 跨片省油 | `physics_trend_belief`、`TransitionReference`、历史质量先验已存在。归档轴向 L/W 与物理 µm 标定分开。最近扩库的固定留出结果未显示联合命中或估算油量进一步改善。 | 固定按芯片排除训练源，冻结共享采样预算，并同时提供冷启动消融、负迁移个案与全分母。说明 69.4% 是何队列、预算、指标及基线下的归档重放差值。 |
| P1-2 | IV，五臂的核验停启、达标与油量 | `CalibratedPIController`、标准 MPC 和稀疏 MPC 已有调用协议，但固定目标的旧比较缺少共用多台阶日程、统一监督与同案随机输入。确认停启不能以建议动作代替。 | 各臂共用初值、预算、流量网格、门控及同种子噪声。记录真值与观测、实际确认事务、持续达标和未达标、估算耗油与安全余量。 |
| P1-3 | IV，鲁棒与实时性 | 既有回放与单项比较可复用，尚不能支持独立被控对象的 ±30% 恢复错配、噪声放大、Pareto 与实时尾部耗时。 | 将真实档表与控制器历史先验逐折隔离。独立设置非线性、恢复失配与噪声，报告最差芯片、失效案次、参数网格和 P95/最大耗时。实机还需时间分解。 |
| P2-1 | II/IV，精度与耗油用语 | 误差小于 2% 与小于 1–2 µm 是不同阈值，例如 58 µm 的 2% 为 1.16 µm。`(65/50)^3=2.197`，体积跨度计算一致。单层芯片的观察区截面积比为 `(430×50)/(50×50)=8.6`，运输延迟还依赖路径长度和速度。 | 分别登记绝对和相对验收口径、窗平均与运输延迟、油量积分估算及实机标定来源。 |
| P2-2 | I/IV，比较文献与发表范围 | 引文主题、样本规模、成功定义与停启硬件背景需要用原始来源说明。方案中多臂的数字也有四臂和五臂两种口径。 | 统一五臂主表和指定故障无门控对照，按来源限定历史比较，不以期刊范围证明方法新颖性。 |

## Section II–IV 代码与公式映射

| 章节和符号或步骤 | 冻结基线对应点 | 对齐所需接口 |
| --- | --- | --- |
| II，停机、写参、启动与五个事件时标 | `campaign/models.py::PumpTransactionRecord`，`campaign/live_gateway.py::LiveOrchestratorGateway.apply_flow` | 一条事务记录作为预测、计时、计次和落盘的共同事实 |
| II，$U=Q/(WH)$，$L=L_{app}-\kappa UT_e$，$V=c A_{eff}(L-W/3)$，$D=(6V/\pi)^{1/3}$ | `vision/plug_geometry.py::motion_blur_compensated_plug_length_um`、`equivalent_sphere_diameter_px` | 统一 campaign 换算契约，保留曝光、滑移、体积修正和计量资格 |
| II，颈部连通/遮挡/壁线与门控 $\gamma$ | `vision/special_case_gate.py`、`vision/rectified_measurement.py::precheck_wall_centering`、`campaign/models.py::WindowObservation` | `FaultTolerantSupervisoryGate` 汇合逐窗证据并输出状态、动作和测量权限 |
| III，$p_{obs}(u)$、$\ln(Q_1/Q_2)$、锚点与 $D_{ss}$ | `model_library/decoupled_quality_mpc.py::physics_trend_belief`、`TransitionReference`，`campaign/decoupled_controller.py::TargetAuthority` | 条件锚点、独立先验和有界增益进入同一模型，仍须本片权限 |
| III，$r(t)$、黄金时钟和 $J(u)$ | `pid_control/restart_response.py::RestartResidualModel`、`pid_control/predictive_feedback.py::_solve` 与 `campaign/decoupled_controller.py::propose` 分属旧实现 | 共享双指数定义，统一在一处规划保持和编码调整分支 |
| III，$\mathcal U_q$、移动限制、安全和回读 | `campaign/chapter3_runtime.py::encoded_flow`、`request_encoding`、`transaction_error` | 入口和可插拔网关同时校验，保存拒绝原因 |
| III，偏差估计、投影、参考切换 | `pid_control/predictive_feedback.py::ResidualFeedbackSettings`、`pid_control/adaptive_predictive.py::AdaptivePredictiveMPC`，旧 campaign 无动态参考 API | 同一观测器与 `ReferenceSchedule`，推导对象须与实现一致 |
| IV，五臂、多台阶、失配与数值核验 | `campaign/chapter3_controllers.py`、`campaign/runners.py`、`tools/benchmark_chapter3_local_mpc.py` | 统一运行接口和独立 plant 基准，逐案留痕、发布高分辨率轨迹和统计 |

## 证据边界

本轮离线可核验门控与恢复状态、档位和预算不变量、先验与留片隔离、对照公平性、条件稳定界和模拟闭环性能。批次一需独立获得等效球径的物理准确性、帧到控制的延迟及观察区盲测证据。批次二需在新芯片确认安全可达范围、20 秒遮挡的真实恢复、停启计时和读回、跨片精度与低耗油效益。三种期刊视角下，模拟结果和标定后的真机结果应分别出现于证据表。
