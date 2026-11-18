# 共库与私库

模型库的流量校验与当前泵服务共用 `q1_is_strictly_above_q2`，按2026-11-12用户确认的扫描条件接纳30/20，并保留0.2 μL/min编码余量。原图来源、既有质量排除、独立验证和本片输入支持继续由各自的检查执行。

稳态离线控制可显式配置 `response_delays_s`，根据确认的输入队列比较时间常数与纯延迟候选，并在预测中保留尚未到达对象的旧命令。默认时序尖峰复核保留原值及未决原因，连续一致变化可重新接纳。完整目标评价不剔除扰动失败。参数、来源与限制见[稳态私库控制说明](../../../docs/steady_private_control_20261114.md)。

2026-11-14新增`observed_range.py`，在同一芯片和测量定义下分别统计重复单滴范围、
两侧流量档位大值和工况采样均值。原图去重，未采样档间保持未知，重复单滴小值不直接
等同于可持续调节的均值目标。入口及条件换算见
[准确率优先与范围统计](../../../docs/recognition_accuracy_priority_20261114.md)。

## 完整分化控制接入（2026-11-13）

`differentiated_bridge.py`已将本片模型接入实验控制工厂、源窗口反馈和成功事务回读。
桌面私库流程可导入分化采集包、评估并导出v3准备包。跨测量定义使用结构框架和本片增益重学，
已贡献数据的芯片使用排除自身数据的先验，成功适配响应自动回流下一代共库。
接口、复现与误差范围见[完整实现记录](../../../docs/private_chip_complete_offline_20261113.md)。

## 按本片辨识范围运行的v2控制框架（2026-11-13）

`differentiated_dynamics.py`提供独立v2框架。新训练命令默认`--family absolute-v2`，
旧`relative-v1`及其冻结模型继续可读。适配、检查、提案、回流按schema分派；没有更改现有现场控制器。

v2把历史共库范围作为先验来源诊断，本片输入域由本片实际数据决定，同时要求：
输入在本片观测凸包内、原始激励方向和特征可辨识、参数不确定度受限、独立有动作响应通过。
额外检查拟议动作方向经过验证、预测响应符号有足够参数裕度。未知输入域、未激励通道仍拒绝。

响应特征使用绝对工作点的非线性差分，并提供快慢稳定块之和，允许暂态和稳态方向不同。
共享强度和动态候选只由私库采集留出／因果前缀选择，独立检查和查询不选参数。
同采集的共享基准测量误差使用相关高斯似然（相关系数0.5是假设，未称已校准）；
恒定响应的信息量随窗口数有上界，不把重复窗口当新实验。

独立验证必须包含真实流量变化且至少三个有效窗口。原0.03 log RMSE及优于保持基线5%的要求保留。
MPC动作代价按允许步幅归一化；默认预测范围覆盖所辨识慢动态的三个时间常数，限制在60–300秒。
明确提供`horizon_steps`时仍遵守调用者的计算预算。提案始终`execute=false`，不直接写泵。

真实历史配对检查工具为`tools/benchmark_differentiated_repair.py`；
独立解析对象闭环仿真为`tools/benchmark_differentiated_control.py`。
仿真使用轴向像素长度，无物理微米换算，也不代替实机验证。

## 共享动态框架与芯片分化（2026-11-13）

共库产物是`model_generator`，标记必须有私库数据且不支持直接MPC。
预测／提案接口拒绝共库框架和没有适配来源的“本片模型”。
`framework_evolution.evolve_from_sources`把带芯片身份的合格私库响应纳入完整旧训练集，
重学下一代共享先验与动态候选排序；活动独立检查会话继续留出，重复反馈不增加权重。
新框架有父版本，已生成的本片模型继续绑定原版本。
`specialize_chip_model.py evolve`提供独立回流再训练入口和收据。

`chip_specialization.py`把芯片作为独立任务，等芯片／等采集权重拟合共享参数先验；
整片留出比较稳定动态候选。本片独立采集通过既有GaussianBelief更新自己的多维参数，
同时从候选中选择时间常数、延迟和非线性形式。不同来路的连续输入历史保留，
返回初始流量不重置物理动态。不要求与某片历史芯片完全匹配。

`train_shared_framework → specialize_chip → validate_chip → propose_mpc`提供完整离线通路。
验证不改动模型选择；MPC提案仅在同一冻结模型通过独立检查、输入凸包与已激励方向支持时产生。
提案使用已完成尺寸窗口作当前状态偏差校正，预测下一组10秒窗口，输出轴向长度像素；
微米目标必须先经过现有有来源的几何换算。该通路不直接写泵、不改变现场控制器资格。
时间常数等来自有限候选网格，选择结果不等于连续物理参数已精确辨识。

命令入口为`tools/specialize_chip_model.py`的`train/adapt/validate/mpc`，
以及`tools/benchmark_chip_specialization.py`的真实数据整片留出评估。
工具核对来源文件哈希、按测量定义与质量分组，拒绝共享训练芯片／私库检查采集泄漏。
输出拒绝覆盖。私库工作流`specialize_dynamics`可归档模型与检查结果，仍保持正式控制资格分离。
运行示例和已执行结果见[实现记录](../../../docs/shared_prior_chip_specialization_20261113.md)。

## 相似趋势候选（2026-11-13）

`trend_similarity.rank_similar_trends` 支持跨光学测量域的探索匹配：以独立流量节点
划分拟合和检查，校正历史对数长度曲线的正增益与偏置，并与常数基线比较。
返回各候选、支持范围及校正参数；未优于基线的候选仍可用于标明假设的离线仿真，
不会因绝对尺寸无法完全吻合而丢失候选。增益为零的模型不算相似趋势候选。
这些节点来自同一次扫描，不能替代独立整片／会话验证；不据此辨识时间常数或延迟。
此接口不增加合格响应记录、不写库，也不更改 `match_models` 的正式验收条件。


2026-11-12防复发：`survey_archive.archive_reviewed_survey`以
`reviewed_survey_evidence`归档原图索引、人工壁线/端点、诊断与排除记录，核对来源哈希。
本批不合格尺寸明确保留`measurement_accepted=False`和`training_eligible=False`；
允许光学标注研究，禁止据此增加合格直径响应或正式控制模型。
`counterfactual_survey_study`单独保存“假设私库建立成功”的范围和闭环演练，
与实际实验响应、模型版本分开。`summary()`返回这两类归档计数及来源会话数。

2026-11-12采集接入支持核验`source_identity.json`内的计划哈希，以及固定Q2扫描的
`survey_transition`确认记录和阶段实际回读。节点质量排除按源时间区间传播到训练窗口。
新增正向亮度调制光学特征采用独立测量域，按完整采集轮次留出评估，研究模型与候选序列可归档到共库。
同片多轮采集仍按同一芯片组登记，液滴直径和跨芯片迁移资格分别核验。

主界面已增加私库管理与实机准备包入口。通过独立验证的原有模型族可由准备包接入
既有实验预测控制器；启动前复核版本和源文件，正式MPC资格保持原验证要求。
新受控／神经候选仍与此桥接分开，详见
[实机软件接入](../../../docs/private_chip_machine_workflow_20261111.md)。

`models.py`、`storage.py`、`importers.py`负责来源、不可变版本和SQLite共库／私库；
`learning.py`、`evaluation.py`、`bridge.py`负责原模型族匹配、独立核对与实验MPC适配。
字段和采用范围见[模型库说明](../../../docs/model_library.md)。

`daily_identity.py`根据用户关于“基本每天不同芯片”的说明建立带来源的日期芯片任务组，
保留原始编号、同日换片／跨日复用例外及整组留出评测。管理命令为`group-daily-chips`，
当前37条有效响应对应6个候选组；细节见[身份补充](../../../docs/daily_chip_identity_20261111.md)。

## 离线研究分层

| 层 | 模块 | 入口／约束 |
| --- | --- | --- |
| 初始回放与情景对照 | `online_learning.py`、`offline_replay.py`、`offline_control.py`、`offline_benchmark.py` | `tools/benchmark_library_architecture.py`；数据库只读，先预测再揭示 |
| 学习权限与重复任务 | `learning_policy.py`、`reuse_benchmark.py` | `tools/benchmark_private_reuse.py`；独立激励、身份匹配、全任务预算 |
| 物理条件 | `physical_features.py` | SI换算、来源、缺失掩码、测量域和相通道约定 |
| 神经共库先验 | `neural_prior.py`、`research_tasks.py` | 特征与完整高斯先验元训练；独立芯片／来源分离；安全JSON推理 |
| 变化检测 | `change_detection.py`、`change_benchmark.py` | BOCPD递推、CUSUM基线、显式标签误报／检出／延迟 |
| 主动诊断 | `active_design.py` | 有限动作贝叶斯前瞻、未来控制重优化、跟踪／时间／耗液成本 |
| 多阶段控制 | `multistage_mpc.py` | 实际do-mpc／CasADi／IPOPT，9叶情景与非预见性约束 |
| 可恢复私库 | `neural_private.py` | 不可变参数快照、观测与诊断来源；不复用暂态状态、不授予控制资格 |
| 集成评测 | `offline_environment.py`、`integrated_benchmark.py` | `tools/benchmark_six_directions.py`；独立仿真，结束后才释放评分真值 |

安装可选研究依赖使用项目虚拟环境的`pip install -e ".[research-library]"`。
所有开发、测试和脚本也必须使用同一虚拟环境。研究模块不应从前端调用，不构造设备对象，
不得把合成曲线写成真实实验或把研究快照转换为正式控制记录。

神经真实训练入口`tools/train_neural_library.py`要求真实芯片身份、换泵后登记、质量、
原始来源哈希和独立会话；正式验证记录不混入适配。没有足够真实芯片时只能报告合成结果。
完整输入、算法范围、运行和结果说明见[六方向实现](../../../docs/six_research_directions.md)。

## 真实会话审核与候选训练

`session_corpus.py`、`corpus_review.py`核验原图、时钟、确认的泵设置、人工排除和测量质量；
`geometry_recovery.py`只用正式观测前图像提出光学壁线恢复。
`corpus_training.py`、`trajectory_learning.py`连接测量分域、整片留出的实际核／神经先验训练，
保留缺失、未来指令标记和私库因果更新。`recorded_experts.py`保留芯片专家分别预测，证据不足则拒绝归类。

入口为`tools/prepare_recorded_corpus.py`、`tools/train_recorded_corpus.py`、`tools/evaluate_recorded_experts.py`。
本轮审核123个会话，保留37条历史响应，新增6个会话的8个测量视图；拟合12个研究模型和5个专家库。
新光学信号训练不恢复已撤回的物理尺寸或原始采集验收，不改写正式控制模型。
实际数据、结果、局限和命令见[真实数据训练记录](../../../docs/recorded_corpus_training_20261111.md)。

神经训练已补充120／400／1000／2000步各三个种子的实际对照，保留所有候选和原模型；
更多步数下跨芯片误差上升，详见[训练时长检查](../../../docs/recorded_training_extension_20261111.md)。

`regularized_trajectory.py`与`tools/tune_recorded_prior.py`提供训练芯片内整采集验证、
早停、正则化、重启特征消融和贝叶斯／EMA更新选择；不放宽正常推理的整片排除规则。
实际对照补入纯EMA，区分观测平滑与动作响应预测，见[早停及更新方式检查](../../../docs/regularized_recorded_prior_20261111.md)。

`controlled_dynamics.py`及`tools/benchmark_controlled_private.py`增加稳定RC／Hammerstein／Wiener
块模型与少量独立私库采集校准，再预测另一段阶跃；查询阶跃后的观测不进入适配。
保留输入凸包、激励方向、缺测失败和候选归属未决，研究库不替换实时控制器。
结果与DINOv2跨日视觉复核入口见[独立动作与难例记录](../../../docs/controlled_private_action_20261111.md)。

合成对象支持不同参考直径和已稳定起始流量，75 μm只保留为兼容测试默认值。
`tools/benchmark_arbitrary_targets.py`先做目标无关的前向校准及独立节点核对，随后复用每个模型
测试多起点、范围内浮点目标和连续换目标；合成记录不进入真实共库或授予现场控制资格。
条件范围、真实范围的区别及完整结果见[任意目标验证](../../../docs/arbitrary_target_mpc_20261111.md)。
## 2026-11-15 目标停滞恢复

`OfflineSteadyMPC` 持续使用实际确认输入及其后续尺寸进行因果更新。持续停滞时按联合状态不确定度选择相邻已测输入节点，逐步接近并记录有限保持时间。目标接近本片观测极值时允许延长对应极值节点的观察。规划结果的 `target_recovery` 保留每次动作目的、支持域、保持状态和结果，可达性判断同时返回。回归检查包括非单调极小值、多个随机起点、目标变化及输入回读不符。

完整接口和仿真假设见[稳态私库控制](../../../docs/steady_private_control_20261114.md)。
