# backend/pid_control

本目录用于 PID 反馈部分。

芯片专属 v3 动态模型新增本片校准来源内部的连续时间常数／延迟细化，仍需重新通过独立变化验证。
完成动态复核的模型按“目标尺寸、名义动作数、Q1/Q2”顺序反解工作点，持续有效观测与额外纠偏分开计数。
旧冻结模型保留原策略；启用依据、暂态误纠偏修复、双输入边界与离线复核见
[私库MPC优先级](../../docs/private_mpc_priorities_20261116.md)。

2026-11-16：`control_audit.py`只读区分观测、提案、确认调流、拟合尝试及实际采用的模型参数版本。
实验入口保存实际控制器身份、私库来源、候选与提交状态；事务失败也保留未提交提案。
`tools/audit_control_path.py`可核对已有日志，缺失证据保持未知。共同先验自适应与芯片专属控制分别评价，
路径核对、失败原因和离线证据见[控制失败审计](../../docs/control_failure_audit_20261116.md)。
在线基线的六个周期可采用完整周期内的独立采样窗口。`settled_response._window`分别核对
完整10秒周期的连续性与实际采样起止，采样窗口要求覆盖两端、最大源间隔0.5秒及至少每秒一帧。
短采样窗口至少2帧，维持六周期、同工况、有效比例、CV及漂移要求。
MPC预测积分采用真实采样起止，泵命令的完成时间由实际回读确认记录。

稳态离线`OfflineSteadyMPC.plan_for_flow/plan`可显式传入`measurement_std_log`（0.003–0.5）。
自适应观察器以它作为当前光学测量噪声下限，影响状态更新、时序复核和稳态误差证据；
连续读数安静时也不消除该下限。下一次省略该参数即恢复既有噪声估计。
没有测量时继续调用`hold_for_flow`；该接口不把预测值当作图像测量，也不改变硬件执行资格。

`target_scope.py`提供当前模型的条件目标范围查询，区分目标中心可覆盖、仅容差带重叠及超出当前模型。
`tools/benchmark_arbitrary_targets.py`先做目标无关的私库前向拟合与独立节点验证，再比较不同直径尺度、
不同起点和连续浮点目标；每个芯片模型复用于所有请求，目标不参与校准。名义范围不等于实机已验证范围。
接口、范围含义与结果见[任意目标MPC验证](../../docs/arbitrary_target_mpc_20261111.md)。

`offline_recovery.py`提供显式离线的持续失配诊断：角点稳态停滞后，在预算内选择单轴节点、
冻结候选并以不同节点验证，随后将局部预测限制在测过的一维路径内，交回既有MPC求解。
诊断动作与生产动作分别记录，未确认事务、弱响应、验证失败及超时不能授予新模型。
入口为`tools/benchmark_production_band.py`的数值`recovery`配置，支持`--cases-file`登记压力场景。
该路径尚未接入实机运行器，流程、预算和配对结果见
[局部MPC恢复](../../docs/diagnostic_recovery_mpc_20261111.md)。

`adaptive_predictive.py`提供离线自适应MPC，周期反馈可更新预测模型的增益倍率与时间常数，
随后由现有SLSQP求解器重新规划。时序检查、参数更新记录和独立对象闭环对照见
[反馈参数学习](../../docs/adaptive_predictive_mpc_20261111.md)。
`tools/tune_adaptive_predictive.py`提供两轮开发场景参数搜索，冻结候选后使用独立种子与保留场景复核。
本轮覆盖21组设置、147次闭环运行，结果包含保持失败、完整决策耗时及辨识内核配对计时。

重启恢复模型新增双阶段残差与周期均值积分，可与有界参数学习共同使用。
实验入口可加载审核的`--restart-model`，并显式设置`--transaction-penalty`。
目标到达／保持核验、拟合输入、相同预测网格对照与失败记录见
[重启预测与目标控制](../../docs/restart_predictive_control_20261111.md)。

相对直径范围可通过实验入口`--target-relative-tolerance 0.05`启用，
`--relative-zone-fraction 0.8`为预测保留边界余量。周期反馈更新模型，MPC统一求解流量，
计划同时记录Q1/Q2、油水流量比与总流量。长期产出评价与本轮参数对照见
[允许范围内的稳定产出](../../docs/production_band_mpc_20261111.md)。

## 共库模型族与芯片私库（2026-11-10）

`model_library/`保存来源明确的响应实验、模型族和芯片私库，支持整会话匹配、
少量实验的整体增益校准、独立验证、节点建议及版本化回流。管理入口为
`tools/manage_model_library.py`，默认数据库遵循`user_data_dir()`，不写源码目录。
`model_library.bridge.create_private_controller()`连接现有实验MPC与在线模型观察器，
优化计划及实际回读同时受共库/私库支持域和已激励输入方向约束。
实验运行器可显式选择`--private-context`；正式前端资格保持。
原始历史与失败记录保留，未知芯片身份不按日期补造，独立验证数据不参与候选选型。
字段、命令和采用范围见[共库与私库说明](../../docs/model_library.md)。

新增纯离线入口`tools/benchmark_library_architecture.py`，只读共库并冻结源码与数据，
比较带先验系数学习、倍率／残差基线、CUSUM变化提示、主动节点以及单模型／少情景MPC。
真实历史按日期训练、逐箱揭示；合成对象与控制器分离，不加载设备服务，不写模型资格。
数值定义、完整反例和开销见[离线架构对照](../../docs/offline_library_architecture.md)。
新增`tools/benchmark_private_reuse.py`比较学习权限、按需诊断与多任务私库复用，
不读写真实模型数据库。BOCPD递推、身份匹配规则及各论文尚未实现的部分见
[论文对应与私库复用](../../docs/private_reuse_offline.md)。
六方向完整研究入口为`tools/benchmark_six_directions.py`：包含神经特征／先验元训练、
实际do-mpc两层场景树、BOCPD标签对照、SI物理特征、贝叶斯主动实验和不可变私库快照。
真实登记清单可经`tools/train_neural_library.py`训练独立研究先验；它拒绝未知身份、
未登记换泵来源与训练／核对芯片交叉。可选依赖、输入结构和实现边界见
[六方向离线实现](../../docs/six_research_directions.md)。

## 相关式预测与残差反馈（2026-11-09）

`PredictiveFeedbackController` 把历史稳态Q1/Q2相关式和动态tau/delay先验分开加载，
保留每条成功回读的实际流量及提交时刻。预测包含已下发但尚未充分响应的命令；
用对应10秒图像周期的预测均值比较实测均值，PI补偿预测残差，不重复积分泵滞后期间的
目标误差。有效周期的液滴CV较大时仍可更新均值反馈，重启排除期单独标记。
目标函数采用区间跟踪，默认内部区间为配置容差的一半（±1μm验收对应±0.5μm内部带）；
整条预测都在内部带内时优先零动作，预计越界则仍提前调节，观察器在保持时继续更新。
该余量是工程设置，未宣称统计覆盖率。配对仿真和仍待实施的优化见
[区间控制比较](../../docs/zone_tracking_20261109.md)。

实验脚本 `tools/run_live_historical_mpc_trial.py` 默认选择 `predictive-feedback`；
原实验控制器可用 `--controller mpc` 等选项显式选择。正式前端控制器未切换。
新模式使用声明的Q1/Q2全域及比例、总量、单步约束，40/20不再因旧数据凸包被排除。
这表示允许域内试验，不表示整个域都能稳定形成目标尺寸。

新增监督残差训练入口 `tools/train_control_residual.py`，按日期前向训练比较正则化
回归和小神经网络。可用 `--residual-model` 显式加载数值JSON；仅对已训练的10/30秒
时域给有界增量，每次预测增量上限0.1μm，训练标签的EMA基准与PI补偿对齐。
该模型不是强化学习策略，也不自动替换正式模型。

基线及最终结果仍需独立六周期核验；原泵事务、读回、累计耗液、STOP和异常停机
路径保持。5秒重启排除和事务时长是显式先验，未被宣称为实测泄压恢复时间。
2026-11-10用户将本轮实验稳态综合CV上限从5%调整为10%。实验运行器的基线、
最终窗口与控制器的六周期输入复核共用该上限；计划和窗口证据记录实际阈值。
六个连续完整周期、无效比例≤10%、中心漂移及目标±1μm判据仍分别核验。
正式前端的模型资格与测量门槛不受此实验参数调整影响；既有结果保留原判定，
新阈值的离线复核另行注明，不回写为当时已通过或已完成控制。
新模式默认不设置固定调流次数上限；`--max-search-moves`仅用于显式指定事务预算，
时间、累计耗液和实际确认余量仍独立核算。旧诊断模式保留旧次数限制。
`--controller workpoint-mpc`新增自动交接：
先用本次合格稳态窗口更新全域选点，再在实测中心进入目标带后交给预测反馈；
交接沿用实际工作点，不写泵、不回到50/20，重建锚点并等待新源周期。
显式限定次数时搜索为跟踪预留一次事务；未找到合格点时明确记录未交接。
该模式显式选择，尚无新实机结果。模型范围和事务行程审计只描述模型预测，
不作为实际不可达结论，详见[实机入口修正](../../docs/workpoint_handoff_20261109.md)。
实现、真实历史复核及独立仿真结果见
[优化记录](../../docs/predictive_feedback_optimization_20261109.md)。

2026-11-10：新增数值`--control-profile`，在接近阶段沿用基线参数，三次有效观测
入带后使用离线选出的跟踪参数；目标改变恢复接近阶段。工作点交接后可直接使用跟踪参数。
配置里的`global_workpoint_search`可启用非凸相关式的多起点终端目标区间搜索，预测时域
覆盖后续动作与惯性响应。求解失败仅能使用重新核验约束的可行初始计划，错误及采用
初始计划的状态单独记录，不把它报成优化收敛。
已回读的泵参数可用于纯编码预览，避免两路分别量化后破坏比例或产生没有物理改变
的重启请求；真实回读验证仍不可省略。证据与性能比较见
[离线控制性能优化](../../docs/control_performance_optimization_20261110.md)。

2026-11-10第二轮后用户明确允许非单调响应，并要求由MPC预测决定动作大小：
撤销短时反向或残差偏大就永久保持的动作否决；`response_guard`仅记录诊断信息。
全局引导的残差补偿使用最近最多三个有效周期残差的中位数，每个残差与各自源时间
及已提交指令历史对齐；原始值保留，不将跨工作点的尺寸直接混成一个稳态窗口。

`--response-path <JSON>`可加载同视野、源时间明确的前后六周期实测联合路径。
只用沿该路径的一个尺寸增量修正历史非线性曲线，不拟合两个独立通道增益。
优化计划受路径坐标范围、泵编码容差带与原设备域约束；新基线重建尺寸偏置，
预测仍包含所有已回读但尚未响应的指令。越出已观测段的路径明确属于局部探索先验。
输入记录损坏、几何不符或回读超出声明路径仍拒绝，不授予正式模型资格。
`--max-flow-step`是请求上界，实际每路改变量由预测目标差、待响应指令和求解代价决定，
并非固定小步或大步。下一块按用户新约定采用上界6μL/min，靠近目标可缩小或保持。
旧两轮实机结果保留，不能据离线提案变化宣称改后已到达目标。

2026-11-10出口恢复后的数据优化：`--mean-baseline`显式允许在六个连续完整有效
周期的均值稳定、源帧及几何有效时初始化预测反馈，不再要求启动基线的液滴分布CV
也先降到目标验收门槛。窗口标记`baseline_feedback_only=True`并保留实际CV；
目标合格与保持仍使用原六周期CV≤10%、无效率≤10%、趋势与目标±1μm判据。
正式控制器及未选择该选项的实验模式不改变初始化条件。

路径数值记录可带`committed_restart_residual`，只修正已经核验提交的重启后的短期
预测偏差。按实际提交时刻叠加有界指数残差；窗口预测在提交点分段积分，避免把瞬态
误当稳态偏置并重复由PI补偿。总残差限幅±5μm，未提交的计划动作不进入该项。
参数来自最近出口恢复块5个完整周期（3个选参、2个后续核对），属于小样本短期先验，
不是压力传感器辨识、独立通道增益或正式设备动态资格。

2026-11-10离线波动优化：`RestartResidualModel`将这项数值先验从联合流量路径解耦，
允许控制器显式接收；未提供时仍从路径字段构建，旧数值配置不需迁移。
已有提交历史的窗口预测保持上述因果规则。MPC现在也预测未来计划事务的重启影响，
分别计算“未来无该瞬态”和“未来按拟合瞬态”两条轨迹，以较大误差代价求解；
已提交的瞬态在两条轨迹中都保留，不将暂时的重启偏移当成可持续工作点改善。
连续优化对未来活动采用光滑近似，并从多个起点另求首步完整重启方案；下发前按
首步真实编码判断是否发生完整重启，再与保持方案比较代价。无固定方向否决或最小
实际步幅；有改善时仍可选接近请求上界的动作。预测时域覆盖最后计划动作后至少
三倍惯性/重启时间尺度。两种瞬态假设不构成统计置信区间，也不覆盖所有未知动态。

`tools/offline_fluctuating_control.py`复用有效换泵后、首次动作前连续周期的自然波形，
在独立积分的非线性对象上配对比较；`tools/audit_restart_aware_decisions.py`只复核
实际输入历史下的决策，不把旧轨迹视为新动作的物理结果。数据筛选、失败情景、
复现及测试见[曲线与波动离线优化](../../docs/fluctuating_control_optimization_20261110.md)。

继续优化（2026-11-10）：配置了重启模型的实验预测反馈，在规划未来动作时也按
与反馈一致的周期均值计算目标误差；`forecast_times()`仍给出各预测窗的末时刻，
`PIDCommand.mpc_prediction_um`改为这些窗口的均值，窗口长度为控制器`period`。
证据中的`forecast_statistic='period_mean'`和`forecast_window_s`明确统计含义。
未配置重启模型时保留原点值预测，`predict_at()`本身也继续返回瞬时模型值。
积分在已提交和计划重启时刻分段；梯度使用同一平均算子，避免预测峰值与反馈均值混比。
曲线与梯度的缓存只在单次求解内存在且容量有界，不跨观测继承模型值。
两种终端目标改法的退步结果保留且未采用；原始文献、控制方向和候选对照见
[控制模块专项调研](../../docs/control_module_research_20261110.md)。

模型反馈将残差PI估计改为增广输出模型的状态更新：持续偏差与衰减残差
由源对齐的均值反馈估计，修正后的预测进入MPC，稳态目标也扣除持续偏差。
`predict_model_at/window`返回修正预测，原`predict_at/window`继续返回可追溯的名义预测。
P/I动作分量为零，不在MPC之外叠加流量。求解失败不提交观察器更新；状态随控制器
复位清除。用户随后明确选定该结构：实验运行器的`predictive-feedback`和`workpoint-mpc`
跟踪现在默认启用模型反馈；`--residual-pi-feedback`仅用于显式旧方法对照，
`--model-feedback`仍可显式指定。程序化控制器构造参数保留旧默认以兼容既有调用者，
可用`model_feedback=True`选择。预测改善不自动等于闭环控制改善。
实现范围、试验结果与参数可辨识性限制见[反馈更新预测模型](../../docs/model_feedback_20261110.md)。

继续改进模型学习：仅用已核验提交的输入历史估计窗口开始时尚未消退的响应量级。
量级较大时连续降低持续偏差的更新权重，暂态过程方差保持原值；输入响应消退后
恢复偏差学习。不冻结MPC、不限制反向或大步、不把未提交的未来提案当作学习证据。
量级是模型条件下的分配先验，不是测得的置信区间。验证见
[持续偏差与暂态误差分离](../../docs/model_learning_separation_20261110.md)。

## 预测加反馈实验

`HistoricalPredictionFeedbackController` 使用历史模型的绝对目标工作点作为缓慢接近的
预测建议，再根据当前在线尺寸误差作有界PI修正。绝对工作点按目标缓存，避免重复把
前馈当累计增量；当前模型残差增大时预测权重单调降低。反馈方向仍来自历史局部梯度，
不是新辨识的物理响应，错误方向和测量偏差仍需实机检验。

`tools/run_live_historical_mpc_trial.py --controller prediction-feedback` 选择该实验模式，
该旧模式保留原模型凸包、比例、单步、等待、新周期、用液和停机事务，
不绕开50/20处的历史支持域限制。分量、残差和预测权重写入提案证据；投影饱和时不
累计积分。沿用`propose_input()`的副本计算，事务失败或停止时不提交控制状态。
该模式不获得正式MPC资格，实机是否改善目标误差单独报告。

2026-11-09实机调节审计后：目标反解残差超过控制死区时禁用该次预测前馈；
前馈方向与反馈冲突时也禁用前馈。约束分配完成后再检查非线性模型输出方向，
模型预计增大目标误差的动作保持，不靠扩大步长或越出支持域解决。
运行器使用六周期综合中心与CV作输入，与前后对比口径一致，不取末尾单周期作中心。

`observe_settled_response()`只接收已回读事务前后各六个连续完整周期；
严格排除事务和重启等待期。用新工作点的实测长度更新绝对预测锚点，清除旧目标反解
和积分，但不修改历史增益或tau/delay。一条两路混合输入只有秩一；变化小于工程
分辨尺度时保留原始结果、标记响应未分辨，不据此改变增益符号。
`settled_response.py`记录工程分辨尺度，不把100Hz重复帧数当独立液滴样本或置信区间。

## 受限历史模型 MPC 实验

### 按实测响应搜索

`MeasuredResponseSearchController`（实验入口`--controller measured-search`）把历史模型
仅用于输入凸包限制，不使用其梯度符号。未知方向时一次只改变一路，单次仍≤1μL/min；
每次必须完成原事务和新的稳态观察。弱响应连续累积到更大的工作点间距，单路请求
总辨识行程约4μL/min；到限后尝试另一路，无可行路径则停止。实际量化偏差另记录。

累计只沿连续、同向、同一路的实际回读路径进行；反向、混合动作、输入重置或明显
基线偏移断开累计。已分辨的响应形成局部割线。两段时间不重叠、符号一致且工程
增益区间有交集时，才使用实测局部增益作半幅误差修正，仍限制于已观测的该路区间
和另一相近流量上下文。工程区间不是统计置信区间，也不授予正式控制资格。

探索、实测反馈和保持分别标为`MEASURED_EXPLORATION`、`MEASURED_FEEDBACK`和
`MEASURED_SEARCH_HOLD`。`--max-search-moves 1..6`只限定事务次数，默认块期限仍420秒；
实测搜索可显式设置`--max-block-seconds`到1200秒，基线仍300秒未合格即停，
其他控制模式保持原420秒上限。延长请求必须通过原累计耗液及可用量预算；
不足以观察下一次响应时不下发动作。旧历史MPC入口可显式选择。
原图、未分辨和反方向观测都保留，不按理论一致性筛除。

`HistoricalCommissioningMPCController` 是明确授权的实验入口，和正式
`DiameterMPCController` 分开。它接收真实 `HistoricalResponseAdapter`、
本次在线稳态建立的 `MeasurementAnchor`，以及实验编号和模型来源；
不得使用旧单帧锚点冒充本次基线。历史 tau/delay 只作为预测先验记录，
不是实测响应时延。正式 MPC 的 schema-v3 资格检查保持原样。

实验控制器的整条预测计划受历史输入凸包、`Q1>Q2`、`Q1<=100`、
`Q2<=25`、总流量限制及各路单步不超过 `1μL/min` 约束；边界内无
有益局部动作时允许保持，不能为演示控制而强迫调泵。

调用 `candidate, command = controller.propose_input(pid_input)` 后，只有
泵双通道事务成功回读且运行生命周期仍有效，调用方才以 candidate 替换
controller。停止、暂停或失败应丢弃 candidate。该类不连接设备，也不安排
控制时钟；新源样本、响应等待、测量质量、实验期限、用液及安全停机仍由
在线运行器负责。`evidence` 始终标明 `formal_mpc_qualified=False` 和
`delay_is_measured_device_response=False`；实验表现及晋升须另存真实证据，
不能因调用此类而生成正式合格标志。

2026-11-07：新增显式离线的提交输入历史核、分通道延迟响应和输出扰动移动窗估计；
局部模型/估计器的历史比较未胜出，生产MPC不变。
详见[离线工作总表](../../docs/offline_completion_20261107.md)。

2026-11-07：新增按日期嵌套验证的ARX/NARX离线比较，
见[精度研究入口](../../docs/precision_upgrade_lab_20261107.md)。
四种候选均未超过现有观察器，保留当前MPC，不用历史像素模型覆盖正式标定。

2026-11-07：MPC增加CV感知偏差更新、分通道保守延迟、可行移位计划初始化和
非线性线性化误差检查。数值改进与配对合成回放见[尺寸MPC](../../docs/diameter_mpc.md)，
不覆盖正式标定、不将实验观测尺寸范围当作闭环控制资格。

## 当前控制链路

2026-11-13离线研究将`PIDInput.measurement_mean_noise_um`与既有单滴CV百分比字段分开。
新字段仅表示经过独立估计的源窗口均值噪声；缺省保持原估计方式。
芯片专属 MPC 实验入口按当前有效窗口散布估计纠偏输入，历史光学允许量随原始测量审计保存。新版动态分化使用共库的候选结构和当前芯片的实测响应，保留共库版本作为来源记录。
观察器噪声下限默认仍为0.25μm，可在显式研究配置中调整。
固定Q2阶跃辨识、分离选参与验证、原容差保持检查见
[条件数据优化](../../docs/survey_optimization_20261113.md)。离线拟合和仿真不授予实机控制资格。

- 当前仅保留“液滴平均直径”这一条反馈链路。

## 输入

- 目标平均直径
- 当前平均直径
- 当前泵状态

## 输出

- 两个泵的目标流速：`Q1`、`Q2`

## 控制约束

- 单胞率仅识别和显示，不参与控制。
- 当样本不足时，应冻结控制输出。
- 当任一关键流速小于等于 0 时，应触发停机逻辑。
- 当前实验包络固定为 Q1 `20–200 uL/min`、Q2 `5–25 uL/min`，PID 与 BO 使用同一边界。
- 1200 波特率泵的实时闭环周期下限为 `7500 ms`。
# PID Control

`pid_control` owns all feedback-control math. The orchestrator passes a
`PIDInput` and receives a `PIDCommand`; it does not calculate PID gains or
feedforward compensation itself.

Supported modes:

- `MPC`: qualified FOPDT diameter model, locally linear constrained optimization
  of both pump flows and a scalar output-disturbance observer. See
  [diameter MPC](../../docs/diameter_mpc.md) for selection, limits and validation.
- `CLASSIC_PID`: fixed base `kp/ki/kd`.
- `ADAPTIVE_PID`: bounded, interval-based `kp/ki/kd` adaptation.
- `ADAPTIVE_PID_WITH_FEEDFORWARD`: legacy combined selection, retained for old
  callers. Explicit `disturbance_feedforward_enabled` overrides that selection
  without changing the feedback mode; `target_feedforward_enabled` is separate.

Production defaults both feedforward switches to false. A validated generation
calibration still selects fixed PI (Kd=0); enabling target feedforward does not
enable the old heuristic adaptation. The target compensator inverts the local
log-diameter model along the existing Q1/Q2 allocation direction. It computes an
absolute correction relative to the saved operating-point bias, so identical
targets do not accumulate repeated flow increments. The requested target must
be reachable inside the calibrated/local pump ranges, phase gap and total-flow
limit; otherwise target feedforward is zero and bounded PI remains available.
PI and both feedforward terms share the original saturation, step limits,
anti-windup and speculative transaction commit path. Component outputs are
requested corrections; the final pump command may be limited.

The legacy disturbance gain has incompatible units with calibrated log-diameter
control and remains blocked in that path, even when the independent switch is
selected. A plant/target calibration does not authorize disturbance feedforward.
Existing calibration, causal lead, freshness and confidence gates remain in
place for the legacy compatible-unit path.

Safety behavior is internal to this package:

- invalid vision or pump communication freezes feedback,
- repeated `frame_id` is rejected,
- integral/output/feedforward are bounded,
- output rate changes are limited,
- optional `PIDInput.integration_dt` limits integration without changing the
  actual derivative time base; orchestration commits speculative PID state only
  after a successful pump transaction,
- feedforward falls back to zero when the model is stale, invalid, or low
  confidence.
- BO hands its confirmed Q1/Q2 point to `set_operating_point()`, which resets
  controller history before using that point as the PID bias.
- PID and feedforward are summed inside this package and pass through one
  actuator allocator. Saturation is reported and integral windup is prevented.
- A validated model-supplied local inverse may provide bounded low-weight
  feedforward. Static-gain feedforward still requires a measured physical pump
  response delay and a causal signal whose lead exceeds that delay plus margin.

Generation-zone plant calibration now writes schema-v3 records. Visible
channel width and out-of-plane depth are independent. Full combined-step
curves are robustly fitted to a shared FOPDT model, followed by separate
validation steps. Old schema-v1/v2 records remain loadable for audit but do not
authorize the real-time PI loop.

Calibration observation horizons are persisted with experiment settings:
`minimum_response_wait_s=30`, `low_response_wait_s=60`, and
`stability_duration_s=3`. These are operator-adjustable starting values, not
identified pump constants. A confirmed onset permits response completion before
the 30-second horizon, using a full stable window after both onset and transaction
completion. Baseline waiting has an independent optional `baseline_wait_s`
(finite, nonnegative); omitted values retain `minimum_response_wait_s` for
backward compatibility. Zero removes only the fixed wait, preserving stable
sample gates. The low-response horizon and
stable window run concurrently. Orchestration requires valid droplet counts
and elapsed capture time before classifying a stable response; full transient
curves remain available for fitting. The default is now 8 trials (6 modeling
steps plus 2 held-out validation steps), with one modeling repetition. Saved
settings remain respected; the dialog offers an explicit single-pass preset.
Validation thresholds are unchanged. Repeatability studies require additional
repetitions; fewer trials do not establish equivalent identification precision.

Identification now compares changes relative to each trial's own baseline in
linear and log space. Between-trial baseline offsets are not actuator gain;
unobserved drift during a trial is not corrected by this method. FOPDT fitting
uses a mean of per-trial median normalized errors, giving each curve equal weight.
Held-out validation does not set the baseline operating point or flow envelope.

Only explicit legacy linear mode ends identification before validation when
all combined trials lack a detected response. Default nonlinear mode completes
the planned trials first. Failed/cancelled experiments archive
completed measurements and the partial trial after safety cleanup in a non-loadable
`incomplete_*.measurements.json`. Successful audits include `diagnostics` with
response counts, repeated-direction changes, baseline spans and per-validation
predicted/observed changes, MAE and NRMSE. No trials are discarded and authorization
thresholds remain unchanged. A separate non-authorizing MPC dataset is also saved.

## Validated delivery

Default identification is `quadratic_response`: fit five scaled flow terms
(Q1, Q2, Q1 squared, Q1*Q2, Q2 squared) to per-trial diameter changes, using
feature differences between verified baseline and step flows. All training
trials participate, including observations below the per-droplet onset threshold.
Held-out validation never changes coefficients, dynamics, operating point or bounds.
Dynamic curves fit a shared first-order lag and delay; this is a local empirical
model, not a claim of a universal physical law. Local derivatives yield PI
allocation and tuning; curvature restricts the deployment range.
Rank deficiency, uncertain/zero local slopes or poor held-out prediction prevent
PI authorization but preserve a separate MPC building dataset and fitted surface
when available. Raw curves remain suitable for evaluating other black-box models.
The explicit `legacy_local_linear` mode retains the previous API behavior.

`maximum_attempts` defaults to 1; legacy values (1–5) remain readable, but the
orchestrator always executes a single round. `require_mpc_validation` defaults
to false. Desktop calibration requires PI qualification; explicit API callers
may require MPC qualification too, without automatic retries.
`accepted`/`require_accepted()` distinguish an internal
candidate from success; export rejects unaccepted candidates before writing files.

Accepted export writes the loadable JSON and `.measurements.json`, plus
`.mpc-training.json` regardless of current MPC qualification. The package records
`validated_for_mpc` without authorizing deployment. Training and held-out validation trials
remain separate with flows, times, observations, conditions and units. Readback
flows are device parameters, not independent physical measurements. This dataset
supports subsequent MPC training. The separate online MPC controller requires
the formal schema-v3 record with independent MPC qualification; a dataset alone
does not authorize its use.
Formal JSON is written last. Failures retain non-loadable diagnostic measurements;
they do not automatically restart or become a deployable PID calibration.
# 历史候选模型适配

`historical_adapter.py`提供历史对数长度模型的条件尺寸预测、目标逆换算、
局部直径灵敏度及只读工作点建议。按训练输入几何限制外推，保持域/单位声明；
不创建正式控制资格。见[适配与已有记录验证](../../docs/historical_model_adapter_20261108.md)。

## 实验模型反馈的误差分档（2026-11-10）

`model_feedback=True`的预测控制默认启用`error_gears`。目标误差按容差的1倍、3倍
分为细调、中档、大档；每路上限6时，大档要求当前首步至少一路3–6μL/min，
同时要求有相应的预测尺寸变化，避免弱灵敏通道的大流量动作凑幅度。
中档也允许求解到请求上限；待响应输入预计入带时不强制再动，边界余量不足时可用
剩余行程。首步编码后保持的计划只能按完整保持计价，不再靠后续虚拟动作取得收益。
`planned_restart_evaluation`记录档位、保持原因、可执行幅度及最终完整计划。
这段规则替代前文“无最小实际步幅”对该实验模型反馈入口的描述；旧残差PI对照保留。
详见[分档规则和离线验证](../../docs/geared_mpc_20261110.md)。

## 真实记录的共库／私库离线训练

`model_library`增加来源审核、固定图像复核、实际输入历史的核／神经先验训练和整片芯片留出评测。
后续专家选择只读取新芯片已完成的观测，归属不明或输入无支持时保留拒绝结果，不平均相反响应。
研究数据与候选模型进入不可变归档，不改变实时控制器、正式模型或原采集验收。
入口、数量及结果见[真实记录整理与训练](../../docs/recorded_corpus_training_20261111.md)。

离线受控块模型与独立私库校准入口为`tools/benchmark_controlled_private.py`，
只使用登记后的孤立阶跃，区分参数适配与查询观测平滑，不授予MPC部署资格。
数据、覆盖和失败见[本轮独立动作评测](../../docs/controlled_private_action_20261111.md)。
## 恒定扫点的离线分化

恒定流量私库可通过 `model_library/steady_specialization.py` 建立本片稳态模型，再做目标求解和反馈 MPC 仿真。模型支持固定油相、固定水相以及已测两路流量共同变化的路径。共库提供响应族与正则化，私库提供本片尺度和曲线。接口、数据包与复测命令见 [稳态私库控制说明](../../docs/steady_private_control_20261114.md)。

稳态研究对照可在 `specialize(..., use_local_structure=True)` 启用共库局部形状。先用相容工况的历史档位，在相同流量路径和两端回读之间提取相对弦线的形状。每个区间至少有三个不同历史芯片实测了区间内部，并且整片留出误差改善后，才把历史形状接入本片的稳态预测。历史修正保留本片实测端点，尺度由端点的本片变化量确定。MPC 优化和在线观测器使用修正后的曲线。实验记录保留各区间来源、整片留出误差、分歧和采用状态。训练公库前按流道截面、测量定义和稳定成滴状态筛选来源。

`OfflineSteadyMPC.predict_steady_for_flow` 返回给定流量的名义稳态预测。`recommend_calibration_probe` 从调用方传入的合格候选中选取历史形状预测分歧最大的未测档位。已有节点保留为本片标定点，推荐结果为离线建议。独立换档、趋稳与硬件资格仍按原动态验证流程验收。

离线构造器可显式设置 `allow_target_exploration=True`，对初始尺寸预测范围外的正目标，在已有私库流量边界和单步幅度内寻找响应。返回记录区分初始估计与更新估计的可达性。`hold_for_flow` 用于一个识别缺失周期，保持回读流量并推进延迟预测，清除连续稳态窗口，参数更新次数保持原值。恢复测量后按真实新样本更新。这两个入口的命令保持离线资格标记。

## Current-chip steady private pilot

The experimental trial CLI accepts --experimental-steady-prior TAU_S DELAY_S with an explicitly authorized private context. It verifies frozen model and original-image hashes, restricts prediction and commands to the observed fixed-Q2 support, anchors the frozen shape-preserving curve to a fresh live baseline, and preserves transaction, STOP and liquid checks. Timing and optical precision remain unvalidated trial assumptions. The formal MPC and dynamic preparation paths retain their qualification checks. --site-plan supplies current apparatus and geometry-guard metadata.
