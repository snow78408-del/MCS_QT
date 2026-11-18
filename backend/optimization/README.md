# 贝叶斯工作点寻优

内区工作点诊断与当前寻优器共用 `is_feasible()` 的油水相约束。2026-11-12确认的30/20区域参与排序，编码余量、总流量、声明扰动和已观测网格支持共同限定工作点。

2026-11-12：`FlowDomain`支持一条流路固定（如Q2上下限均为20）的标量实验。
固定轴归一化为零，候选与每次动作保持该流量；两轴都固定时拒绝建立搜索域。
原有正流量、相间比例、总流量和单步约束保持有效；固定Q2的数据不代表Q2增益已辨识。

2026-11-07：`interior_workpoint.rank_interior_workpoints`提供离线扰动余量排序，
未知/缺失格及硬边界均限制余量；固定两相比例约束不放宽，无合适点返回空。
详见[其余文献优化](../../docs/remaining_literature_20261107.md)。

2026-11-07：新增显式实验接口`level_set.ActiveRangeLearner`（域绑定、有限网格、未知区域）
与`noisy_search.NoisyConstrainedOptimizer`（BoTorch q=1约束qLogNEI）。默认算法不变；
范围标签不是正式可达性证明，CV/无效比例噪声尚用声明假设。
详见[本轮论文方案实现](../../docs/literature_implementation_20261107.md)。

2026-11-07：`constrained_search.QualityConstrainedOptimizer`为显式实验接口，
在原硬门槛外用质量可行性GP近似概率加权EI。默认BO未切换；真实无效测量不作为
物理不稳定标签。重复工作点只计一个质量站点。见[离线工作总表](../../docs/offline_completion_20261107.md)。

`SafeBayesianOptimizer`只执行`ask()`/`tell()`的二维寻优计算，不连接泵或相机。
实时执行、响应等待、连续周期窗口和控制权移交由orchestrator管理。

默认目标误差为绝对±1 μm，CV上限5%，无效测量比例上限10%；
需要同一工作点3个合格评估窗口，每窗口默认3个连续周期。
窗口中位数用于目标评分，最差周期指标和周期尺寸极值用于成功硬门槛。
有有效尺寸但未满足硬门槛的点可以参与搜索，不能被确认为目标工作点。

`diameter_absolute_tolerance_um=None`才启用旧相对容差模式。
独立API调用的`OptimizationObservation.period_count`必须如实提供窗口周期数；
默认的1个周期不足以确认目标。窗口汇总可提供`minimum_period_diameter_um`、
`maximum_period_diameter_um`、`maximum_period_cv_percent`和
`maximum_period_invalid_fraction`，不能把丢失的质量证据当作0。

用户界面和约束说明见[BO控制链](../../docs/bo_pid_feedforward.md)。
缺少真实动态标定时，BO确认工作点不会自动赋予MPC资格。

成功还要求周期均值的不确定性区间处于容差内。窗口汇总提供
`mean_period_diameter_um`与`diameter_standard_error_um`，不按重复帧数缩小误差。
完整操作及统计假设见[目标尺寸流程](../../docs/target_diameter_workflow.md)。
# 稳态后评价

BO服务允许有界波动：分别检查中心趋势（`maximum_settled_drift_um`为漂移下限，含残差噪声余量）
与包含周期间方差的综合CV。稳态判断和目标命中分别执行，不再以最大值减最小值判断是否稳定。
未稳态时调用`defer_until_settled()`保持当前候选，不训练、不换流量且重置连续确认；
原候选超时仍生效。见[壁距尺度与稳态策略](../../docs/wall_scale_and_steady_control.md)。

2026-11-08：`offline_policy`新增单步目标条件离线Q实验及经验记忆型策略。
仅使用历史登记稳态响应；留出日期显示神经网络泛化失败，经验记忆型保留为离线候选。
接口要求已接受稳态窗口、同测量域及邻近实际动作支持，所有输出均不授权执行。
详见[训练数据、模型和验证边界](../../docs/offline_rl_20261108.md)。

当晚新增`steady_response_policy.RegularizedSteadyPolicy`，以岭回归先验与小网络残差
学习实际长度响应和CV，再计算单步目标奖励。参数仅由训练日期内的向前验证选择。
旧复核日期误差降低，但不同日期与经验记忆型的优劣不一致，真实控制流程未切换。
对照、完整结果和复现命令见上文训练文档。

后续多轮训练新增`retrieval_steady_policy`：采集组隔离的经验分布、受限距离学习和有界神经修正。
`RetrievalPolicyEnsemble`可加载兼容成员并复现均值，分歧不作为置信界。
40组配置/检查点、5种子比较后，旧日期神经复核改善，跨日期优势仍不稳定。
详见[多轮训练与选择边界](../../docs/offline_rl_retrieval_20261108.md)。
