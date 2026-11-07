# 贝叶斯工作点寻优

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
