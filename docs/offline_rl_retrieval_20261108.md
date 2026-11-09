# 多轮经验与神经模型联合训练

本轮继续使用换泵后登记、稳态筛选通过的26条历史响应；没有新采集、合成终点或真实设备操作。19条用于训练和内部日期验证，10月30日7条仅作已查看过的复核，评估后才以26条重训最终文件。

## 固定比较与训练

`tools/train_retrieval_steady_rounds.py`在计算任何复核得分前保存完整方案：

- 经验检索：1/3/5/7邻居、等权与组均衡、均匀与高斯核。
- 距离学习：仅学习6个受约束的距离权重，限制在初始尺度的0.5–2倍。
- 神经修正：4/8节点浅层网络，修正幅度上限0.25或0.5个奖励单位。
- 联合训练：距离权重和4节点神经修正一起训练。

共40组配置/检查点；可训练模型使用5个固定种子，检查50、150、400、800轮。检查点由同一条训练轨迹保存，不重复从头计算所有前缀。含经验对照、复核模型和全数据重训，共220次拟合；其中50次为无梯度经验配置，不应称为220次神经训练或220次独立实验。

训练目标采用组均衡Huber损失、正则、梯度裁剪。训练查询排除自身整个采集组，避免靠本组未来终点检索回自身标签。目标重标记仍是同一次响应。经验分布计算目标误差，已知调流代价直接由查询动作计算，不从邻居动作猜测。标签依旧为自动测量候选像素长度。

## 日期验证和结果

10月14日是前推选择的热身验证日；10月16日、23日、26日为主要内部验证日，每折只使用更早日期拟合，并只用该折训练记录计算尺度。按“日期平均奖励MAE＋0.25×日期标准差”选择，复核得分不参与选模型。

| 方法族 | 内部日期平均MAE | 最差日期MAE | 旧日期复核MAE |
|---|---:|---:|---:|
| 经验核检索 | 0.5020 | 0.6609 | 0.3746 |
| 距离学习，400轮 | 0.5021 | 0.6605 | 0.3736 |
| 神经残差修正，50轮 | 0.5022 | 0.6791 | 0.3752 |
| 联合模型，50轮 | 0.5456 | 0.6399 | 0.3137 |

内部准则选中`metric_k5@400`；它与无神经网络的核检索差异极小，不能认为已证明学习出的距离有实际收益。联合模型在旧复核日期上优于上轮神经网络（0.5019），但内部平均表现更差，因此不按复核成绩改选联合模型。原经验记忆型同一复核日期为0.2990，仍更好。

另按“仅用之前验证日选择配置、到下一日评分”进行回顾性前推，平均MAE为0.5983。这比选择后直接汇报的内部得分更保守，仍未支持稳定泛化优势。这些日期在开发中已反复使用，均不构成新的外部盲测；所有MAE都是无量纲奖励误差，不是微米误差或实际控制收益。训练至800轮不自动改善结果。

## 产物及加载

产物目录为`E:/MCS_QT_Data/experiments/offline_rl_retrieval_rounds_20261108_v1/`。

- `protocol.json`、`selection.json`：固定方案、全部配置、各日期和种子的结果。
- `forward_evaluation.json`：仅使用更早验证日期的选择过程及下一日期误差。
- `results.json`、`report.md`：四类模型复核及最终离线候选。
- `recommended_ensemble.json`：按内部准则选出的全数据集成路径；只表示离线研究候选。
- `models/*/recheck/`：只使用19条的复核模型；`models/*/all_records/`：评估后26条重训。
- `source_snapshot/`、`manifest.json`：训练时源码和校验值。

集成加载和建议接口：

```python
from pathlib import Path
from backend.optimization.retrieval_steady_policy import RetrievalPolicyEnsemble

policy = RetrievalPolicyEnsemble.load(Path(saved_ensemble_directory))
suggestion = policy.recommend(accepted_steady_pre_state, target_log_length_change)
```

集成验证成员的记录、结构、轮次一致且种子不重复，取成员Q分数均值。分歧值只是模型间分歧，不是经过校准的置信界。模型使用`weights_only=True`加载，不允许模型文件授权执行。建议仍要求已接受稳态窗口、同测量域及附近真实动作支持，输出`execute=False`。现有BO/MPC和真实泵流程未切换。

复现（输出目录必须不存在）：

```powershell
.venv\Scripts\python.exe tools/train_retrieval_steady_rounds.py --dataset E:/MCS_QT_Data/experiments/offline_rl_20261108_v3/dataset.json --output E:/MCS_QT_Data/experiments/offline_rl_retrieval_new_run
.venv\Scripts\python.exe -m pytest tests/test_retrieval_steady_policy.py tests/test_offline_steady_policy.py tests/test_steady_response_policy.py -q
```

回归覆盖：同组标签隔离、检查点与从头训练前缀逐项一致、权重保存恢复、集成均值复现、稳态/测量域/邻近支持门槛、成员不一致与越界文件路径拒绝、向前日期拆分。
