# 可调用局部预测模型与离线压力测试

## 连续离线预测器

`tools/stream_q2_predictions.py` 提供 `OfflineStepPredictor`，每次仅输入下一个已结束的10秒箱。
正向10/30/60秒分别使用平台模型受限残差修正、普通残差修正和事前响应；
反向10秒保持上一观测，30/60秒使用原一阶响应；不变流量使用上一观测保持。
该选择依据已查看的验证结果，是开发策略，不能称独立验证选型。

```python
from pathlib import Path
from tools.prediction_model_lab import read
from tools.stream_q2_predictions import OfflineStepPredictor

package = read(Path('model_package.json'))
predictor = OfflineStepPredictor(package, base=73.0, q_before=20, q_after=25)
initial_forecasts = predictor.forecasts()  # 切换时发出，尚未输入切换后观测
predictor.observe(0, 73.2)                # 0–10秒观测箱结束
next_forecasts = predictor.forecasts()   # 发出10–20、30–40、60–70秒箱预测
predictor.observe(1, None)               # 10–20秒缺测，必须保留这个时格
```

`forecasts()`重复调用不更新状态；`observe()`拒绝重复、跳序、无效长度与300秒以外数据。
预测附带目标区间、方法、连续缺测数和最近切换后观测的年龄。`mode=last`表示保持上一观测，
此时结果中model字段仅记录计划曲线来源，一阶模型并未参与该保持值计算。
每轮新建实例，不跨轮继承残差；模型参数复制保存，调用方修改原字典不会影响已启动的实例。
所有预测只用于离线研究，不连接设备、不输出控制指令。

```powershell
.\.venv\Scripts\python.exe tools/stream_q2_predictions.py --package <model_package.json> --reuse <offline_reuse目录> --output <新目录>
.\.venv\Scripts\python.exe -m pytest tests/test_stream_q2_predictions.py tests/test_prediction_model_lab.py
```

回放输出 `predictions.ndjson`（预测与实际值逐条配对）、`summary.json` 和中文结果说明。
推理使用的是模型包参数，不依赖训练脚本继续保持原哈希；输出另记录推理脚本、模型包和输入来源哈希。
当前固定八轮产生664条预测，全部与批量因果计算一致。该一致性检验只证明运行逻辑等价，不证明新数据上的精度。

入口 `tools/prediction_model_lab.py` 仅使用存档测量，不导入硬件。默认不控制泵。

```powershell
.\.venv\Scripts\python.exe tools/prediction_model_lab.py --reuse <offline_reuse目录> --frozen <原冻结模型.json> --output <新目录>
```

输出包含可调用model_package.json、全八轮10/30/60秒逐箱预测、全300秒事前预测评分、720组仿真和因果性核验。
新的共享/分方向一阶模型只拟合R_train与F_train全部300秒。平台模型用同两轮固定60–180秒中位数估计增益，
动态时间参数沿用对应训练轮拟合值。另比较原FIR和一阶模型，不覆盖原包。
时间常数搜索5/10/20/40/80/160秒，延迟0/10/20/40秒；10秒分箱下5秒时间常数不能解释为高精度物理辨识。
残差修正固定alpha=.25；受限修正的单步残差创新截断为±2像素，没有用验证轮搜这些参数。

## 调用

```python
from pathlib import Path
from tools.prediction_model_lab import read, forecast_from_history

package = read(Path('model_package.json'))
result = forecast_from_history(
    package, model_name='plateau_directional',
    base=73.0, q_before=20, q_after=25,
    completed_bins=[73.2, 72.1, None, 71.0],
    horizon_s=10, mode='clipped_residual',
)
print(result['predicted_length_px'], result['target_interval_s'])
```

每项completed_bins为一个已结束的10秒箱，缺测填None，不能压缩时间；调用只接收过去数据。
传入4箱时origin为40秒，horizon_s=10预测40–50秒箱，中心为45秒。
`mode='open'`不使用切换后观测，`residual`/`clipped_residual`使用过去残差，`last`为上一观测保持。
仅支持固定油70、水20/25两个状态、单次阶跃后的300秒和相同像素测量口径。

## 比较如何解释

验证数据此前已查看，排名属于回顾性开发结果，不是新的盲测。
不能把短期自适应与300秒事前预测混为同一任务，不按中段较好而删除后段。
不同跨度目标箱不同，每个跨度只在该跨度内部比较。原测量仍未完成独立端点精度验收。
历史不同几何和成像口径不强行混合长度拟合。

仿真以训练的一阶动态为中心，改变增益、时间常数和延迟，加入漂移、物理阶跃、测量尖峰和缺测。
扰动幅度是压力测试假设，不是已经确认的物理分布；结果相对模拟真值评分。
仿真对象和一阶预测器有结构相似性，不能用模拟收益替代真实记录结果，也不证明闭环控制性能。

当前发现：正向平台模型比原共享FIR更适合本批次；反向短期上一箱保持仍强，较长跨度一阶模型有收益。
受限残差更新有利于抵抗测量尖峰，但遇到真实尺寸阶跃会跟随较慢，这个取舍必须保留。

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_prediction_model_lab.py
```
