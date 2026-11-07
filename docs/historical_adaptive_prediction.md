# 历史自适应离线预测

`tools/historical_adaptive_prediction.py` 复用换泵后的分段候选测量，按日期向前评估未来10、30、60秒的10秒箱。只用更早日期拟合流量响应、选择候选方法；当前轮只用预测起点以前已完成的箱校正偏置或外推漂移。同一天所有轮都隔离，不以本日验证结果选模型。

候选包括最近值、无流量平滑、无流量漂移、Q1/Q2流量模型、仅Q2流量模型及其偏置/漂移校正。模型选择使用完整块等权的相对RMSE，不混合不同标定的绝对像素值。包仅用10月26日之前数据，26日所有轮均留作历史回测。此工作属于回顾性开发，不能追认为未见数据的前瞻验证。

Windows运行示例（路径由调用者提供）：

```powershell
.venv\Scripts\python.exe tools\historical_adaptive_prediction.py --root <实验目录> --output <新输出目录>
.venv\Scripts\python.exe tools\recover_post_pump_sessions.py --root <实验目录> --output <新会话核对目录>
```

调用开发接口：

```python
from pathlib import Path
from tools.evaluate_response_transfer import read
from tools.historical_adaptive_prediction import predict_from_history

package = read(Path("package.json"))
result = predict_from_history(
    package, base=70.0, q_before=[70.0, 20.0], q_after=[70.0, 25.0],
    completed_bins=[69.0, 68.5, None, 67.8], horizon_s=30,
)
```

流量输入为泵指令μL/min；输出为固定几何下的候选轴向滴长像素，不是物理直径。`base`应来自切换前的合格基线；`completed_bins`每项对应一个10秒箱，缺测保留为`None`，不能压缩时间。每次输入阶跃限定300秒，不支持任意多次变化的输入轨迹。

输出包括预测区间的时间范围、过去日期误差90%分位构造的经验误差带，以及持续偏离模型的启发式提示。经验带不是已校准置信区间；偏离提示不能判断压力、堵塞或照明的具体原因。`unmodeled_log_flow_change_norm`大于零表示该流量变化存在训练未激励的方向，例如仅Q2模型无法识别Q1作用。

遗漏会话恢复工具按既有来源核对3份已索引会话、2份有异常记录的会话、2份恒流观察。恒流测量按原几何从已有结果提取，不跨视野复制坐标；只用于漂移比较，不冒充新增流量阶跃。输出保留覆盖不足的箱和来源哈希。

所有工具只读实验数据并写入新输出目录，不导入泵连接流程，不修改已有冻结模型或生产控制参数。
