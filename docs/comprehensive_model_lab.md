# 六方向统一模型评估与离线主模型

`tools/comprehensive_model_lab.py` 比较63个候选：7个特征族、3个预测目标、3个正则强度。它复用换泵后的候选像素测量，不连接硬件、不修改视觉识别或控制流程。

特征族覆盖Q1/Q2独立作用、流量比及总流量、低阶交互、切换前状态、正反向及双时间尺度、已观测的候选覆盖和波动、带批次随机截距/斜率的惩罚模型。目标比较相对基线、对数比例、相对最近值增量。新批次不使用未知的随机效应，只使用共享参数及当前已观测状态。

按日期向前训练；用更早日期的回放按完整补液块等权选方法，不根据目标日期误差选模型。归一化及正则拟合仅使用训练行。当前箱质量特征只访问预测起点前已完成的箱。质量代理不是统一原图对比度，不代表已区分物理与成像异常。

```powershell
.venv\Scripts\python.exe tools\comprehensive_model_lab.py --root <实验根目录> --output <新输出目录>
```

```python
from pathlib import Path
from tools.evaluate_response_transfer import read
from tools.comprehensive_model_lab import predict_package

package = read(Path('package.json'))
result = predict_package(
    package, q_before=[70, 20], q_after=[70, 25],
    pre_bins=[70.0] * 30,
    completed_bins=[69.0, 68.5, None, 67.8], horizon_s=30,
)
```

示例中的恒定pre_bins仅演示调用，实际必须使用切换前真实30个10秒箱。缺失保留None，末6箱至少4个有效。当前completed_bins同样保留时间位置，单次阶跃的预测目标必须在300秒内。若选中质量模型，还须提供pre_quality和长度相同的completed_quality，内容是0到1的有效候选帧比例。

结果包含像素轴向滴长、目标时间区间、经验误差范围、流量超出训练外框标志，以及主模型未识别Q1作用的标志。训练外框不能当成二维充分覆盖范围；经验带不是覆盖保证，不输出物理直径。当前主模型选择保留历史Q2响应＋偏置校正，其他候选没有自动替换它。

现有数据已多次查看，所有结果均为回顾性开发；模型比较不构成新芯片前瞻验证。主要制品为package.json、scores.json、folds.json和统一评估结果.md。无改善的候选保留结果后停止调参，不通过筛掉异常后段改善分数。
