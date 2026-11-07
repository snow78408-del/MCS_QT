# 动态偏移与概率预测开发

`tools/probabilistic_response_lab.py` 对已有候选滴长做离线回放，不连接设备，不修改原冻结模型。

```powershell
.venv\Scripts\python.exe tools\probabilistic_response_lab.py --root <实验根目录> --output <新目录>
```

按日期向前：流量先验、点预测方法选择、区间分布参数只使用更早日期。当前轮只使用已完成10秒箱；缺测保留None并推进状态时间。候选包括固定偏置、随机游走偏移、阻尼趋势、Student-t启发式重加权和对数偏移。Student更新不是精确后验滤波，过程噪声为固定候选设置，不能把其失败解释为所有状态空间模型无效。

正态、固定自由度4的Student-t、偏态正态拟合相对误差(actual−prediction)/baseline；对数正态对应log(actual/prediction)的正态拟合。后者产生乘法预测区间。模型保留4种区间候选，没有根据10月26日结果自动选优。区间评分为名义90%区间的宽度加越界惩罚；同时报告覆盖率、宽度和单轮表现。误差相关且数量较少，不报告假定独立样本的正态性检验p值。

```python
from pathlib import Path
from tools.evaluate_response_transfer import read
from tools.probabilistic_response_lab import predict_package

package = read(Path('package.json'))
result = predict_package(
    package, base=70.0, q_before=[70, 20], q_after=[70, 25],
    completed_bins=[69.0, 68.5, None, 67.8], horizon_s=30,
)
```

返回候选轴向滴长像素、目标10秒时间区间和4种名义90%预测范围。它们不是物理直径或覆盖率保证。Q2先验不识别Q1作用；每段仅支持固定阶跃后的300秒。输出包是回顾性研究候选，不自动替换已有预测器。
