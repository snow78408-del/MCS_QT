# 条件尺寸分布与目标区间查询

工具 `tools/conditional_size_distribution.py` 从26日5Hz候选回放建立分布。不连接硬件、不改变检测参数。条件是已观测Q1/Q2、0–60/60–180/180–300秒时间窗，以及切换前、上调、下调、同值切换标签；这些不是已确认的物理流态区域。

统计按块等权、块内段等权、检出帧等权、帧内候选等权。没有跨帧液滴去重，所以概率是检出条件下候选的经验比例，不是独立生成液滴合格率。零候选帧计入覆盖率但不把长度记成零。没有检出对象的块不贡献条件长度分布，但保留在覆盖率统计中。

```python
from pathlib import Path
from tools.evaluate_response_transfer import read
from tools.conditional_size_distribution import compare_targets

package = read(Path('package.json'))
choices = compare_targets(package, lower=65, upper=70, window='tail')
```

返回已测流量组合的目标区间落入比例、检出覆盖率、块数、均值及5%–95%分位区间，按落入比例排序。目标单位为候选轴向像素，不接受未标定微米直径。只能比较包中的流量和登记芯片条件，不插值未测Q1/Q2、不自动控制泵。未来条件概率不能保证等于历史比例。

```powershell
.venv\Scripts\python.exe tools\conditional_size_distribution.py --source <replay_5hz.ndjson> --output <新目录>
```

分区对比使用整块留出，测试块所有阶段均不进入训练。CDF误差为固定网格30–150px上的平方差，不是完整范围内积分；报告同时给出每段分布供检查尾部。增加切换上下文如果不能改善留出误差，就只展示分层结果，不升级为选流量依据。
