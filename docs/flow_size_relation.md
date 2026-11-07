# Q1/Q2—尺寸关系函数

`tools/flow_size_relation.py`从统一固定窗口的阶段中位像素滴长拟合显式线性关系：

`L_px = a_domain + b1*(Q1-70) + b2*(Q2-20)`。

它不使用当前最近液滴尺寸。共享模型有日期测量域截距和共享斜率；局部模型每个日期单独拟合。日期不是已经核实的芯片或固定视野身份，跨域绝对像素不能直接互换。共享斜率是待检验假设。

```powershell
.venv\Scripts\python.exe tools\flow_size_relation.py --source <points.json> --output <新输出目录>
```

输入来自`audit_static_flow_surface.py`，主窗口180–300秒，中窗60–180秒用于敏感性检查，各窗至少10/12个有效箱。保留既有排除标记。留出整个补液块后重新拟合截距和斜率，不用测试块均值回正。

```python
from pathlib import Path
from tools.evaluate_response_transfer import read
from tools.flow_size_relation import evaluate

package = read(Path('relation_package.json'))
model = package['models']['tail']['local']['20261026']
result = evaluate(model, '20261026', q1=70, q2=22.5)
```

`evaluate`返回像素滴长、是否超出训练流量外框、是否含未辨识流量方向、是否恰为已测流量点。外框内也不一定有数据覆盖。未知测量域拒绝预测；不自动使用其他芯片截距。该接口允许报告外推结果但会明确标记，调用者不能将其当成已验证范围。

输入秩1的模型只能识别一个变化方向。例如10月26日Q1固定70，仅支持Q2切片；数值b1=0不代表物理Q1效应为零。此版本是离线研究关系包，未接入控制器，不替换既有动态模型。

2026-10-28修正：可辨识方向相对于当前测量域的训练流量中心计算，不再假定观测流量线经过70/20。
新包保存`domain_flow_centers`；旧单域包从`observed_flows`恢复中心。旧多域包缺少域中心时，
`support_anchor_known=false`且`unidentifiable_flow_direction=null`表示未知，不能当作支持。
该修正不改变长度预测或拟合系数。另见[物理结构响应评估](physics_response_lab.md)。

输出量是候选轴向像素滴长。没有经独立验证的几何标尺与直径定义，`physical_diameter_um`保留None，不提供伪精确的微米直径。
