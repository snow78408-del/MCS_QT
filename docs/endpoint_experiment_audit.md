# 端点证据与实验信息量核查

## 液滴端点专用新版

旧页面同时包含管壁和对象标注，容易混淆。用户已确认旧答案标的是管壁；
`tools/strip_endpoint_review.py`提供独立新版，只显示固定几何扶正后的通道，不提供管壁工具。
旧答案按原始字节单独保留，不改标签，也不自动用于替换几何。

```powershell
.venv/Scripts/python.exe tools/strip_endpoint_review.py build --suite <suite.json> --output <新目录> --wall-answers <旧管壁答案.json>
.venv/Scripts/python.exe tools/strip_endpoint_review.py score --answers <droplet_endpoint_answers.json> --package <新版目录> --output <新评分.json>
```

新版默认柔和显示：以中位灰度居中，用有最小跨度保护的平滑映射，避免低对比度噪声被拉到纯黑/纯白。
提供亮度、对比度滑块、原始灰度和重置按钮；不锐化、不改存档像素或标注坐标。默认横向2倍放大。
仅点同一颗液滴的两个横向端点；支持边界不确定、截断对象和整图看不清。
“本图标完，下一张”自动记完成；顶部下一张仅跳过。草稿以包身份隔离保存，退出前仍应导出JSON备份。
图片内嵌，单个review.html可在本机离线打开；旧版管壁JSON不能导入新版液滴答案。
评分保留未匹配对象和重复相关性，不将单人重复标注自动认定为物理真值。

2026-10-28新版相关18项测试通过，生成页面JavaScript语法与柔和灰度映射检查通过。
未做浏览器交互验收：此前内置浏览器的本地file协议访问被安全策略拒绝；交付本地HTML供用户直接打开。

本流程完成离线复核准备和设计分析；独立人工标注尚未完成时，不宣称端点精度通过。
不修改生产测量、冻结预测、设备配置或采集白名单。

## 固定端点与盲复核

```powershell
.venv/Scripts/python.exe tools/endpoint_evidence_audit.py prepare --suite <fixed_review_suite/suite.json> --output <新目录>
.venv/Scripts/python.exe tools/endpoint_evidence_audit.py score --answers <人工导出答案.json> --package <新目录/blind_review> --output <新评分.json>
```

复用已有固定评测集。全部104张本日原图逐张校验SHA256，管壁和强度标定保持原值，
重新比较端点收紧参数0.02/0.03/0.04。稀疏图只用来判断端点参数敏感性，
不重算或替换完整300秒预测评分。任一变体空候选保留缺失，不用零或其他帧补齐。
算法对人工比较的对象为直接相位候选端点；完整流水线还有历史尺寸/完整性守卫，
因此该结果不是整个生产检测器的精度或召回率验收。

从每个正式块固定选择第一段275秒、第二段175/245秒，不按结果选择清晰图。
24张原图匿名重复呈现两次，共48张，复用`build_blind_boundary_review.py`页面。
公开页面无算法端点、流量或原轮次；对应表包含冻结几何/算法结果，人工完成前保持关闭。

打开`blind_review/review.html`：先填复核人，标记可辨认完整主体的左右端点。
光晕、弱尾部、无法确认的边界标不确定；间隙、液丝和截断对象分别分类。
不要为了补齐数量强猜。页面上的人工壁线只作可见性记录，不替代冻结几何。
每图完成后勾选复核完成，退出前导出JSON；页面不自动永久保存。
若由第二人复核，应从空白包独立开始，不能先看第一人的答案。

评分先验证完整性，未完成时不读取对应表。完成后验证对应表哈希，使用与生产扶正一致的
透视矩阵将原图端点投到固定条带，统计轴向误差，不拿传感器欧氏距离比较2条带px门槛。
分别报告同人重复端点/长度差、算法减人工参考端点/长度差；唯一重叠匹配之外的对象、
歧义和条带外对象全部计数保留。两次出现不是两个独立精度样本。
结果仍为描述性证据，不自动计算真实漏检率或授权控制。

## 实验信息量

```powershell
.venv/Scripts/python.exe tools/experiment_information_audit.py --points <independent_surface_audit/points.json> --output <新目录>
```

只核查`experiment_20261028.md`既定八轮，不生成可执行硬件配置。
前三个流量特征是中心化Q1、Q2、交互项；明确区分普通静态设计和每次补液有独立截距的设计。
验证轮从所有设计拟合检查中排除。逐轮删除诊断同时报告秩与丢失的重复/对照信息。

实际结果：普通静态矩阵4/4，消除轮次独立偏移后流量部分2/3。Q1与Q1×Q2可以在当前模型
假设下分辨，Q2主效应不行。主目标因此是两个Q2水平下Q1响应及方向重复性，二维全曲面属于附加假设。
删去一轮可能不降秩，但会失去一个方向或早晚中心对照，因此保留6轮训练/参考＋2轮验证。

26日四个同值停启块的末窗对末窗变化为-1.375、+0.500、0、-1.000px。
这是历史过程与测量的混合背景，不是纯测量噪声或下一轮界限。
15μL/min的Q1差值在假设斜率0.05/0.1/0.2/0.4px/(μL/min)下对应0.75/1.5/3/6px；
不将这些情景当作已识别增益，不承诺统计功效或人为放宽验收。

预算保持原方案较高流量启动/切换包络，45秒启动、60秒事务、每路+0.5μL/min和10μL余量。
最高单轮油侧822.125μL；8轮合计油6.533mL、水2.242mL，死体积/排气/独立试采另计。
新工况采集适配、现场设备/几何登记仍是执行前未完成项。

## 验证

```powershell
.venv/Scripts/python.exe -m pytest tests/test_endpoint_evidence_audit.py tests/test_experiment_information_audit.py tests/test_blind_boundary_review.py tests/test_score_blind_boundary_review.py tests/test_fixed_wall_endpoints.py tests/test_fixed_measurement_review.py tests/test_rectified_roi.py
```

测试涵盖坐标尺度、条带外对象、缺失候选、未完成复核不读密钥、固定几何绑定、算法对人工评分、
轮次混淆、验证隔离及每路预算；均无需真实设备。

2026-10-28以上命令实际结果：36项通过。生成包核对48个空白匿名呈现及对应原图齐全；
内置浏览器禁止打开本地file协议，未做浏览器交互验收，交付页面复用既有盲复核界面。
