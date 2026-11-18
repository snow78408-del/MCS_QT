# 共库模型族、芯片私库与MPC适配

2026-11-11已补充123个真实会话审核、6个新会话的8个研究测量视图、实际核／神经先验训练和允许拒绝归类的专家库。
详细数量、真实数据结果和未通过的条件见[本轮训练记录](recorded_corpus_training_20261111.md)。

2026-11-11用户补充“基本每一天都是不同的芯片”，现增加带来源的日期芯片任务组视图：
37条有效响应覆盖6个实验日，可先按6个候选芯片任务组进行整组留出；原始编号保留，
“1个明确编号”不再解释为只有一个真实芯片。例外与实际对照见[身份补充](daily_chip_identity_20261111.md)。

2026-11-10实现。入口是`tools/manage_model_library.py`，后端位于
`backend/pid_control/model_library/`。管理工具不连接泵或相机。

## 数据与模型结构

- 原始实验保留在原位置，共库保存目录索引、来源哈希、候选测量、排除原因和模型版本。
  目录索引只统计文件数量及大小，不表示逐文件内容已核验，更不授予训练资格。
- 仅明确登记为换泵后、通过候选测量质量审核的响应配对可训练。换泵前、身份不明和故障数据
  仍可归档；不把日期、目录名字或“50–60–70–80–90”当成芯片身份或直径目标。
- 按`measurement_domain + conditions`建立测量/工况分支。当前支持对数流量比/总流量的
  线性、二次曲线和一阶滞后/延迟。不同分支保留自己的参数与输入支持域。
- 数据充分的历史块可生成有父版本的局部专家；块名不被解释为已发现的物理类别。
  独立输入激励不足时保留局部支持，不宣称两路独立增益已辨识。
- 每个`chip_id + measurement_domain + conditions + geometry`建立独立私库上下文。
  同一芯片可以有多个工作条件。未知芯片ID保留为空，不按日期补造。
- 模型、实验、匹配快照均不可原地覆盖；重复导入相同内容幂等，身份冲突明确报错。
  原始媒体不复制到数据库，不提交Git。

默认数据库为`user_data_dir()/models/response_library.sqlite3`，遵循既有`MCS_DATA_DIR`设置。
所有数据库调用在管理/预备阶段执行，不在GUI线程或控制周期内写库。

## 匹配、校准与验证

新芯片首先通过元数据筛选，再用私库`adaptation`实验匹配。每个候选用整会话留出校准评分，
每段曲线等权，不让长视频的相邻箱充当独立实验。少量数据只校准一个正的整体响应倍率，
不凭单次联合阶跃重新拟合两个独立通道增益。动态时间参数来自候选模型。

`status`可为`insufficient_data`、`ambiguous`、`unmatched`或`matched`。
至少两个适配会话才可能匹配；误差超阈值或候选过于接近时不强行选类。
误差阈值和候选差距是工程规则，不是归类概率或已校准置信区间。

`validation`必须来自完整独立会话，与适配会话不交叉。它只评价已选定模型，
不决定候选排名、倍率或时间参数。必须同时满足误差阈值并优于保持基线。
候选训练中含当前私库实验ID或会话的模型被排除，避免自己验证自己。
这些检查不替代操作者对芯片身份、采集时间和独立实验来源的核对。

初始匹配没有数据时也可以提出节点建议；有数据后使用前几个候选的分歧选点。
建议保留各模型的独立响应和方向分歧，不平均相反方向生成控制动作。
`probes`采用历史对数长度响应的分歧启发式，只排序调用者给出的、处于共同输入支持域的节点，尚未核对泵行程、
耗液、事务时长和现场状态，始终`execute=false`。

## 私库输入约定

`create-private --context`读取以下JSON结构。示例ID和工况是占位示例，不能代替真实登记：

```json
{
  "chip_id": "填写唯一芯片编号",
  "measurement_domain": "填写已核对的轴向长度测量定义",
  "conditions": {"fluid": "填写配方版本", "chip_geometry": "填写结构版本"},
  "geometry": [1.5, 50.0, 50.0]
}
```

`geometry`依次为轴向μm/px、可见宽度μm、深度μm；示例数值必须换成实际登记值。
纯像素研究可设为`null`，此时不能创建条件微米MPC。工况标签精确匹配；
缺失信息不能自动视为与已知配方或测量定义兼容。

`add-experiments --records`读取JSON数组，每条记录包含：

| 字段 | 含义 |
| --- | --- |
| `record_id`, `session_id`, `chip_id` | 唯一实验、独立会话、芯片编号 |
| `measurement_domain`, `conditions` | 与私库上下文一致的测量定义和工况 |
| `source`, `source_sha256` | 原始测量归档位置与SHA256；不是测量精度证书 |
| `pump_status` | `verified_post_replacement`、`pre_replacement`或`unknown` |
| `quality_accepted`, `admission_evidence` | 候选测量质量结论、审核依据或排除原因 |
| `role` | `adaptation`、`validation`或`archive` |
| `q_before`, `q_after` | 阶跃前/后核验回读流量，单位μL/min；不是独立实测流量 |
| `baseline_length_px` | 该次阶跃自己的合格基准轴向长度 |
| `times_s` | 相对于成功提交阶跃的递增观测时间，单位秒 |
| `lengths_px` | 同测量定义的轴向长度，缺测填`null`并保留时间槽 |

该记录接口描述**单次阶跃及其后未再发生新动作的响应**。多次动作的控制轨迹只归档，
不得拆成忽略既有输入历史的独立阶跃。长度统计口径、测量位置和采集时钟应在测量定义中固定；
历史10秒箱是候选统计量，不是独立液滴或高精度瞬时真值。

## 使用流程

```powershell
.\.venv\Scripts\python.exe tools/manage_model_library.py summary
.\.venv\Scripts\python.exe tools/manage_model_library.py catalog
.\.venv\Scripts\python.exe tools/manage_model_library.py list-private
.\.venv\Scripts\python.exe tools/manage_model_library.py create-private --context <context.json>
.\.venv\Scripts\python.exe tools/manage_model_library.py add-experiments --context-key <返回的key> --records <records.json>
.\.venv\Scripts\python.exe tools/manage_model_library.py match --context-key <key> --output <新match.json>
.\.venv\Scripts\python.exe tools/manage_model_library.py probes --context-key <key> --q-before 50 20 --nodes <节点数组.json> --output <新probes.json>
.\.venv\Scripts\python.exe tools/manage_model_library.py export --context-key <key> --output <新private_candidate.json>
.\.venv\Scripts\python.exe tools/manage_model_library.py promote --context-key <key>
```

节点文件为`[[Q1,Q2], ...]`，最多256个。`--database <路径>`可在子命令前指定独立数据库。
输出文件拒绝覆盖，便于保留对照。`promote`重新验证后生成新的共库局部专家；
仅适配实验进入该专家训练，独立验证记录继续留在私库，原共库版本保留。

历史初始化与只读回测：

```powershell
.\.venv\Scripts\python.exe tools/manage_model_library.py inventory --root <历史实验根目录>
.\.venv\Scripts\python.exe tools/manage_model_library.py import-audited --audit <已有换泵后审计results.json> --output <新导入报告.json>
.\.venv\Scripts\python.exe tools/manage_model_library.py evaluate-forward --output <新早日期回测.json>
```

导入重新核对数据集、登记清单和相关会话哈希，沿用既有排除项，另外拒绝跨阶跃几何/处理口径变化。
已明确芯片身份的记录同时进入对应历史私库，不编造微米几何或独立验证标签。
早日期回测每折只用更早日期训练，保留所有支持域/覆盖失败，并在两种形式共同支持的响应上比较。
它属于回顾性检查，未评价新芯片私库迁移或真实闭环效果。

## 实验MPC接入与在线学习

`bridge.create_private_controller()`在运行前重新匹配、核验独立验证及当前锚点，
随后冻结曲线和倍率。控制周期沿用`OutputModelObserver`修正持续偏差和暂态残差，
MPC统一求两路流量，不另叠加PI流量。

预测的测量换算复用`MeasurementAnchor`的端部修正。私库声明几何后，局部评分使用
与现有实验MPC一致的**直径空间一阶响应**，不把历史对数长度动态直接冒充直径动态。
这仍是条件几何换算和候选迁移，未自动成为独立物理精度验收。

优化计划、编码后的动作、基线和实际回读均限制在“共库输入凸包∩私库观测凸包∩已激励输入方向”内。
单输入实验只能支持该输入方向；不同基线不能制造第二路输入激励。该凸包是数据几何覆盖，
不是内部所有点稳定成滴的证明。现有设备域、比例、总流量、步幅、STOP及失败停机继续生效。

现有`tools/run_live_historical_mpc_trial.py`支持以`--private-context <key>`替换
`--historical-model`，可配`--model-library <database>`。此路线要求`--controller predictive-feedback`、
模型观察器、匹配几何及独立验证，不与额外残差模型/联合路径修正混用。
该运行器仍从50/20启动，因此私库必须在该点有观测支持；其他基准可使用后端工厂接口。
原检查模式仍不访问设备；本次开发没有启动实机实验。

运行结束并完成既有安全清理后，相关会话日志的引用和哈希自动归档到该私库；
失败、缺测和多动作历史保留，不自动改写为合格辨识实验。
慢学习通过新增合格实验、重新匹配和生成新版本完成，不在未提交的泵提案上学习，
也不在运行中悄悄切换曲线。新实验数据可改善下一版本的匹配和倍率。

导出包和匹配结果均`control_authorized=false`，不兼容正式`PlantCalibrationRecord`。
正式前端模型资格未改变。实验运行仍经过既有显式实验授权、测量校验、耗液及停机流程。

## 本次实际初始化

建立144个历史实验目录的索引；已核验的90阶段完整归档，37条响应配对进入候选训练。
两个测量处理分支共有4个基础候选，另建立1个局部单输入专家，共5个模型版本。
既有审计保留的39条动态配对中，另外2条因前后测量几何变化被排除，原因随报告保存。
登记资料只明确给出`new_chip_20261026_01`一个芯片ID，为其创建了含8条历史响应的私库。
未知身份记录仍保留，不据此声称已验证跨芯片迁移；该历史私库尚无独立迁移资格。

实际数据库及报告位于项目数据目录的`models/response_library.sqlite3`和
`experiments/model_library_20261110_v1/`，均不进入源码提交。

最终使用项目`.venv/Scripts/python.exe -m pytest -q`完整验证2199项及6个子测试通过；
仅1条既有BoTorch输入未标准化警告。新增34项覆盖归类不足、候选歧义、来源排除、
父模型泄漏、独立验证、单输入支持、MPC事务隔离、私库回流和条件直径接口一致性。
新模块及测试的`ruff check`和`git diff --check`均通过。
