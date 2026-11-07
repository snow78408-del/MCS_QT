# Q2正式起点与切换前预测检查点

Q1验证7/8轮使用`q1_validation_V_up_20261030`与`q1_validation_V_down_20261030`。
固定65/22.5↔70/22.5，各300秒，固定30秒启动段，每轮重新补满1000μL、上限900μL。
stage_gates.role=validation，prediction.required=true，protocol=q1_static；
bundle_path和bundle_sha256绑定同一个`tools/q1_static_prediction.py`封存包。
该包仅从前六组建立常数/线性/双线性候选，整轮留出中心MAE选主模型，预测不输入近期尺寸。
分布为按轮/段/检出帧/候选平衡的经验加性残差迁移，假设与测量未验收状态明确保留。
两点中心、目标带概率、经验90%区间在任一验证启泵前封存；第八轮仍使用同包。
预检绑定源码、新芯片、相机、参考图和壁线，事务前再核验本地预测副本；不使用旧Q2动态基线工作进程。
用户本日明确延期人工端点审核，验证因此为探索性、测量未独立验收，不自动授予闭环资格。

原图写入和清单落盘后，`latest.png`只是可替换预览。Windows查看器占用它导致
替换PermissionError时，采集继续保存原图，心跳与报告明确记录
`preview_publish_errors`、`last_preview_error`和`latest_persisted_image`。
预览可能滞后；复核应按清单读取不可变原图，几何保护继续使用实时guard_frame。
原图、清单、预览复制或其他I/O错误仍触发原有停泵路径，不降低采集完整性要求。

2026-10-30新增Q1设计前6轮采集支持：`q1_design_C0_20261030`、
`q1_design_X20_up_20261030`、`q1_design_X25_down_20261030`、
`q1_design_X25_up_20261030`、`q1_design_X20_down_20261030`、`q1_design_C1_20261030`。
仍须完整计划通过离线预检和当前芯片几何登记，不允许raw-only正式采集。
两针每轮确认1000μL，上限固定900μL；中心角色为sham，其他为training，prediction.required=false。
这些计划要求readiness.mode=`fixed_startup_30s`、remind_after_s=30、maximum_wait_s=45：
从核验启泵返回时刻计算固定30秒启动段，期间持续检查记录、停止、暂停及完整块余量；
调度延误超过45秒结束。没有人工就绪代填，也不依赖检测结果决定起点。
验证7/8轮尚未纳入采集白名单：必须先实现独立的静态分布预测冻结，不能借用旧Q2动态检查点。
本支持不代表现场几何、端点精度、备液和存储试采已经通过。

新芯片中心试采可用`tools/run_constant_observation.py`，固定profile为
`center_trial_67p5_22p5_20261030`，67.5/22.5μL/min、最多120秒，
两针确认1000μL；保留既有启动前10秒存储试采、30秒背景和最终核验停泵。
该轮只保存原图和设备记录，不代替正式C0或几何/测量验收，结束后重新补满再运行正式轮次。

新增检查点只用于带 `stage_gates` 的Q2固定两段计划。旧计划保留原计时行为；
预检会输出 `stage_gates_enabled`、`readiness_mode` 和 `prediction_required`，不能把旧计划误当已启用。
当天芯片、相机、补液、当前参考及设备生命周期条件仍须按原流程满足；默认不连接硬件。

## 1. 现场确认第一段起点

启泵后标记 `awaiting_operator_ready`，相机继续存原图、累计用液。
程序生成一次性 `readiness_request.json`，只接受本次请求、当前会话的明确人工确认。
**不运行“每帧识别通过才开始”的门槛**。操作者确认双壁及完整滴两端可见后，
才记录第一段观测起点，完整采集300秒。第二段从事务后立即观测，不再次等液滴恢复。

默认30秒提醒而非失败；等待中不断重新检查够不够完整两段、60秒切换预留和10μL余量。
最多等待90秒，余量不足可更早结束；超时沿既有最终停泵路径退出，保留原图和计量，
没有自动重启、无限等待或清零。暂停本次有界实验意味着安全结束，不从半截自动续跑。

只有收到现场人员明确确认后才执行以下文件确认命令；不可根据算法结果自动代填：

```powershell
.venv/Scripts/python.exe tools/q2_gate_control.py --session <当前采集目录> --action ready --operator <人员标识> --walls-visible --complete-droplets
.venv/Scripts/python.exe tools/q2_gate_control.py --session <当前采集目录> --action stop
.venv/Scripts/python.exe tools/q2_gate_control.py --session <当前采集目录> --action pause
```

辅助命令只写控制文件，不连接设备；`stop`/`pause`走现有STOP检查，须等待会话确认停泵。
过期、旧会话或缺少明确确认的响应不能启动正式计时。

## 2. 第二段切换前保存预测

验证计划必须启用预测保存，训练及对照可不启用。模型包在设备连接前核验并固定字节副本，
核对芯片、会话组、相机参数、当前参考、视觉源码及基线计算源码哈希。验证块不能列为训练块。
目录写入和模型双向数值计算也先做预检，避免带流时才发现明显错误。

第一段结束后，固定当时已经落盘的原始清单快照。在独立进程计算最后60秒：
每0.2秒格首张，10秒箱至少40张原图/10格完整候选，6箱至少5箱合格。
使用这些箱的中位数作初值；事前趋势只使用这6个前段箱。没有有效候选不填零。
这条基线方法名为 `tail60_fresh_pipeline_5hz_v1`：每次基线创建新管线，
不沿用其他块的时序识别状态。**训练模型的初值也必须按同一方法计算；旧模型不能直接冒用。**

保存一阶/FIR模型预测、保持值、事前趋势的后300秒曲线及SHA256，读取复核后才允许停启改流量。
预测保存后仍再次检查停止请求、预算和文件哈希。观测起点随后绑定到独立日志，预测数值不变。
不判断预测“准不准”才允许切换；程序从不读取第二段观测来决定是否启动它。

默认计算上限20秒（可显式设置，不得超过30秒），计算时继续采集和生命周期检查，
第一段结束至第二段开始的计算加事务总预留60秒。计算超时、无足够基线、写入失败、
身份/源码不匹配或停止请求都不发送目标命令，并由原 finally 清理路径核验停泵。
子进程终止后回收，不遗留后台计算；已采第一段不会删除。

支持固定Q1=70、Q2=20/25，输出条带像素。暂不支持其他流量或任意外部计算命令。
登记几何和原有静态参考保护仍启用；该检查点不授予物理测量或MPC控制资格。

## 配置与冻结文件

显式记录用户即时计时要求时，`readiness.mode` 可为
`automatic_after_verified_start`；同时必须提供 `protocol_amendment.source` 和
`first_stage_start: immediately_after_verified_pump_start`。它只改变首次计时，
不生成任何人工就绪确认，不绕过预算、位置保护或切换前预测保存。

固定相位强度标定可通过 `measurement_profile: {phase_intensity_scale: 2.0}`
同时登记到拟合候选、冻结包和验证计划。三者必须一致；冻结包额外绑定管线工厂源码。
缺省仍为1倍。标定不能替代独立端点精度验收，未验收的采集须保留该状态。

将下列对象放入完整采集计划；训练/对照的 role 改为 `training`/`sham` 并将 prediction.required 设为false。
验证计划仍需顶层 `study_id`，以及原有 `session_id`、现场条件和设备配置。

```json
{
  "stage_gates": {
    "schema_version": 1,
    "role": "validation",
    "readiness": {"mode": "operator", "remind_after_s": 30, "maximum_wait_s": 90},
    "prediction": {
      "required": true,
      "timeout_s": 20,
      "bundle_path": "<已冻结模型文件>",
      "bundle_sha256": "<完整SHA256>"
    }
  }
}
```

拟合完成后的候选JSON需包含 `baseline_method`（上述同口径名称）、`training_block_ids`、
`primary_model` 和 `models`。一阶模型为 `{kind: fopdt, gain, tau_s, delay_s}`；
FIR为 `{kind: fir, knots_s, coefficients}`，结点由0起严格递增，系数个数比结点少1。
参数均为对数相对滴长对Q2对数变化的响应。冻结工具只打包已拟合参数，不进行拟合或自动验收：

```powershell
.venv/Scripts/python.exe tools/freeze_q2_prediction_bundle.py --plan <验证计划.json> --candidate <同口径拟合候选.json> --output <新冻结包.json>
```

将输出路径及打印的哈希填入两份验证计划；两个验证使用同一个冻结包，不能看完第一块后重拟合。
工具拒绝覆盖旧冻结文件。若更新模型、参考、相机设置或测量源码，须重新冻结并声明验证状态变化。

## 审计与验证

保留 readiness_request/confirmation/accepted、frozen_prediction_bundle、原始清单快照、
prediction_request/candidate、prospective_prediction、prediction_seal 和 prediction_observation_binding。
曲线封存发生在改流量事务之前；实际命令起点和回读时间沿用原日志，缺失仍记缺失。

无设备测试覆盖晚确认、提醒、超时、余量不足、旧确认、保存先于命令、子进程失败/取消/超时、
停止/暂停、键盘中断、磁盘错误、篡改预测、启动前模型失配、完整finally停泵路径，以及不读后段数据。
2026-10-25项目虚拟环境验证：相关测试50项通过；完整回归1387项、6个子测试通过（102.40秒），未连接设备。
使用旧F1末60秒300张原图实跑独立预测进程约4.64秒，6箱有效；该结果只验证运行和耗时，
使用的是测试参数与未验收旧几何，不是新模型预测验收，也不保证现场耗时。

```powershell
.venv/Scripts/python.exe -m pytest tests/test_q2_capture_gates.py tests/test_q2_lab_capture.py tests/test_next_day_capture_profiles.py -q
.venv/Scripts/python.exe -m pytest -q
```
