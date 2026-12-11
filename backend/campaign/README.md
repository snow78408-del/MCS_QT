# backend/campaign

三篇论文（`sjr1`、`sjr2`、`sjr3`）共享的轻量实机实验内核。本包**不取代也不破坏**桌面主程序的 `frontend/` 与 `backend/orchestrator/service.py`，而是将科研实机实验中共用的安全门禁、记账口径与执行模板抽取成独立、无硬件可测的统一底座。

## 模块结构

- `models.py`：`FlowPair`（强制 `Q1 - Q2 >= 0.2 µL/min`）、`WindowObservation`、`PumpTransactionRecord`（对齐 5 阶段单调时标）、`CampaignProtocol`（不可变事前冻结协议及 `protocol_sha256()`）。
- `gates.py`：跨度可行性门禁 `check_span_feasibility`（$D_{\max}-D_{\min} \ge 2\varepsilon + 2\sigma_{\text{win}} + u$）、基线稳态与漂移门禁 `check_baseline_ready`、连续窗口保持验收 `evaluate_hold_qualification`、与 [AGENTS.md](../../AGENTS.md) 优先级一致的分层配对 `compare_paired_win_ratio`。
- `protocols.py`：极简插件协议 `CampaignController`、`ChangeDetector`、`BenchGateway`（真实台架适配器或离线 Mock 均可注入）。
- `runners.py`：标准实验模板包括
  - `run_sealed_scan` + `SealedScanOracle`：单次封存网格扫描（含反向来路迟滞核查）与方案 B 盲选预言机（低覆盖/失败尝试全记账）；
  - `run_isolated_restart`：孤立原流量停启及双向阶跃事件对齐采集；
  - `run_paired_closed_loop`：AB/BA 复位配对闭环对照（禁止跨补液、超漂移自动拦截、自动输出 Win Ratio）；
  - `run_multi_arm_closed_loop`：按指定顺序轮换多臂，复用基线与验停流程，保留复位、超时、不可比和未执行记录；以主动达标、确认停启、额外纠偏和最终油水比逐级比较。
  - `run_long_horizon_watch`：数小时连续监控（遮挡/低覆盖自动静默保持、可插拔变点检测、结束强核验停泵）。
- `bundle.py`：`write_campaign_bundle` 生成拒绝覆盖的不可变审计包（`protocol.json`、`result.json`、`manifest.json`，绑定 `git_sha`、视觉模型与物理标定 SHA256）。
- `chapter3_controllers.py`：本片整定 PI、冻结模型 MPC、稀疏自适应 MPC 和普通在线 MPC。离线归档曲线对照通过 `tools/benchmark_chapter3_local_mpc.py` 执行，真实设备只使用通过本片独立验证的参数与观测。
- 用于有时间漂移的实机预演时，可在协议的 `metadata.chapter3` 中设置 `record_baseline_drift=true`。各臂使用复位后的实测基线，继续采集并保留探索性结果。基线差超限的配对在正式胜负中标记不可比。

## sjr1 离线验证与实机接口

- `decoupled_controller.py` 接受同一芯片、同测量口径的合格 `calibration_nodes`。落点按达标概率、路径停启数和油水比排序。每次确认动作后用新观测重规划，目标带内保持。该控制器是稳态模型与事件触发对照，动态辨识配对使用既有的 `paired_mpc` 路径。
- 调用方可传入 `TargetAuthority`，登记当前芯片已确认的尺寸带和带有尺寸证据的安全流量点。尺寸带之外须有安全网格上的有界可达路径，否则保持并记录 `out_of_domain_rejected`。安全流量点约束计划路径，每次启步和回执登记请求、编码、读回及计量参数。
- `ReplayFrameBenchGateway` 可显式接收已完成整套光学复核的归档区间，用于离线控制器诊断。几何门禁与遮挡注入仍先于光学测量，结果继续使用条件等效直径。
- `LiveOrchestratorGateway` 从 `SystemSnapshot.pump_state` 读取回读参数，从 `recognition` 读取源帧及测量质量。默认按预期轮询数计算覆盖，跨窗去重并排除当前动作前的尺寸样本。Tier 1 可选新鲜帧覆盖；通过安全门控、独立帧数量、首末跨度、最大相邻间隔及有效比例后才更换覆盖分母。可用油水体积由调用方传入。
- Tier 1 的 3 s 真机新鲜帧口径要求至少 6 个新鲜帧、5 个有效帧、跨度 1.5 s，且相邻帧间隔最多 0.8 s。网关、监督器和稳态检查共用 `--min-fresh-valid-ratio`，默认 0.75。遮挡、壁线异常、静态伪影、真射流、证据缺失及回读变化仍整窗清零。
- 显式启用 `--min-upstream-ribbon-reach 0.5` 后，局部入口捏断仅允许与入口液丝间隔至少半个通道宽、且逐候选审核合格的完整下游液滴进入反馈。抓壁线时可按流向选用 `--upstream-pinch-margin-widths 1.5`，抓拍回执和叠图记录实际退距。
- 三臂共用基线时可传入 `--shared-baseline-um` 和 `--schedule-offsets "0:+2,120:-2"`，所有台阶必须落入 `--confirmed-band`。闭环首目标至少偏离基线一个容差，保持实验可显式传入 `--allow-hold-only-target`。
- 实机调用方需在独占控制会话内注入 `flow_executor(q1, q2, kind=...)`。回执给出实际回读及停泵发起、停泵确认、写入确认、重启发起和运行确认的单调时标。退出通过编排器 `stop()` 并读取验停状态。桌面编排器目前未注册此网关作为控制入口。
- 视觉候选消融可用 `tools/benchmark_sjr1_route1_v2.py --candidate-ablation OUTPUT_JSON` 执行。主动标定回放支持 `tools/benchmark_sjr1_decoupled_mpc.py --start-oil 50 --output OUTPUT_JSON`。固定扫档、仅私库主动选档、公库质量和质量加历史尺寸四组共用稳态预测模型的基础形式、预算和验收口径。

## 控制一区多台阶入口

- `tier1_supervision.py` 在同一入口完成去拖影与等效球径换算，并逐窗判定墙线、静止污点、遮挡、覆盖率和长丝证据。仅监督批准窗可更新控制器。计量状态默认 `provisional_blur_physics`。
- `Tier1Metrology.from_calibration_file()` 校验版本、曝光、截面及流量适用域。待审档案需显式使用 `allow_unaccepted=True` 加载做离线诊断。线上运行需传入同一已验收档案及 `Tier1LivePreflight` 五项证据。
- `LiveOrchestratorGateway` 注入 Tier 1 计量时从同帧 `generation_measurement` 读取完整柱塞轴长。调用方可提供 `wall_status_provider` 和 `special_case_checker`，也可由快照携带对应证据。门控所需字段缺失时该窗保持未决。结果包含帧身份、捕获到识别与聚合时长。控制运行器继续记录求解及五段停启耗时。
- `tier1_control.py` 通过 `CampaignController` 提供五臂及 `set_target()`。`tier1_runtime.py::run_tier1_campaign` 按 `ReferenceSchedule` 运行、验证请求及编码和回读、检查油量并记录确认停启。注入实机网关须提供已验证计量、完整监督元数据和五项事务时标。
- `--max-elapsed-s` 以基线锚定窗末为原点，在窗口采完后按窗起点决定是否结束；截止窗不提交控制动作，结束后继续核验停泵。live 结果 JSON 记录生命周期、截止原因、原始异常、验停状态及原图归档。开泵前失败通过视觉适配器释放相机。
- 初始化后、启动输注前重新核验实时内壁与实际曝光。首个相机样本证据不足时，最多等待 5 秒收集新帧，仍需通过相同门槛才能启动。
- Tier 1 实时内壁优先用同一采集会话中、测量帧之前 3 秒内的原始相机样本验证。液滴尺寸继续使用对应识别帧，壁线和尺寸门槛沿用原规则。
- 固定视野可传入 `--fixed-view-patches x1 y1 w1 h1 x2 y2 w2 h2`。坐标来自已通过壁线预检的原图，两块静态参照均须在测量带外。运行时逐测量帧确认视野，沿用已登记的壁线及标尺和同帧完整滴测量。
- `--settle-after-start` 把已设置的 `--response-wait-s` 同样用于首次输注后的过渡期。过渡窗仍记录并占用原有基线时间预算，过渡结束后按原规则核验完整成滴和稳态。
- 使用同一芯片、成像输入和起始流量对照时，先运行一次固定流量 `open_loop` 取得连续 5 窗、至少 15 秒的稳态回执。三个闭环臂均传入该回执 `--shared-baseline-receipt`，使用同一锚定直径。每臂等待一个当前有效成滴窗确认实时反馈可用，并核对泵回读。可用 `--steady-baseline-max-duration-s` 限定该等待。
- 操作员要求使用最后一个合格窗作参考时，增加 `--shared-baseline-last-valid`。回执记录此选择，三臂仍共享同一个参考值。
- 壁线静态预检可沿用生成区在线校验的对比度和极性处理。`capture_tier1_live_walls.py --registered-walls` 用当前同视野的奇偶两组帧重新核验已合格壁线，并保留能够单帧核验的原图。`--measurement-x-range-px` 指定直道测量范围，扩展后的壁线须由两组新帧重新核验。
- `tools/run_control_tier1_experiment.py --output NEW_JSON` 离线演练多台阶、遮挡与域外拒接。可用 `--capture`、`--phase` 和 `--bundle` 指定保存好的录制做回放。显式 `--mode live` 使用 3 s fast-live 配置，默认新鲜帧门槛为 5 帧、跨度 1.5 s、最大间隔 0.8 s、有效比例 0.9。基线默认在 180 s 内等待至少 5 个合格连续窗和 15 s 稳态，以中位数锚定。上游液丝伸入不足 0.5 或位置未决的疑似液丝帧丢弃尺寸。可用 `--help` 查覆盖、基线和液丝伸入参数。完整压力场景通过 `tools/benchmark_control_tier1_sim.py` 在新目录封存。[模型与理论假设](../../docs/control_tier1_theory_and_stability_20261206.md)
- 批次一录制演练同时传入 `--calibration` 和 `--generation-audit`，输出到新的结果目录。该路径以真实归档帧驱动生产网关接口，并通过模拟泵获得所有事务回执。
- 批次一分析各阶段可用 `--output` 指定同一个独立分析目录。观察区 70/20 档默认使用 `[100, 180)` 秒，按原图确认的冲洗时程可用 `--observation-70-start-s` 调整。封存后，标定档通过 `manifest_sha256` 关联逐帧哈希。清单记录标定正文去掉该反向链接字段后的规范 JSON 哈希。
