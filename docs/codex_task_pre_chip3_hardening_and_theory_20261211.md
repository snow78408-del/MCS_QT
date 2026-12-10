# Codex 任务指令书：Chip 3 上机前 S1 故障回执修复、等时长控时、3 s 理论复核与锁版推送（2026-12-11）

> **编制人**：架构师（Antigravity）\
> **执行人**：Codex\
> **日期**：2026-12-11\
> **Git 基线**：当前分支 `sjr1`（包含已验收未提交的 2026-12-10 T1–T5 主仓库改动）\
> **目标**：关闭《独立审视报告》中可纯离线解决的关键 P0（`S1`、`T1`），补齐明天 Chip 3 反序三臂对照所需的 `--max-elapsed-s` 正式参数（彻底消除现场临时脚本），全库回归通过后统一提交并推送至 `origin/sjr1`。

---

## 0. 执行红线

1. **虚拟环境与测试环境**：所有 Python 与 `pytest` 命令必须使用 `E:\MCS_QT\.venv\Scripts\python.exe`，设置 `$env:QT_QPA_PLATFORM = 'offscreen'`；PowerShell 5.1 语法禁止 `&&`/`||`。
2. **全程纯离线、零硬件操作**：严禁打开串口泵（COM3）或工业相机。
3. **只读保护**：
   - 严禁修改 `E:\MCS_QT_Data\recognition\default.json`（执行前后核验 SHA-256 严格等于 `64a368a77dc610f001d08ad6b6dced7dc062bc0cd6e8bcbbda6f56963bed94fc`）。
   - 严禁修改、覆盖已封存的 `E:\MCS_QT_Data\experiments\tier1_live_20261210\` 与 `E:\MCS_QT_Data\analysis\tier1_live_closeout_20261210\` 目录。
   - 本次新增的 `3 s` 理论/时序离线复核输出统一写入独立新目录 `E:\MCS_QT_Data\analysis\tier1_live_closeout_20261210_theory_audit\` 并附 `manifest.json`。
4. **安全与向后兼容红线**：
   - 严禁放宽任何硬件安全校验、`Q1 > Q2`、`Q1 - Q2 >= 0.2 µL/min`、`150 µL` 停机余量或视觉门控条件。
   - 所有新增函数参数保持默认值向后兼容，不得破坏既有 3,604 项测试。

---

## 1. 任务清单（共 4 项，依次执行）

### 任务 H1（关闭 P0-S1）：实机入口生命周期状态机与结构化异常回执

修改 `tools/run_control_tier1_experiment.py::_live_entry()`：
1. 显式追踪生命周期阶段与硬件启泵状态：
   - `lifecycle_stage` 按真实执行进展依次推进：`preflight_passed` → `video_prepared` → `camera_verified` → `system_initialized` → `pump_started` → `campaign_running` → `completed`（或在异常时停留在发生故障的阶段并记录 `failed_stage`）；
   - 显式追踪 `video_prepared: bool`、`system_initialized: bool`、`pump_may_have_started: bool`（仅在即将调用 `initialize_system()` / `start_external_tier1()` 之后置位）。
2. 正确区分“开泵前预检失败”与“开泵后安全停机”：
   - 若在 `pump_may_have_started == False` 且 `system_initialized == False` 时异常（例如 `prepare_video()` 或 `tier1_camera_preflight()` 80 µs 曝光/壁线核验超时）：停止 `archiver`（若已启动）、安全释放视频/清理编排器（不抛出误导性的 `External Tier 1 stop could not be verified` 覆盖原始异常），保留原始异常类型与消息。
   - 若 `system_initialized == True` 或 `pump_may_have_started == True`：必须执行 `orchestrator.stop()` 并核验 `orchestrator.get_shutdown_status()["ready"] is True`，如实记录 `stop_verified` 与可能的 `stop_error`，并执行 `pump_service.disconnect()`。
3. **无论成功还是任一阶段异常，始终向 `args.output` 写入结构化 JSON 回执**：
   - 正常完成时保留全部现有结果字段，并补充 `lifecycle_stage`、`pump_may_have_started`、`startup_error: None`、`live_window_settings`、`live_baseline_settings`、`max_elapsed_s`。
   - 异常退出时仍写入结构化 JSON（包含 `status: "startup_or_runtime_error"`、`lifecycle_stage`、`failed_stage`、`pump_may_have_started`、`startup_error: {type, message}`、`stop_verified`、`stop_error`、`raw_frame_archive`、`live_window_settings`、`live_baseline_settings`、`sources`），并返回非零退出码（例如 `2`），不再留下“无 JSON 回执”的盲区日志。
4. 补充 mock 故障注入单测（写入 `tests/test_tier1_live_hardening_20261210.py` 或新测试文件 `tests/test_tier1_pre_chip3_hardening_20261211.py`），严格覆盖 4 类故障：
   - 开泵前相机预检超时失败（确认持久化原始异常、不误报验停失败、返回非零）；
   - `initialize_system()` 泵参数读回失败（确认触发停机核验并持久化原始异常与验停结果）；
   - 运行中断连/运行期异常（确认验停并持久化结构化失败回执）；
   - 已启泵后 `stop()` 未就绪/验停失败（确认保留原始异常同时显式记录 `stop_verified=False` 与 `stop_error`）。

---

### 任务 H2：新增 `--max-elapsed-s` 等时长运行开关（消除现场临时脚本）

1. 在 `backend/campaign/tier1_runtime.py::run_tier1_campaign()` 新增可选参数 `max_elapsed_s: float | None = None`（校验非 `None` 时必须为有限正数）：
   - 在控制主循环读取窗口并计算 `elapsed = window.source_start_s - origin` 后，若 `max_elapsed_s is not None and elapsed >= max_elapsed_s - 1e-8`，立即正常结束循环（不派发新动作，照常执行 `finally` 安全验停），状态保持 `completed`，并在返回字典中显式记录 `max_elapsed_s` 与 `stop_reason`（例如 `"max_elapsed_s_reached"` 或 `"window_budget_completed"`）。
2. 在 `tools/run_control_tier1_experiment.py` 暴露 `--max-elapsed-s`（`type=float, default=None`，校验为有限正数），透传给 `run_tier1_campaign()` 并记录在预检与运行 JSON 中。
3. 补齐对应回归测试：验证 `max_elapsed_s=None` 默认行为不变；验证设置 `max_elapsed_s` 后三臂即使停启次数不同也会在相同相对时长处干净结束并完成验停。

---

### 任务 H3（关闭 P0-T1 + 补齐 P1 离线时序/壁线分解）：3 s 理论对齐与 2026-12-10 真机复核

1. 更新 `docs/control_tier1_theory_and_stability_20261206.md`：
   - 将固定“决策采样 $T_s=10\,\mathrm{s}$”修订为一般化窗口周期 $T_s$，显式给出两套代码工作点：离线/仿真默认（$T_s=10\,\mathrm{s}, T_{dead}=30\,\mathrm{s}, H_w=10$）与真机 `fast_live`（$T_s=3\,\mathrm{s}, T_{dead}=12\,\mathrm{s}, H_w=20$）；
   - 在 Theorem 1 中显式说明：真机观测 $y_j$ 为窗内异步新鲜合格帧的中位数，中位数与理论窗均值 $\bar D_j$ 之差并入有界测量扰动项 $\bar e_s$（保持原有递归不等式与符号一致，不夸大物理真值界）；
   - 明确写出有界可行域、安全停机、长时间壁线阻断/遮挡缺窗的适用边界及分母保留口径。
2. 编写可复现脚本 `tools/audit_tier1_live_theory_and_timing_20261211.py`，只读读取 `E:\MCS_QT_Data\experiments\tier1_live_20261210\` 中 5 份带控制轨迹的正式真机 JSON（`chip1_proposed_main_validation`、`chip1_retest_120s`、`chip2_final_comparison_pi`、`chip2_final_comparison_standard_mpc_live`、`chip2_final_comparison_proposed_retry`），输出至 `E:\MCS_QT_Data\analysis\tier1_live_closeout_20261210_theory_audit\`：
   - 调用 `tier1_theory.verify_transactions(..., Tier1Settings.fast_live(...))` 对 5 份真机轨迹做 `3 s` 下的保持可行性、死区间隔（`>= 12 s`）、非 Zeno 次数上界与观测器稳态收缩增益上界核验；
   - 逐笔确认事务统计“动作后首次壁线重获时长（s）”、“至下一次动作前有效窗比例”及“端到端各环节耗时分解（采→识、窗聚合、控制求解、五段泵事务）”；
   - 生成 `theory_and_timing_audit.json`、`theory_and_timing_audit.md` 与 `manifest.json`（含 `default.json` 前后 SHA-256）。

---

### 任务 H4：全库回归、更新索引并统一提交推送至 `origin/sjr1`

1. 更新 `docs/INDEX.md`（登记 `codex_task_tier1_live_closeout_20261210.md` 与本任务书 `codex_task_pre_chip3_hardening_and_theory_20261211.md`）。
2. 运行专项测试与全库 `pytest`，日志保存至 `E:\MCS_QT_Data\analysis\tier1_live_closeout_20261210_theory_audit\pytest_full.log`，要求 **0 failed**，且 `git diff --check` 通过。
3. 核验 `E:\MCS_QT_Data\recognition\default.json` SHA-256 严格一致，确认工作区无临时垃圾/数据文件/密钥后，将已验收的 2026-12-10 T1–T5 主仓库源码/测试/文档与本次 H1–H3 一并 `git add`、`git commit` 并 `git push origin sjr1`，核验 `git status` 干净且本地与远端 HEAD 一致。

---

## 2. 完成后简明汇报

1. 本次提交的 commit 哈希、改动文件清单与 `git status` 干净核验；
2. H1（4 类 mock 故障回执）、H2（`--max-elapsed-s`）、H3（5 份 2026-12-10 真机轨迹 `3 s` `verify_transactions` 与停启后壁线重获/端到端耗时核心摘要）的验证结果；
3. 全库 `pytest` 结果、新封存包 `manifest.json` SHA-256 及 `default.json` 前后 SHA-256。
