# backend/campaign

三篇论文（`sjr1`、`sjr2`、`sjr3`）共享的轻量实机实验内核。本包**不取代也不破坏**桌面主程序的 `frontend/` 与 `backend/orchestrator/service.py`，而是将科研实机实验中共用的安全门禁、记账口径与执行模板抽取成独立、无硬件可测的统一底座。

## 模块结构

- `models.py`：`FlowPair`（强制 `Q1 - Q2 >= 0.2 µL/min`）、`WindowObservation`、`PumpTransactionRecord`（对齐 5 阶段单调时标）、`CampaignProtocol`（不可变事前冻结协议及 `protocol_sha256()`）。
- `gates.py`：跨度可行性门禁 `check_span_feasibility`（$D_{\max}-D_{\min} \ge 2\varepsilon + 2\sigma_{\text{win}} + u$）、基线稳态与漂移门禁 `check_baseline_ready`、连续窗口保持验收 `evaluate_hold_qualification`、与 [AGENTS.md](../../AGENTS.md) 优先级一致的分层配对 `compare_paired_win_ratio`。
- `protocols.py`：极简插件协议 `CampaignController`、`ChangeDetector`、`BenchGateway`（真实台架适配器或离线 Mock 均可注入）。
- `runners.py`：四套标准实验模板——
  - `run_sealed_scan` + `SealedScanOracle`：单次封存网格扫描（含反向来路迟滞核查）与方案 B 盲选预言机（低覆盖/失败尝试全记账）；
  - `run_isolated_restart`：孤立原流量停启及双向阶跃事件对齐采集；
  - `run_paired_closed_loop`：AB/BA 复位配对闭环对照（禁止跨补液、超漂移自动拦截、自动输出 Win Ratio）；
  - `run_long_horizon_watch`：数小时连续监控（遮挡/低覆盖自动静默保持、可插拔变点检测、结束强核验停泵）。
- `bundle.py`：`write_campaign_bundle` 生成拒绝覆盖的不可变审计包（`protocol.json`、`result.json`、`manifest.json`，绑定 `git_sha`、视觉模型与物理标定 SHA256）。
