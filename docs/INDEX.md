# MCS_QT 文档导航索引

> `docs/` 目录保留了自 2026-09 以来的全部研究、审计与实验过程记录（供溯源与引用，不删除、不改名）。本索引标明**当前有效核心文档**，避免在历史过程稿中迷失。

## 1. 总览、项目规范与论文规划（优先阅读）

| 文档 | 用途 |
| --- | --- |
| [../AGENTS.md](../AGENTS.md) | 最高优先级开发规范、数据有效性约定、四类复核口径与 MPC 三项调节准则 |
| [../README.md](../README.md) | 系统概览、启动方式、虚拟环境配置与安全前提 |
| [project_status_report_20261201.md](project_status_report_20261201.md) | 截至 2026-12-01 的项目综合进展汇报与证据索引 `E1`–`E8` |
| [ablation_and_mpc_experiment_plan_20261201.md](ablation_and_mpc_experiment_plan_20261201.md) | 第二章识别消融与公私库 MPC 对照实验方案 |
| [paper_series_and_nc_outline_20261201.md](paper_series_and_nc_outline_20261201.md) | 三篇论文规划（`sjr1`/`sjr2`/`sjr3`）与第一篇 *Nature Communications* 详细目录架构 |

## 2. 视觉识别、计量与标定

| 文档 | 用途 |
| --- | --- |
| [../backend/vision/README.md](../backend/vision/README.md) | 视觉模块接口、YOLO/CNN/端点/DINO 链路、周期复核与三输出契约 |
| [general_recognition_20261119.md](general_recognition_20261119.md) | 跨芯片整实验日留出的普适识别评测 |
| [recognition_hard_cases_20261119.md](recognition_hard_cases_20261119.md) | 完整液滴、未断长丝、半滴、遮挡四类复核与难例研究 |
| [recognition_control_error_budget_20261116.md](recognition_control_error_budget_20261116.md) | 视觉尺寸误差预算与控制容差关系 |
| [calibration_files.md](calibration_files.md) | 像素与物理标定文件格式（含 v2 物理球径校准扩展说明） |
| [safety_and_measurement.md](safety_and_measurement.md) | 安全状态矩阵、测量前提与故障注入验收口径 |

## 3. 公私库、预测控制与实验编排

| 文档 | 用途 |
| --- | --- |
| [project_control_route.md](project_control_route.md) | 几何估测、实测范围、工作点寻优与延迟 MPC 总路线 |
| [diameter_mpc.md](diameter_mpc.md) | 液滴尺寸 MPC 模型、约束、时域与验证边界 |
| [first_action_mpc.md](first_action_mpc.md) | 公库辅助目标反解、主动标定、测量质量对照与第四章配对设计 |
| [private_mpc_priorities_20261116.md](private_mpc_priorities_20261116.md) | 私库与公库辅助 MPC 三项调节优先级口径 |
| [restart_predictive_control_20261111.md](restart_predictive_control_20261111.md) | TS 泵停启双阶段恢复残差 MPC 与事务代价（第二篇核心基础） |
| [online_experiment_plan_20261117.md](online_experiment_plan_20261117.md) | 本片私库建库、独立验证（A1–A4）与在线 MPC 现场执行计划 |
| [../backend/campaign/README.md](../backend/campaign/README.md) | 统一实机实验执行内核（封存扫描、孤立停启、AB/BA 配对、长时自愈与审计包） |
| [../backend/pid_control/model_library/README.md](../backend/pid_control/model_library/README.md) | 公库与私库架构、分化动力学与离线研究分层 |
| [../backend/pump_hardware/README.md](../backend/pump_hardware/README.md) | TS 注射泵 1200/8/E/1 协议、停启核验与五阶段时标 |

## 4. 历史过程与专项研究档案

- 9–10 月一次性过程审阅稿（`deepseek_*`、`codex_*` 等 52 份无代码/测试依赖的文档）已于 2026-12-01 迁移归档至 [`docs/archive/`](archive/)；
- 47 个零代码/测试引用的历史一次性研究脚本已迁移归档至 [`archive/legacy_tools/`](../archive/legacy_tools/)；
- 迁移前的 100% 完整代码与文档快照永久保留在 Git 分支 `sjr-archive`，随时可查阅或恢复。
