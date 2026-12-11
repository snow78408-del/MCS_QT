# MCS_QT 文档导航索引

> `docs/` 目录保留了自 2026-09 以来的全部研究、审计与实验过程记录（供溯源与引用，不删除、不改名）。本索引标明**当前有效核心文档**，避免在历史过程稿中迷失。

## 1. 总览、项目规范与论文规划（优先阅读）

| 文档 | 用途 |
| --- | --- |
| [control_tier1_paper_and_experiment_plan_20261206.md](control_tier1_paper_and_experiment_plan_20261206.md) | **【当前主用】国外控制大类一区 Top（*IEEE TIE / T-MECH / TII*，兼容 *CEJ / LOC*）论文蓝图与 `5–7 片` 务实真机方案（2026-12-06 定版）**：视觉观测器 + 历史先验热启动 + 停启恢复自适应 MPC 三支柱架构 |
| [live_shakedown_and_batch2_plan_20261209.md](live_shakedown_and_batch2_plan_20261209.md) | **【2026-12-09 Codex 现场执行指令书】批次二真机闭环实验（Chip A–E：EXP-1~4）**：含一键自动抓壁线、静态预检、逐管完整 PowerShell 命令、人工/Codex 分工节点、首片门禁与当日自动封印要求 |
| [codex_task_tier1_cleanup_and_live_bridge_20261208.md](codex_task_tier1_cleanup_and_live_bridge_20261208.md) | **Tier 1 桥接离线复核（2026-12-08，已验收并提交）**。真实视觉适配器录制帧演练、微米尺优先级、12-04 自动内壁盲测、辅助标注清理及 v3_fixed 对照仿真。 |
| [2026-12-10 真机闭环封存与图 4/5](control_tier1_paper_and_experiment_plan_20261206.md#2026-12-10-真机封存与论文主图) | 六份正式结果、五份未完成结构化运行、日志与原图留档、逐泵事务、原图抽审和投稿风险。封存目录为 `E:/MCS_QT_Data/analysis/tier1_live_closeout_20261210/`。 |
| [codex_task_tier1_live_closeout_20261210.md](codex_task_tier1_live_closeout_20261210.md) | 2026-12-10 真机全分母、原图审计、稿件主图和现场补丁的验收约定。 |
| [codex_task_pre_chip3_hardening_and_theory_20261211.md](codex_task_pre_chip3_hardening_and_theory_20261211.md) | Chip 3 上机前离线锁版任务，覆盖故障回执、等时长控时、3 s 理论及时序复核。 |
| [codex_task_measurement_continuity_fix_20261211.md](codex_task_measurement_continuity_fix_20261211.md) | 生成区测量连续性修复，覆盖入口捏断空间隔离、双级覆盖率、台阶目标防误配和原图离线回放。 |
| [codex_task_paper_final_bundle_20261212.md](codex_task_paper_final_bundle_20261212.md) | 论文终版总包任务书。三片物理芯片、11 份轨迹、Fig. 1–5 和 Tables I–IV、S1 的完成口径见[终版登记](control_tier1_paper_and_experiment_plan_20261206.md#2026-12-12-论文终版总包)。 |
| [codex_task_control_tier1_alignment_20261206.md](codex_task_control_tier1_alignment_20261206.md) | **Codex 控制一区对齐任务指令书（2026-12-06，Phase 0/1/C 已验收）**：先提交上传既有 Git 基线（`55bd7d6`），再完成一区审评、三支柱代码重构、理论证明与首轮全场景仿真 |
| [codex_task_pancake_geometry_and_chip2_calibration_20261208.md](codex_task_pancake_geometry_and_chip2_calibration_20261208.md) | 双几何、洁净片 2 与三曝光标定（2026-12-08，工程已验收）。G1 圆角扁饼与 G2 扁椭球换算、三片盲测与 70/20 真实射流门控验证。G1 M2 为待审标定推荐。 |
| [codex_task_batch1_metrology_and_live_readiness_20261207.md](codex_task_batch1_metrology_and_live_readiness_20261207.md) | **Codex 批次一 5 档配对标定与批次二真机闭环就绪指令书（2026-12-07，工程基线已验收提交 `3bcf1b4`）**：片 1 五档生成区全时程审计、观察区合并双峰解耦与补齐 `LiveOrchestratorGateway` 门控与去拖影物理计量断点 |
| [codex_task_control_tier1_hotfix_20261206.md](codex_task_control_tier1_hotfix_20261206.md) | **Codex 控制一区热修指令书（2026-12-06，已验收并提交 `7787b24`）**：修复去拖影先验口径 5 倍错配、2D 联合偏置/斜率防乒乓震荡、21 档精细 TS 编码网格与平滑 Pareto 代价，重跑 `v2` 全场景仿真 |
| [nc_evolving_expert_library_outline_20261205.md](nc_evolving_expert_library_outline_20261205.md) | （备选归档）4-Figure *Nature Communications* 跨尺度自进化专家库大纲 |
| [nc_experimental_plan_and_protocol_20261205.md](nc_experimental_plan_and_protocol_20261205.md) | （备选归档）对应 *NC* 跨尺度路线的 18–22 片三批次实验协议（v2） |
| [codex_task_p0_wall_closeout_20261205.md](codex_task_p0_wall_closeout_20261205.md) | **Codex P0 终极收口指令书（2026-12-05，已验收）**：稳健线性内点壁线配对修复与 12-04 扩库曲线重算 |
| [codex_task_hotfix_and_blur_physics_20261205.md](codex_task_hotfix_and_blur_physics_20261205.md) | **Codex 第 3 批热修与物理计量指令书（2026-12-05，任务 2–4 已验收）**：斜照明管壁预检修复、80 µs 运动拖影物理拆解、全分母摊薄耗油曲线与空气泡跨片诊断 |
| [codex_task_offline_sprint_20261205.md](codex_task_offline_sprint_20261205.md) | **Codex 离线冲刺任务指令书（2026-12-05 第 2 批，已验收）**：12-04 观察区自由球校准 $c$、历史束流图库、12-04 视觉验收、母库曲线修复与 Fig. 3 归因干跑 |
| [codex_task_compatibility_and_library_20261205.md](codex_task_compatibility_and_library_20261205.md) | **Codex 开发任务指令书（2026-12-05 第 1 批，已完成）**：管壁防 0 覆盖、YOLO 跨宽度缩放、计量契约 $c/\phi$ 与母库学习曲线预演 |
| [../AGENTS.md](../AGENTS.md) | 最高优先级开发规范、数据有效性约定、四类复核口径与 MPC 三项调节准则 |
| [../README.md](../README.md) | 系统概览、启动方式、虚拟环境配置与安全前提 |
| [project_status_report_20261201.md](project_status_report_20261201.md) | 截至 2026-12-01 的项目综合进展汇报与证据索引 `E1`–`E8` |
| [ablation_and_mpc_experiment_plan_20261201.md](ablation_and_mpc_experiment_plan_20261201.md) | （历史参考）第二章识别消融与公私库 MPC 对照实验方案 |
| [chapter2_droplet_recognition_20261202.md](chapter2_droplet_recognition_20261202.md) | 第二章识别方法、逐模块消融结果、Fig. 2 与复现入口 |
| [chapter3_mpc_experiment_plan_20261202.md](chapter3_mpc_experiment_plan_20261202.md) | （历史参考）第三章控制器离线/实机方案 |
| [paper_series_and_nc_outline_20261201.md](paper_series_and_nc_outline_20261201.md) | （旧版归档参考）原拆篇矩阵与旧版 NC 目录架构 |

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
