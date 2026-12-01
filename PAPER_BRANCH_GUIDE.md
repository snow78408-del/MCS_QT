# 分支 `sjr3` · 第三篇论文工作区（二维油水等直径低耗油调控与功能微滴/包封制备）

- **目标期刊**：*Lab on a Chip* / *Analytical Chemistry* / *Small Methods*
- **核心科学问题**：解除固定水相一维约束后，在 `(Q1, Q2)` 平面构建稳定成滴且防合并的二维等直径流形，能否在保持相同目标直径与产出单分散性（CV）的前提下显著减少连续油相消耗，并落地功能微球制备或微珠包封应用？
- **详细总规划**：见 [docs/paper_series_and_nc_outline_20261201.md](docs/paper_series_and_nc_outline_20261201.md)

## 本分支核心模块

- 二维油水响应与多目标控制：`backend/pid_control/mpc.py`、`backend/pid_control/model_library/local_transition_goal.py`、`differentiated_dynamics.py`、`tools/benchmark_mpc_priorities.py`
- 下游统计与防合并监测：`backend/vision/bead_counter.py`、`crossing_statistics.py`、`object_size_review.py`
- 统一实机实验模板：`backend/campaign/runners.py` 中的 `run_sealed_scan`（设置 `allow_q2_control=True` 跑 2D 网格）与 `run_paired_closed_loop`（第 4 层 `final_q1_q2_ratio` 胜负评估）
- 物理计量底座：`backend/vision/calibration.py`（v2）与 `tools/calibrate_physical_diameter.py`

## 决定独立成稿的核心实验清单

1. **独立 `Q2` 激励与二维留出验证**：执行 `online_experiment_plan_20261117.md` 中的 `A1–A4` 双通道块，确认存在可分辨的 `Q2` 响应与稳定二维等径区间（严守 `Q1 - Q2 >= 0.2 µL/min`）。
2. **三组省油实机对照**：固定水相 1D 控制 vs 普通 2D 控制 vs 低耗油三级优先级 2D MPC；同时报告 `Q1/Q2`、实际 `Q1`、累计耗油、单位合格水相耗油量与生成通量。
3. **下游物理防合并与制备验证**：离线收集低油水比产物核验零合并率与物理 CV；若做水凝胶微球固化，独立核验固化引起的尺寸缩胀变化。

## 快速回归测试

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider `
  tests/test_campaign_kernel.py tests/test_physical_metrology_and_ablation.py `
  tests/test_mpc_priority_replay.py tests/test_mpc_controller.py `
  tests/test_differentiated_dynamics.py
```
