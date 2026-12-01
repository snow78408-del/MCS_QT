# 分支 `sjr2` · 第二篇论文工作区（停启感知预测控制与长时在线自愈）

- **目标期刊**：*Lab on a Chip* / *Sensors & Actuators B* / *IEEE T-ASE*
- **核心科学问题**：在低成本停启式注射泵上，显式建模真实停启双阶段液压恢复暂态 $r(t)$、慢输运延迟与调泵事务代价，并结合在线变点检测（BOCPD/CUSUM），能否显著减少不必要的反馈纠偏并提高数小时长程运行的抗扰动恢复能力？
- **详细总规划**：见 [docs/paper_series_and_nc_outline_20261201.md](docs/paper_series_and_nc_outline_20261201.md)

## 本分支核心模块

- 重启动力学辨识与控制：`backend/pid_control/restart_response.py`、`restart_identification.py`、`predictive_feedback.py`、`adaptive_predictive.py`、`tools/fit_restart_response.py`
- 变点检测与自愈：`backend/pid_control/model_library/change_detection.py`、`change_benchmark.py`
- 统一实机实验模板：`backend/campaign/runners.py` 中的 `run_isolated_restart`、`run_paired_closed_loop`、`run_long_horizon_watch`
- 物理计量底座：`backend/vision/calibration.py`（v2）与 `tools/calibrate_physical_diameter.py`

## 决定独立成稿的核心实验清单

1. **真实芯片孤立停启脉冲采集与留出检验**：用 `run_isolated_restart` 采 ≥2 适配片段 + ≥1 独立留出片段（每段 ≥90 s），验证双阶段模型相对零补偿的真实改善。
2. **重启预测项与事务代价实机配对**：在跨度满足 `check_span_feasibility` 的新片上，对比零恢复项常规 MPC vs 重启感知稀疏 MPC 的分层 Win Ratio 与停启次数。
3. **长时运行与扰动恢复对照**：用 `run_long_horizon_watch` 完成 ≥2–3 次 3–4 小时连续运行，覆盖遮挡拒识静默保持、人工补液（显式记录介入时段）与漂移自愈恢复。

## 快速回归测试

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider `
  tests/test_campaign_kernel.py tests/test_physical_metrology_and_ablation.py `
  tests/test_mpc_target_tracking.py tests/test_online_historical_trial.py
```
