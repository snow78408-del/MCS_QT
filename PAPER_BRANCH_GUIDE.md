# 分支 `sjr1` · 第一篇主论文工作区（*Nature Communications* 主攻）

- **暂定中文题**：测量质量先验引导的跨芯片少标定自主微流控液滴控制
- **参考英文题**：*Measurement-Quality-Guided Few-Shot Autonomous Droplet Microfluidics Across Unseen Chips*
- **完整目录架构**：见 [docs/paper_series_and_nc_outline_20261201.md](docs/paper_series_and_nc_outline_20261201.md)

## 本分支核心模块（已继承完整平台与通用底座）

- **物理计量闭环（Fig. 1d）**：`backend/vision/calibration.py`（v2）、`backend/vision/plug_geometry.py`、`tools/calibrate_physical_diameter.py`
- **可信拒识视觉与四段消融（Fig. 2）**：`backend/vision/yolo_recognition.py`（含 `robust_interior_iqr` / `channel_model_view` 可选鲁棒预处理）、`backend/vision/object_size_review.py`、`backend/vision/ablation_diagnostics.py`
- **质量感知公私库与四组消融（Fig. 3–4）**：`backend/pid_control/model_library/goal_calibration_design.py`、`steady_local_structure.py`、`paired_mpc.py`、`tools/benchmark_quality_calibration.py`
- **统一实机实验执行内核（Fig. 1b, Fig. 3, Fig. 5）**：`backend/campaign/`（`run_sealed_scan` + `SealedScanOracle` 方案 B、`run_paired_closed_loop` 方案 A Win Ratio、`run_isolated_restart` 平台时序、`write_campaign_bundle` 不可变审计包）

## 主抓 NC 论文的立即执行清单（按门禁推进）

1. **离线视觉与四组机制定型**：用 `ablation_diagnostics.py` 完成 YOLO 低阈值 PR、DINO 误拒散点、最差片左右端点有符号偏置及 `robust_interior_iqr` 鲁棒归一化对比；在四组回放（`6/5/10/10` 口径）基础上剖析“为何测量质量先验主导增益、历史尺寸单独用为何负迁移”。
2. **开发片物理校准与跨度门禁**：完成标准微米尺 + 离线收集自由球形液滴（≥30 滴）的 `calibrate_physical_diameter.py` Bland-Altman 校准；用 30 帧同档盲标跑 `decompose_window_variance` 拆解 $\sigma_{\text{meas}}$ 与 $\sigma_{\text{drop}}$；确认新片跨度通过 `check_span_feasibility`。
3. **优先交付 Fig. 5（方案 B 实机 → 方案 A 实机）**：在独立未见新芯片上执行 `run_sealed_scan`（含反向来路迟滞检验）+ `SealedScanOracle` 盲选 + 独立落点实机闭环；在提案确有分歧的新片上做 AB/BA 复位配对。
4. **NC 广度扩展收官**：在同规格跨批次主验证基础上，择实验室最成熟的一项落地（多梯级编程微滴/固化微球离线物理验证，或跨流体黏度/表面活性剂冷启动迁移）。

## 快速回归测试

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider `
  tests/test_campaign_kernel.py tests/test_physical_metrology_and_ablation.py `
  tests/test_object_size_review.py tests/test_paired_mpc.py `
  tests/test_quality_calibration_replay.py tests/test_yolo_recognition.py `
  tests/test_calibration_record.py tests/test_corpus_training.py
```
