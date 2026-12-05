# Codex P0 终极收口指令书：稳健线性内点壁线配对 + 12-04 扩库重算

- **日期**：2026 年 12 月 5 日（架构师独立实测验证数学判据后冻结规格）
- **定位**：极简外科手术式热修——只收口第 3 批唯一未过关的 **P0 壁线门禁**，并顺手重跑 **12-04 扩库曲线**，完成后全套离线前置 100% 封账。
- **安全与运行硬红线**：
  1. 全程使用 `.venv/Scripts/python.exe`；
  2. **零硬件操作**；不触碰 `E:\MCS_QT_Data\recognition\default.json`、线上默认权重与生产控制授权；
  3. **绝不覆盖任何已有分析目录**，全部写入本文指定新目录；
  4. **绝不放宽核心偏心阻断门限**：`|dy_px| >= 2.0 px` 或 `|dy_fraction| >= 0.07` 严格保持不变。

---

## 任务 1（P0）：升级 `paired_shift()` 为稳健线性内点配对，实现“4/4 故障刚性阻断 + 正常居中档精准放行”

### 架构师在 `signed_pair_final/summary.json` 上已完成实测验证的精确根因
- 上一轮 `signed_edge_polarity_pair` 的 7 段局部梯度峰本身已经非常精准（在 `A_50`、`B_50`、`2103_pi` 上均贴合真实通道壁）；
- 导致 `0/11` 放行和故障无法形成刚性配对的唯一原因，是 [backend/vision/rectified_measurement.py](file:///e:/MCS_QT/backend/vision/rectified_measurement.py#L555-L558) 的两条硬判据：
  1. `np.max(np.abs(upper - lower)) <= 1.25 px` 将斜照明下正常的 3–5% 相对通道宽差（~1.3–1.5 px）误判为失败；
  2. `np.ptp(values) <= 1.5 px` 与 `np.max(...)` 对单个端头/污点离群段零容忍，也将 `≤0.6°` 的合法微小画线倾角差一票否决。

### 冻结实现规格（修改 [backend/vision/rectified_measurement.py](file:///e:/MCS_QT/backend/vision/rectified_measurement.py) `precheck_wall_centering()`）
1. **将 `paired_shift()` 的硬极差过滤替换为逐壁稳健线性内点拟合**：
   - 保持 `dark_trough_pair` 与 `signed_edge_polarity_pair` 的 7 段局部峰提取与单峰竞争抑制逻辑不变；
   - 对上壁、下壁各自所有 `segment_eligible=True` 的分段 `(x_seg_px, dy_px)`（`x_seg_px` 为每段中心源图横坐标）分别执行稳健线性内点拟合（枚举候选点对直线，取残差 `<= 0.85 px` 的最大内点集，在最优内点集上重做最小二乘直线 `dy(x) = slope * x + intercept`；优先最大化内点数，其次最小化最大残差与平均残差）；
   - 单壁接受条件：
     - 至少 **`5/7`** 内点分段；
     - 内点跨度 `max(inlier_segments) - min(inlier_segments) >= 4`（防止全部挤在一侧）；
     - 重拟合后内点最大残差 **`<= 0.90 px`**；
   - 双壁联合几何一致性校验（全部在轴向中点 `x_mid = mean(seg_xs_px)` 处计算）：
     - 中线平移 `dy_mid = 0.5 * (y_upper_mid + y_lower_mid)`；
     - 相对宽度差 `|y_lower_mid - y_upper_mid| / span <= 0.12`（保留原有宽度一致性物理约束，取代 `<= 1.25 px`）；
     - 相对倾角差 `max(|slope_upper|, |slope_lower|) <= 0.015` 且 `|slope_upper - slope_lower| <= 0.015`；
   - `confidence = min(len(upper_inliers), len(lower_inliers)) / 7.0`，并在返回字典中附加可审计字段：`delta_span_px`、`delta_span_fraction`、`wall_slope_deltas_px_per_px`、`inlier_segments`（上下壁各自内点编号）与 `max_line_residuals_px`；
   - **安全门禁与自动居中护栏保持严格**：
     - 仍按 `wall_offset_risky(dy_mid, span)`（`|dy_mid| >= 2.0 px` 或 `|dy_mid| / span >= 0.07`）判定：未超限返回 `status = "centered", feedback_allowed = True`，超限默认返回 `status = "geometry_offset_unresolved", feedback_allowed = False`；
     - `auto_center=True` 仍要求 `|dy_mid| <= max_auto_shift_px`、`confidence >= 6/7`、且交错帧双子集复核均通过（并且保持宽度差 `<= 0.10`、倾角差 `<= 0.012`，防纯平移硬修大倾角/大宽差错误壁线）；
     - 保留 `coarse` fallback 的 warn-only 拦截属性不变。
2. **重跑完整壁线热修审计至新目录**：
   - 运行 `tools/audit_wall_centering_hotfix.py` 输出至新目录 `E:\MCS_QT_Data\analysis\wall_centering_hotfix_v2_20261205\`（严禁覆盖旧目录）；
   - **预期验收核对点（全部如实汇报，不凑数）**：
     - 4 个 12-04 真实故障（`2103_storage_pilot`、`2103_pi`、`2114_storage_pilot`、`2114_pi`）：**全部分窗 100% 阻断**，且代表窗均由 `signed_edge_polarity_pair` **刚性检出**约 `-4.1 ~ -5.9 px` 偏移（不再只依赖粗告警）；
     - 12-04 Chip A（`30_retest, 40, 50, 60, 70`）与 Chip B（`50, 60, 70`）正常居中档：**刚性 `centered` 放行**，输出绿线叠图 `overlays/overlay_wall_*.png` 供架构师肉眼验收；
     - 真实宽差超 12%（如 `fixed_50p51`）或老片真实偏心 `>= 2.0 px`（如 `11-27`）或伪壁/反光单测：**继续诚实阻断，零误放**。

---

## 任务 2：用 P0 放行后的 12-04 干净档重跑扩库学习曲线与 `G_0 → G_1` 回流预演

### 冻结实现规格
1. 复用 [tools/benchmark_library_size_curve.py](file:///e:/MCS_QT/tools/benchmark_library_size_curve.py) 重新审核 12-04 Chip A（排除确认空气段 `target_0`）与 Chip B 的干净 6/6 合格档：
   - 核实哪些档位在更新后的 `precheck_wall_centering()` 下取得 `centered` 放行且达到 6/6 窗要求；
   - 对符合统一 donor 门槛的 12-04 芯片正式纳入 `expanded_cohort` 供体池（如 Chip A 的 `30/50/60/70`、Chip B 的 `50/60/70`，严格按统一准入规则自动判定，不特判硬塞；并保留 `physical_diameter_validated = false`）；
   - 输出双队列（原 12 组 7 donor vs 扩库后 14 组新 donor 数）、常规/宽网格、多预算 `B=1,2,3` 的全指标曲线（含 `amortized_oil_per_joint_hit_ul` 与最差芯片组）以及 `G_0 → G_1` 版本化回流门禁预演；
2. **输出目录**：`E:\MCS_QT_Data\analysis\library_size_curve_v4_20261205\`（严禁覆盖 `v1/v2/v3` 旧目录）。

---

## 交付、测试与独立验收

### Codex 必须补充与运行的回归测试
- 在 `tests/test_hotfix_blur_physics_20261205.py` 中补充单元测试覆盖：
  1. 单壁存在 1 个离群段（如挂壁杂点/十字口端头）但其余 6 段线性居中时准确放行；
  2. 存在合法微倾角（`<= 0.012`）与正常斜照明宽差（`<= 10%`）且中线居中时准确放行；
  3. 宽差超 12% 或倾角差超 `0.015` 或强反光/伪壁干扰时严格阻断；
  4. 真实 `-4 px` / `-5.5 px` 刚性平移在默认模式下 100% 阻断且刚性报出 `dy_px`。
- 使用项目虚拟环境执行专项回归测试（离屏 Qt）：

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider `
  tests/test_offline_compatibility_20261205.py tests/test_offline_sprint_20261205.py `
  tests/test_hotfix_blur_physics_20261205.py tests/test_sjr1_upgrades.py `
  tests/test_campaign_kernel.py tests/test_chapter3_local_mpc.py `
  tests/test_yolo_recognition.py tests/test_chapter2_acceptance.py
```

### 一键派发给 Codex 执行的主命令

```powershell
$codex = (Get-Command codex -ErrorAction Stop).Source
& $codex exec -C "E:\MCS_QT" --sandbox workspace-write "请严格按照 docs/codex_task_p0_wall_closeout_20261205.md 中的两项冻结规格、安全红线和验收标准完成 P0 稳健线性内点壁线收口与 12-04 扩库曲线重算，补充单元测试并运行专项回归测试；全程零硬件操作，不覆写 default.json 或已有分析目录；完成后汇报逐档放行与故障刚性阻断结果、扩库前后 donor 数与关键曲线变化、输出路径、manifest 哈希与实测 pytest 结果，等待架构师独立验收。"
```
