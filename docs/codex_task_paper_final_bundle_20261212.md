# Codex 任务指令书：论文终版数据总封存、Fig. 1 / 升级版 Fig. 5 出图与 IEEE 投稿全表生成（2026-12-12）

> **编制人**：架构师（Antigravity）  
> **执行人**：Codex  
> **日期**：2026-12-12  
> **Git 基线**：分支 `sjr1`，`HEAD = 036c32cafc45fa4d5bc83171d13fd3c86e28d744`（工作区干净，全库 3,654 passed）  
> **已确认物理芯片身份（用户于 2026-12-11 明确确认）**：
> - **Physical Chip 1（2026-12-10 Chip 1）**：双台阶在线自纠偏（`chip1_retest_120s`）+ 真实 20 s 黑纸遮挡与 1 min `90 µm` 域外拒接（`chip1_proposed_main_validation`）+ 固定流基线；
> - **Physical Chip 2（2026-12-10 Chip 2）**：同片正向三臂对照 `discrete_pi → proposed → standard_mpc`（`63.1 → 59.1 µm`）；
> - **Physical Chip 3（2026-12-11 Chip 4 & `chip5_session_01`，用户确认未换片、为同一物理芯片双会话）**：
>   - **Session 1**（`chip4_offset_*`，`66.7 → 62.2 µm`）：`standard_mpc`（3 次停启）vs `discrete_pi`（2 次）vs `proposed`（2 次）；
>   - **Session 2**（`chip5_session_01_*`，`65.9 → 61.9 µm`，一管 1000 µL 油零补液）：严格反序 `standard_mpc → proposed → discrete_pi`（与 Physical Chip 2 构成跨片 **AB / BA 反序配对**）。
> - *(2026-12-11 早期 `chip3_*` 为换片前未进闭环芯片，与全部报错/中止试跑一并诚实保留在全分母附录中。)*

---

## 0. 执行红线

1. **虚拟环境与测试环境**：所有 Python 与 `pytest` 命令必须使用 `E:\MCS_QT\.venv\Scripts\python.exe`，设置 `$env:QT_QPA_PLATFORM = 'offscreen'`；PowerShell 5.1 语法禁止 `&&`/`||`。
2. **全程纯离线、零硬件操作**：严禁连接串口泵或相机。
3. **只读保护**：
   - 严禁修改 `E:\MCS_QT_Data\recognition\default.json`（执行前后核验 SHA-256 严格等于 `64a368a77dc610f001d08ad6b6dced7dc062bc0cd6e8bcbbda6f56963bed94fc`）。
   - 严禁修改、移动或覆盖任何既有 `E:\MCS_QT_Data\experiments\*` 或 `E:\MCS_QT_Data\analysis\*` 历史封存目录。
   - 本次全部产出统一写入独立新总包目录：
     `E:\MCS_QT_Data\analysis\tier1_paper_final_bundle_20261212\`
4. **科学诚实口径红线**：
   - 明确登记 `physical_diameter_validated = False`、`acceptance_status = "accepted_in_chip_bias_observed"`，主文与图轴统一称为去拖影体积等效球径估计（Estimated equivalent diameter, µm），并显式保留 12-04 无偏跨片盲测偏差 `+4.64 µm`（G1 M2）。
   - 严禁把 12-11 的 `chip4` 与 `chip5_session_01` 算成两片不同物理芯片，必须明确标注为 **Physical Chip 3 (Session 1 & Session 2)**。
   - 全部实机与仿真汇总均保留严格全分母（包括所有失败、中止、基线拒收与断窗计数）。
5. **暂不自动 commit/push**：完成后保持工作区可审阅，等待架构师审图与审表通过后再提交推送。

---

## 1. 任务清单（共 4 项，依次执行）

### 任务 P1：全真机 3 独立物理芯片联合总封印 + 全 11 份闭环轨迹 3 s 理论/时序核验

编写可复现脚本 `tools/build_tier1_paper_final_bundle_20261212.py`，只读整合全部上游封存数据：
- 12-08 片 2 双几何标定与 M2 复核：`E:\MCS_QT_Data\analysis\chip2_pancake_exposure_metrology_20261208\` 与 `chip2_pancake_exposure_metrology_20261208_m2_review\`
- 12-08 T3 无偏 12-04 盲测与 `v3_fixed` 522 案仿真：`E:\MCS_QT_Data\analysis\tier1_cleanup_and_live_bridge_20261208\`
- 12-10 真机封印与理论时序复核：`E:\MCS_QT_Data\experiments\tier1_live_20261210\`、`tier1_live_closeout_20261210\`、`tier1_live_closeout_20261210_theory_audit\`
- 12-11 真机实验与连续性修复实证：`E:\MCS_QT_Data\experiments\tier1_live_20261211\`、`tier1_live_chip4_and_order_comparison_20261211\`、`tier1_live_chip5_session_01_20261211\`、`tier1_continuity_fix_validation_20261211\`

产出写入 `E:\MCS_QT_Data\analysis\tier1_paper_final_bundle_20261212\`：
1. `live_three_chip_master_summary.json` 与 `live_three_chip_master_summary.md`：
   - 完整登记 12-10 + 12-11 全分母（正式闭环运行 11 份 + 固定流基线 + 全部早期失败/中止/报错试跑记录）；
   - 对 **全部 11 份正式真机闭环轨迹**（12-10 的 5 份 + 12-11 Physical Chip 3 Session 1 & Session 2 的 6 份）统一调用 `backend.campaign.tier1_theory.verify_transactions(..., Tier1Settings.fast_live(...))`，核验每一份的：合法保持窗比例、确认停启数、最短相邻停启间隔（与 `12 s` 比较）、非 Zeno 严格次数上界、稳态观测器最大收缩率 $\rho_{\max}$（与理论上界 `0.9524` 比较）；
   - 统计全部真实确认停启事务（12-10 的 17 笔 + 12-11 的 13 笔 = 30 笔）的编码/回读一致性、五阶段耗时 P50/P95、以及逐运行采→识 P50/P95（量化接入固定视野前后从 `177–497 ms` 降至 `66–97 ms` 的实测提速）与 MPC 求解 P50/P95；
   - 逐臂统计在线观测器斜率 $\hat g$ 与偏置 $\hat b$ 的演化轨迹（清晰呈现同一先验 `-13.32 µm` 在 Physical Chip 2 自动收敛至 `-9.71 / -9.94`、在 Physical Chip 3 自动收敛至 `-15.38 ~ -16.10`）；
   - 同时保留“严格连续 5 窗稳态”与“末次动作 18 s 恢复后全部合格窗带内率及末 5 有效窗 MAE”双口径，另列闭环净耗油与总耗油，做到无歧义、无遮掩。

---

### 任务 P2：生成全新出版级 Fig. 1（系统与三支柱架构图）与升级版 Fig. 5（跨两片 AB/BA 反序三臂总图）

编写可复现脚本 `tools/tier1_paper_final_figures_20261212.py`，严格沿用 `tools/control_tier1_sim_figures.py` 与 `tools/tier1_live_figures_20261210.py` 的视觉规范（IEEE 双栏宽 7.25 in、Arial 字体、统一克制学术色板、600 DPI PNG + 矢量 SVG，必须全部通过 `audit_panel_alignment.py`、`audit_pdf_text.py`、`audit_figure_collisions.py`，要求 **0 failures、0 warnings**），输出至 `E:\MCS_QT_Data\analysis\tier1_paper_final_bundle_20261212\figures\`：

1. **Fig. 1**（`fig1_system_architecture_and_control_loop.{png,svg}`）：**系统硬件链路、故障容错视觉观测器与稀疏停启 MPC 三支柱架构总图**
   - 用矢量模块框图清晰呈现完整闭环数据流：
     - **A. Generation-Zone Imaging & Fault-Tolerant Visual Observer**：嵌入 1 张裁剪清晰的 50×50 µm 生成区真实微流控原图插图（带 `50 µm` 标尺，来自 `chip5_session_01_full_straight_wall_frame.png` 或 `chip2`），依次连接 `Fixed-view static alignment / Wall centering` → `YOLO + CNN plug & inlet-neck isolation` → `4-class supervisory gate (occlusion / jetting / half-drop / artifact)` → `80 µs motion-deblurred volume-equivalent sphere estimator`；
     - **B. Prior-Guided Joint Observer & Restart-Aware Sparse MPC**：展示 `Cross-chip historical prior (g₀ = -13.32 µm)` + `Online 2-state joint observer (b̂, ĝ)` + `Two-stage restart residual R(t)` + `Quantized TS grid E(q), Q₁ > Q₂, λ_tx & λ_oil cost` + `TargetAuthority domain guard`；
     - **C. Quantized Stop-Start Actuation & Real-Time Timing Budget**：底部单行精炼时间预算条，标注全部实测 P50/P95 延迟（`Capture→Recog: 78–97 ms` | `MPC Solve: 0.5 ms` | `5-stage TS Pump Stop–Write–Restart: 3.42 s` | `Observation Window: 3.0 s` | `Dead-time T_dead: 12 s`）。
2. **升级版 Fig. 5**（`fig5_cross_chip_abba_live_comparison.{png,svg}`）：**跨两片独立物理芯片（Physical Chip 2 & Physical Chip 3）严格 AB/BA 反序三臂闭环对照主图**
   - **面板 a/b（左侧，Physical Chip 2 · 12-10，顺序 `PI → Proposed → Std MPC`，`63.1 → 59.1 µm`）**：直径轨迹（叠加目标线与 `±1 µm` 容差带）+ 量化 `Q1` 阶梯与确认停启三角标；
   - **面板 c/d（右侧，Physical Chip 3 Session 2 · 12-11，严格反序 `Std MPC → Proposed → PI`，`65.9 → 61.9 µm`，一管油零补液）**：直径轨迹（叠加目标线与 `±1 µm` 容差带）+ 量化 `Q1` 阶梯与确认停启三角标；
   - **面板 e（下左）**：3 轮 9 次实机总停启次数与达标概况对比柱图（按 Chip P2 / Chip P3-S1 / Chip P3-S2 分组堆叠或并列标注：`Proposed 2+2+2=6` vs `Std MPC 2+3+2=7` vs `PI 5+2+2=9`，标注 Chip P2 PI 首阶未达标）；
   - **面板 f（下中）**：在线联合观测器跨片斜率收敛轨迹图（从统一先验 `g₀ = -13.32 µm` 出发，实测曲线清晰分化收敛至 Chip P2 `-9.71 / -9.94` 与 Chip P3 `-15.38 ~ -16.10`）；
   - **面板 g（下右）**：实机采→识 P95 延迟提速对比（动态壁线 `195–497 ms` vs 固定视野 `79–97 ms`）与五阶段真实泵事务耗时堆叠条（总计 `3.42 s`）。
3. **统一图集索引与只读指针（不破坏原目录）**：在 `figures/figure_manifest.json` 中登记全套 5 幅论文主图（Fig. 1 本次新生成、Fig. 2 指向 12-08 标定图并备注 T3 自动壁线盲测数值、Fig. 3 指向 `v3_fixed` 三联仿真图、Fig. 4 指向 12-10 Chip 1 主图、Fig. 5 本次升级版），以及 `figure_qa.json`（含 Fig. 1 与 Fig. 5 全部对齐、字号与 0 碰撞审计记录）。

---

### 任务 P3：生成全套 IEEE 投稿数据表（Markdown + JSON + 直接可编译 LaTeX）

在 `E:\MCS_QT_Data\analysis\tier1_paper_final_bundle_20261212\tables\` 中由脚本自动从封存 JSON 计算产出（严禁手抄数字！），同时生成 `tables_for_manuscript.md`、`tables_for_manuscript.json` 和 `tables_ieee.tex`（标准 `booktabs` 双栏 `table*` 语法）：
1. **Table I**：物理计量标定与双几何（G1/G2）模型误差对比、片 2 LOOCV 及 12-04 无偏自动壁线跨片盲测（`+4.64 / +3.96 µm`）汇总表；
2. **Table II**：522 案 `v3_fixed` 五臂仿真基准总表（全案与域内双分母、稳态 MAE、持续达标率、平均停启、平均耗油、遮挡 0 调泵自愈与 ISS 适用窗 `6,053/6,053`）；
3. **Table III**：3 片独立物理芯片（Physical Chip 1、Chip 2、Chip 3 Session 1 & 2）全部 11 次真机闭环对照 + 3 s 理论核验（合法保持窗、最短停启间隔、最大稳态收缩率）+ 实时延迟总表；
4. **Table IV**：12-11 入口局部捏断断窗现象与 F1–F3 空间隔离/覆盖统一离线实证对比表（含 1,682 帧回放、全频 F3 连续 5 窗稳态跃升、挽回帧偏差 `+0.023 / +0.278 µm` 与 `70/20` 射流 / 20 s 遮挡安全零退步结果），供论文 Section V Discussion 使用；
5. **Supplementary Table S1**：12-10 + 12-11 全部未完成/失败/基线拒收/启动报错试跑的全分母审计表。

---

### 任务 P4：封印校验、更新文档索引与快速回归验证

1. 更新 `docs/INDEX.md` 与 `docs/control_tier1_paper_and_experiment_plan_20261206.md`，登记 `tier1_paper_final_bundle_20261212` 终版总包、Fig. 1–5 最终映射路径与真实 3 物理芯片身份表。
2. 运行新脚本自检与受影响测试（确保 `tools/build_tier1_paper_final_bundle_20261212.py` 与 `tools/tier1_paper_final_figures_20261212.py` 100% 离线可重复执行），检查 `git diff --check` 通过。
3. 生成总封印清单 `E:\MCS_QT_Data\analysis\tier1_paper_final_bundle_20261212\manifest.json`，逐项记录全部输入文件、全部产出文件、相关源码/文档 SHA-256，以及 `default.json` 前后 SHA-256。

---

## 2. 完成后汇报格式（暂不自动 commit/push）

请简明汇报：
1. 全 11 份真机闭环轨迹（含 12-11 Physical Chip 3 两轮 6 份）的 `3 s` 理论与事务核验汇总结果（总确认事务数、回读一致率、最短相邻间隔、最大收缩率）；
2. Fig. 1 与升级版 Fig. 5 的 600 DPI / SVG 产出路径及对齐/字号/碰撞质检结果（必须 0 failures、0 warnings）；
3. Tables I–IV 与 `tables_ieee.tex` 的生成路径及关键数字一致性核验；
4. `manifest.json` SHA-256、`default.json` 前后 SHA-256 与修改文件清单。
