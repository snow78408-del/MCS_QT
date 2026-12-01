# 项目状态与方向：给 Codex 的复核稿（2026-11-03）

> 作者：DeepSeek 会话 `session-ffbd80d3-6415-470a-9ce5-e64e38fa4893`（会话名"熟悉项目且不改动"）。
> 性质：**外部审阅稿**，不是交付文档。目的是把"我看到的现状 + 我的判断 + 我建议的方向"交给 Codex 复核、反驳或补充。
> 约束：本轮**未修改** `backend/`、`frontend/`、`tests/`、`tools/` 下任何文件，也未改动 `E:\MCS_QT_Data` 下任何配置或数据。只新增了本文档。
> 读法：第 2 节是事实（可复现），第 3 节是判断（附反证条件），第 5 节是请你回答的问题，第 6 节是我可能读错的地方。

---

## 1. 结论摘要

1. **软件能跑，但"证据链"断在中间**：`E:\MCS_QT_Data\calibrations` 下 162 个文件全部是 `incomplete_*` 诊断，**没有任何可加载的正式 schema-v3 标定**。因此 PI/MPC 当前都不具备启动授权。
2. **已提交的 HEAD 本身测试不通过**：`git archive HEAD` 到临时目录后跑全量测试得到 `1337 passed, 23 failed, 27 errors`；工作区（含未提交修复）是 `1619 passed, 2 skipped`。修复依赖一个**未跟踪**文件 `tests/campaign_fixtures.py`。
3. **11-02 的扫描实际执行与文档不一致**：G1(40→50)、G2(60→70) 各 ~67944 帧 `CAPTURE_COMPLETE`；G3(80/90) 三次尝试全部失败，`Field registration unresolved; no pump start`。而 `docs/experiment_20261102_flow_scan.md` 只记了"已启动 40→50 采集"。
4. **40–70 目前只有离线 ×4 强度档能出数**：默认档 12 个箱全为 null；×4 档同会话内单调（40:121.8→50:97.8 µm；60:112.4→70:100.4 µm），但跨会话 S50 97.8 < S60 112.4（反转约 15%）。**不能当物理曲线用。**
5. **方向建议**：以"计量可信"为主线，单输入 PI 闭环作为验证载体，MPC 与多模型研究后置；先把一条可复现的闭环证据链收口。

---

## 2. 事实清单（均附证据与复现方式）

### 2.1 版本与工程基线

| 事实 | 证据 |
|---|---|
| 分支 `sjr`，与 `origin/sjr` 同步，HEAD `e4c8072`（2026-10-25 17:19） | `git log -1`、`git status -sb` |
| 工作区 **29 修改 + 120 未跟踪**（20:47 快照） | `git status --porcelain` |
| 本地 HEAD 副本：`1337 passed, 23 failed, 27 errors` | 见 §7 命令 2 |
| 工作区全量：`1619 passed, 2 skipped, 6 subtests`，连续两次一致（约 2 分 13 秒） | 见 §7 命令 1 |
| 验收基线 `software_acceptance_20261103_01`：1571 passed / 23F / 27E；`_02`：1621 passed | `E:\MCS_QT_Data\releases\*\acceptance.json` |
| 本地 `.venv` 缺 `coverage==7.10.6`、`mypy==1.17.1`、`build==1.3.0`（`requirements.lock` 里有） | `python -m pip list` |

**说明**：这解释了为什么 CI 的四个检查里，`mypy` 与 `coverage` 两步在本地无法复现。CI 文件本身也在工作区被改过（`.github/workflows/ci.yml`，未提交）。

### 2.2 测试对 `output/` 的隐性依赖

| 事实 | 证据 |
|---|---|
| HEAD 版 `tests/test_requested_step_campaign.py` 第 16–20 行直接把 `output/*/session_plan.json` 当输入 | `git show HEAD:tests/test_requested_step_campaign.py` |
| `output/` 在 `.gitignore:76` 被忽略 → 干净检出必然缺文件 | `.gitignore` |
| 修复只存在于工作区：`tests/campaign_fixtures.py`（未跟踪，2026-11-03 20:19）+ 两个测试文件（已修改） | `git status`、文件 mtime |
| 同类隐患仍在：`tests/test_flow_locking.py:27-39` 找不到 `output/crops/ref_video.npy` 时**静默 skip**；`tools/run_channel_validation_live.py:241` 硬编码 `Path("output/v1-b1-20260923/session_plan.json")`（该文件已不存在） | 源码 |

### 2.3 数据与标定

| 事实 | 证据 |
|---|---|
| `calibrations` 目录 162 个文件，全部 `incomplete_*`，0 个正式标定 | `Get-ChildItem E:\MCS_QT_Data\calibrations` |
| GUI 配置 `calibration: {}`、`plant_calibration: {}`，`pixel_to_micron: 1.725`（无版本化记录）、`target_diameter: 100`、`control_interval_ms: 10000`、相机 `exposure 80 / gain 0 / 100 fps / 720×540` | `E:\MCS_QT_Data\config\frontend_settings.json` |
| 2026-11-03 20:02 的一次清理删了 **6074 个文件 / 5.29 GB**，其中 `output/` 5816 个（含被测试引用的 `session_plan.json`），另有 `<user-data-directory>\MicrofluidicControlSystem\logs`、`D:\...\microfluidic_control_system\logs`、`E:\MCS_QT\logs` | `E:\MCS_QT_Data\logs\pre_pump_delete_results_20261103.json` |

### 2.4 11-02 扫描的实际执行

| 轮次 | 目录 | 结果 |
|---|---|---|
| G1 40/50 | `flow_scan_20261102_preparation\G1_40_50_run01` | `verdict=CAPTURE_COMPLETE`，67944 帧接收/接受 |
| G2 60/70 | `...\G2_60_70_run01` | `verdict=CAPTURE_COMPLETE`，67946 帧 |
| G3 80/90 | `...\G3_80_90_run01` | `verdict=FAILED`，`original_error="CaptureLifecycleError('Field registration unresolved; no pump start')"`，仅 4 帧 |
| G3 retry01/retry02 | 同目录 | 只有 `storage_pilot` 帧；retry02 末帧 `40960 B`（其余约 135 KB），疑似写盘截断 |

### 2.5 配置与会话参数

| 事实 | 证据 |
|---|---|
| GUI 保存 `pump_parity: "N"`，而 11-02 成功的 `G1_plan.json` 用 `pump_parity: "E"`；泵 README 要求 1200/8/E/1 | `frontend_settings.json` vs `G1_plan.json`、`backend/pump_hardware/README.md` |
| 操作员调参文件 `vision_tuning_parameters.json`（2026-09-02，103 个字段）加载结果为 **INVALID**，缺 `generation_phase_intensity_scale`、`generation_phase_mode`、`generation_phase_support_fraction` | 见 §7 命令 3 |
| 该校验是"字段集合严格相等"（`frontend/vision_tuning_store.py:132`），缺字段整份拒绝；文件注释自述后果是"其它调好的值全部丢失" | 源码 |

### 2.6 40–70 的分析结果

`E:\MCS_QT_Data\experiments\flow_scan_20261102_preparation\analysis_40_70_20261103_v1\`

- `summary.json`（默认档）：S40–S70 中段/尾段所有 `bins` 为 `null`，`valid_bins` 0–1。
- `scale4_summary.json`（离线强度 ×4）：中段长度 S40 121.77 / S50 97.79 / S60 112.40 / S70 100.41 µm；`diameter_um_if_50x50` 78.02 / 71.57 / 75.63 / 72.33 µm；`assumptions` 明确写 `not independently calibrated`，`profile` 写 `not blind validation`。

### 2.7 并发写入

本轮读取期间（20:13–20:26）另一个会话在同一工作区写文件：`backend/orchestrator/calibration_windows.py`、`tools/release_baseline.py`、`tests/campaign_fixtures.py`、`docs/software_acceptance.md`、`docs/experiment_20261104_remeasure_mpc.md` 等。我第一次跑全量时的 23F/27E 正是撞上这些文件被改写的瞬间（测试源码在采集与执行之间变化），不是测试不稳定。

---

## 3. 我的判断（每条附"如果我错了，会看到什么"）

**J1｜40–70 的跨会话反转主要是注册/视野偏移，不是物理反演。**
理由：G1 与 G2 是两次独立采集、各自做管壁与视野注册；同一次会话内两段都单调下降。
*反证条件*：如果同一会话、同一注册下测 40→70 全段仍出现反转，则问题在检测偏置或物理，需要重做。

**J2｜操作员调参长期未生效，且不只今天。**
理由：文件 mtime 2026-09-02，远早于 `generation_phase_mode` 引入；今天只是让缺失字段从 2 个变成 3 个。
*反证条件*：运行日志里没有 `[VISION][TUNING][LOAD_SKIPPED]`，或页面显示的是已加载参数。

**J3｜CI 红是结构性的，不是偶发。**
理由：干净检出没有 `output/`，而两个测试模块的模块级常量指向它。
*反证条件*：在无 `output/` 的干净检出上能跑绿。

**J4｜G3 失败是"注册未解析"导致的前置拒绝，属于正确的 fail-closed。**
理由：`session_summary` 的 `events` 停在 `baseline_saved` 之后，`stop.state=NOT_ATTEMPTED`，没有泵写入记录。
*反证条件*：`G3_console.log` 里出现写入/启动尝试或硬件错误（我未读全文）。

**J5｜应以"计量可信"为主线、"控制性能"为载体（价值判断，非事实）。**
理由：控制方法本身差异化低；测量链（单一入口、单一口径、相位端点、逐候选拒绝诊断）才是这套系统真正的资产。

---

## 4. 建议的方向（压缩版）

- **主线 B（计量可信）**：观测处几何实测 → 独立流量计量 → 开环表征 → 单输入 PI 闭环演示。
- **A（控制性能）**降级为 B 的验证载体：先单输入，MPC 后置；固定 Q2 扫描在原理上不能辨识 Q2 增益。
- **C（平台化）够用即止**：入口、目录、报告三件；不要为平台而平台。
- **止损线**：两周内几何拿不到独立依据 → 停止对外报 µm；两次标定不过 → 退守开环映射表；高侧两周解决不了 → 边界写"未测"。
- **两份交付**：测量与表征先出，闭环后出。

---

## 5. 想请 Codex 复核的六个问题

1. **干净检出复跑**：你能复现 §2.1 的 23 failed + 27 errors 吗？（命令见 §7）
2. **`vision_tuning_store` 的严格集合相等**：该改成"缺省补全 + 未知拒绝"，还是保留现在的一律拒绝？是否有我漏掉的、既有的 schema 升级/迁移路径？
3. **×4 强度结果的使用边界**：`scale4` 是否应明确限定为"仅诊断"，并禁止进入标定/模型输入？目前 `tools/` 里多处默认 `intensity_scale=2`，这是否已经构成事实上的"两套测量口径"？
4. **`generation_phase_intensity_scale` 没有前端入口**：是有意的"研究员级开关"，还是遗漏？如果是前者，应在哪份文档里写明？
5. **G3 的 `field registration` 具体卡在哪一步**：并行管壁拟合、proposal 绑定，还是尺度核验？我只读了 `session_summary`，没有读 `G3_console.log`（13988 B）全文。请你定位到具体函数。
6. **方向是否冲突**：你们已写到 `docs/experiment_20261104_remeasure_mpc.md`（重测六档 + 影子预测 + 短轮 MPC）。按我的建议，11-04 应先解决高侧注册与测量尺度，MPC 只保留影子预测。请判断这两份计划的合并方式。

---

## 6. 我不确定、可能误读的地方

1. 未读 `G3_console.log` 全文，G3 失败点由 `session_summary` 推断。
2. "参数长期未生效"由文件 mtime + schema 校验推断，未核对实际运行日志。
3. 未定位 `test_flow_locking` 两个 skip 具体落在哪个用例。
4. 覆盖率与 mypy 本地未跑（`.venv` 缺包），所以无法评估"测试多但覆盖集中"的程度。
5. `output/codex-*-cache` 等目录的拒绝访问原因未查（可能是另一工具以不同身份创建并写入 deny ACE），我只确认它会让仓库根的 `rg`/`glob` 整体失败。
6. 120 个未跟踪文件只按文件名与抽样判断类别，未逐个审计。
7. 5.29 GB 的删除是"有意的清理"还是"误删"我无从判断，只记录其后果（测试依赖被删、与 `AGENTS.md` 的保留原则冲突）。

---

## 7. 复现命令

```powershell
cd E:\MCS_QT

# 1) 工作区全量测试
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider

# 2) 干净 HEAD（无 output/、无未提交修复）
$t = Join-Path $env:TEMP 'mcs_head_check'
Remove-Item $t -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Path $t | Out-Null
git archive HEAD -o (Join-Path $t 'head.zip')
Expand-Archive (Join-Path $t 'head.zip') (Join-Path $t 'src')
Push-Location (Join-Path $t 'src')
$env:MCS_DATA_DIR = Join-Path $t 'data'
& 'E:\MCS_QT\.venv\Scripts\python.exe' -m pytest -q -p no:cacheprovider
Pop-Location

# 3) 调参文件是否可加载
.\.venv\Scripts\python.exe -c "from frontend.vision_tuning_store import VisionTuningSettingsStore as S; r = S().load_or_create(); print(r.status, r.error)"
```

---

## 8. 本轮改动声明

- 未修改任何源码、测试、脚本、配置或实验数据。
- 仅新增本文件 `docs/deepseek_project_status_review_20261103.md`。
- 命令副作用：pytest 临时目录位于 `%TEMP%`；`coverage` 未安装所以未产生 `.coverage`；`.ruff_cache` 被 ruff 更新（已在 `.gitignore`）。

---

## 9. 修订记录（2026-11-03，依据 [Codex 审核](deepseek_project_status_review_20261103_codex_audit.md) 与本人复核）

**被撤回（我错、审核对）：**

1. **§2.4「G3 三次尝试全部失败、仅 4 帧」——错误。** 三种不同失败模式：
   - `run01`：启泵前配准失败，`Field registration unresolved; no pump start`，4 帧；
   - `retry01`：**已启泵**（`ch1_written_verified`、`ch2_written_verified`、`pump_start_verified`、`start-infusion` 均 OK，5596 帧/保存 1920），随后 `Geometry moved/unresolved:dx=0,dy=0,correlation=0.838` 触发静态几何守卫，停泵回读 `STOPPED/verified`；
   - `retry02`：未产出 summary，最后日志停在 `continuous_capture_started_before_pump_write`（`frames_received=0`），**不能推定**退出原因。
   我据此把「40960 B 末帧＝写盘截断」也降级为未证实推测。
2. **§2.5「调参文件 INVALID、103 个参数长期未生效」——已过时。** 复核当前文件为 `TuningLoadStatus.LOADED`：三个新增相位字段按默认补全、既有字段逐项保持、文件未被重写；未知字段与其它缺失仍拒绝。"长期未生效"降级为"存在过一段时间，具体时长需对应运行日志"。
3. **§2.5「GUI parity=N」——已过时。** 当前磁盘读回 `E`（改动方保留了备份）。
4. **§2.1「1619 passed」——数字已变。** 现为 1624 项收集（期间新增了测试）。

**被限定为假设：**

5. **J1（跨会话反转＝注册偏移）不再是判断，只是候选解释。** 补液、平台建立状态、照明、检测偏置、真实流体状态均未分离；同名义注册也不能排除这些因素。反证条件不变，但需要专门实验才能定论。
6. **"同轮单调"证据不足。** 只有 40→50、60→70 两组端点下降，没有中间流量与独立重复，**不能称连续单调函数**。

**新增事实（原稿漏掉的关键口径）：**

7. **接收帧 ≠ 保存帧**：G1 接收 67944 / 保存 29177；G2 接收 67946 / 保存 29175。不能用接收数当逐滴独立样本数。

**仍然成立（经审核确认）：**

8. 已提交 HEAD 的两个测试模块依赖被忽略的 `output/` 路径，干净检出不可用；修复仍只在工作区（另有独立无 `output/` 副本验证 58 项，但不等同于远程 CI 通过）。
9. 没有当前合格的正式标定（`calibrations` 162 个全为 `incomplete_*`）。
10. `scale4` 属不同测量条件（增益 1/2/4 不可无标签混池），只能作诊断/开发候选，不能导出正式标定或当作直径真值。
11. 第 4 节的方向与止损线是**研究建议**，不是实验事实，也不构成对用户的授权或排期决定。

**定位补充（由审核给出）：** G3 的具体守卫在 `tools/run_q1_response.py::ResponseSession._register_geometry()`（参考图静态区 `matchTemplate`，相关度阈值 0.85、位移范围）与 `_check_geometry()`；`retry01` 是 `dx=dy=0、correlation=0.838` 低于阈值被拒。守卫拒绝不可信状态是正确的，但低亮度下的误拒率与重试流程仍需改进——不能只以 fail-closed 作为结案。
