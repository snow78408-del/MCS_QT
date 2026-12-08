# 2026-12-09 批次二真机闭环实验 · Codex 现场执行指令书

> **日期**：2026-12-09  
> **执行分工**：**用户**仅负责物理操作（装片、补油、对焦锁台、20 s 放/撤黑纸、安全急停）；**Codex CLI** 负责全部相机抓壁线、静态预检、真机命令调度、每管结果自动核验、汇总统计与封印。  
> **节奏**：不做单独冗余试车，直接从 **Chip A** 正式开跑批次二（**EXP-1 → EXP-2 → EXP-3 → EXP-4**，共 5 片普通无观察区 `50×50 µm` 芯片）；Chip A 第 1 管跑完后由 Codex 自动做一次首片健康门禁检查，过关即无缝继续往下推进。

---

## 0. 强制路径与执行红线（Codex 必须逐条遵守）

| 固定项 | 精确路径 / 参数 |
| --- | --- |
| Python 解释器 | `E:\MCS_QT\.venv\Scripts\python.exe`（严禁裸用 `python`；PowerShell 5.1 禁止 `&&`/`||`） |
| 当日实验根目录 | `E:\MCS_QT_Data\experiments\tier1_live_20261209`（不存在则先创建；每次运行独立文件名，严禁覆盖已有文件） |
| 批次二标定档（已封印） | `E:\MCS_QT_Data\calibrations\tier1_batch2_in_chip_20261209\calibrated_metrology_batch2_in_chip.json`（`acceptance_status="accepted_in_chip_bias_observed"`, `physical_diameter_validated=false`，严禁擅自篡改） |
| 标准微米尺标定档 | `E:\MCS_QT_Data\calibrations\hikrobot_stage_micrometer_20261204_213025\optical_calibration.json`（`1.624667 ± 0.002859 µm/px`） |
| 固定相机与泵参数 | 相机 `HIKROBOT:DIRECT:0`（`hikrobot`，`80 µs / 100 FPS / gain 0 / 720×540 Mono8`）；泵 `COM3`（地址 `1`）；水相固定 `Q2 = 20 µL/min`；安全油相网格 `30 32 34 36 38 40 42 44 46 48 50 52 54 56 58 60` |
| 受保护文件 | `E:\MCS_QT_Data\recognition\default.json`（全天前后 SHA-256 必须等于 `64a368a77dc610f001d08ad6b6dced7dc062bc0cd6e8bcbbda6f56963bed94fc`） |

**现场安全硬红线**：
1. **启泵前必须得到用户口头/文字确认**（确认芯片装好、油/水装满、焦距锁死、MVS 客户端预览已关闭、无明显气泡）。
2. **禁止跳过壁线捕获与 `--preflight-only`**：每片新芯片必须先完成公共三连步且 `ready_for_hardware == true`。
3. **每次运行结束必须立刻检查 `stop.verified == true`**；若任何一次运行出现 `stop.verified != true`，立即停止所有后续操作并提醒用户手动关闭注射泵电源。
4. **单管油量红线**：每管满油按 `1000 µL` 登记，任何运行若剩余油量接近 `150 µL` 系统会自动停机；两管之间必须让用户补满油再开下一管，并传入实际剩余油量 `--oil-ul`。
5. **全程保留原始帧**：所有正式运行**不得加 `--no-save-raw-frames`**，自动保留每 2 s 一张的原始 PNG 帧供事后审核。

---

## 1. 每片新芯片通用预备三连步（Chip A / B / C / D / E 每次换片必做）

将 `<CHIP>` 替换为 `chipA` / `chipB` / `chipC` / `chipD` / `chipE`：

1. **【人工操作】**：装好新芯片、排净气泡、油针灌满 `1000 µL`、水相充足，在生成区直道居中清晰对焦后**锁死载物台和焦距**，关闭任何占用海康相机的软件（如 MVS），通知 Codex「`<CHIP>` 已就绪」。
2. **【Codex 执行 · 自动抓 16 帧并提取无偏居中内壁（零泵操作）】**：
```powershell
$DIR = "E:\MCS_QT_Data\experiments\tier1_live_20261209"
$OPT = "E:\MCS_QT_Data\calibrations\hikrobot_stage_micrometer_20261204_213025\optical_calibration.json"
$CAL = "E:\MCS_QT_Data\calibrations\tier1_batch2_in_chip_20261209\calibrated_metrology_batch2_in_chip.json"
E:\MCS_QT\.venv\Scripts\python.exe tools\capture_tier1_live_walls.py `
  --output-dir $DIR --prefix <CHIP> --optical-calibration $OPT `
  --camera HIKROBOT:DIRECT:0 --frames 16
```
   - **Codex 自动核验**：必须退出码 `0`、`qualified == true`、`status == "centered"`、`47.0 <= span_um <= 53.0`。打开或回报 `<CHIP>_walls_overlay.png` 给用户 1 秒确认黄框贴合上下内壁；若不通过，让用户微调焦距或照明后换新前缀 `<CHIP>_try2` 重跑。
3. **【Codex 执行 · 零调泵静态全项预检】**：
```powershell
E:\MCS_QT\.venv\Scripts\python.exe tools\run_control_tier1_experiment.py `
  --mode live --preflight-only --allow-in-chip-calibrated-live `
  --output "$DIR\<CHIP>_preflight.json" `
  --calibration $CAL --optical-calibration $OPT `
  --wall-geometry "$DIR\<CHIP>_walls.json" `
  --wall-frame "$DIR\<CHIP>_wall_frame.png" `
  --wall-metadata "$DIR\<CHIP>_wall_meta.json" `
  --pump-port COM3 --camera HIKROBOT:DIRECT:0 --camera-backend hikrobot `
  --chip-id <CHIP> --oil-ul 1000 --water-ul 1000 --q1 50 --q2 20
```
   - **Codex 自动核验**：读取 `<CHIP>_preflight.json`，必须确认 `ready_for_hardware == true` 且 `checks` 全部 5 项为 `true` 后，才可进入该芯片的正式启泵实验。

---

## 2. 逐片正式实验执行序列（Chip A → Chip E）

> 为书写简洁，下方命令共用变量（在同一个 PowerShell 会话中先设定）：
> ```powershell
> $PY   = "E:\MCS_QT\.venv\Scripts\python.exe"
> $DIR  = "E:\MCS_QT_Data\experiments\tier1_live_20261209"
> $OPT  = "E:\MCS_QT_Data\calibrations\hikrobot_stage_micrometer_20261204_213025\optical_calibration.json"
> $CAL  = "E:\MCS_QT_Data\calibrations\tier1_batch2_in_chip_20261209\calibrated_metrology_batch2_in_chip.json"
> $GRID = @(30,32,34,36,38,40,42,44,46,48,50,52,54,56,58,60)
> ```

---

### Chip A：EXP-1 定值拉齐 #1 + 首片健康门禁 + EXP-2 三台阶追踪 #1

#### 阶段 A0：执行 Chip A 公共三连步（生成 `chipA_walls.json` 等）。

#### 阶段 A1 · 开环对照基线（约 80 s，~70 µL 油）
- **【Codex 执行】**（征得用户确认后运行）：
```powershell
& $PY tools\run_control_tier1_experiment.py `
  --mode live --arm open_loop --allow-in-chip-calibrated-live `
  --confirm-live-hardware --confirm-raw-review --confirm-stop-path `
  --output "$DIR\chipA_exp1_openloop.json" `
  --calibration $CAL --optical-calibration $OPT `
  --wall-geometry "$DIR\chipA_walls.json" --wall-frame "$DIR\chipA_wall_frame.png" --wall-metadata "$DIR\chipA_wall_meta.json" `
  --pump-port COM3 --camera HIKROBOT:DIRECT:0 --camera-backend hikrobot `
  --chip-id chipA_exp1_openloop --oil-ul 1000 --water-ul 1000 --q1 50 --q2 20 `
  --target-um 61.0 --windows 8 --baseline-attempts 6 `
  --confirmed-band 56.0 68.0 --safe-q1 $GRID
```
- **【Codex 立刻解析并向用户汇报】**：
  - `status`、`stop.verified`、每窗平均有效覆盖率、稳态末 6 窗中位数 $D_{A,50}$ 及窗间极差、`oil_remaining_ul`。
  - **锁定三片（Chip A/B/C）共同目标 $D^*$**：默认取 **`61.0 µm`**（若 $D_{A,50}$ 与 `61.0` 相差在 `1.5–3.5 µm` 内且落在 `[57.5, 65.5]` 安全带内即直接锁定 `61.0`；若本批芯片整体偏大/偏小，由 Codex 建议一个距 $D_{A,50}$ 约 `+2.0 µm` 的安全内部值，经用户确认后锁定为全天 EXP-1 共同目标 `$D_STAR`）。
  - 确定三台阶序列 `$MULTI_STEPS`（以 `$D_STAR` 为中心：`($D_STAR+2.0)` → `($D_STAR-2.0)` → `($D_STAR+0.5)`，默认 `"0:63.0,210:59.0,420:61.5"`）和双台阶对照序列 `$DUAL_STEPS`（默认 `"0:63.0,240:59.0"`）。

#### 阶段 A2 · `proposed` 定值拉齐（同管连跑，约 4 min，~200 µL 油）
- **【Codex 执行】**（使用阶段 A1 报告的 `oil_remaining_ul` 向下取整作为 `--oil-ul`，例如 `900`）：
```powershell
& $PY tools\run_control_tier1_experiment.py `
  --mode live --arm proposed --allow-in-chip-calibrated-live `
  --confirm-live-hardware --confirm-raw-review --confirm-stop-path `
  --output "$DIR\chipA_exp1_proposed.json" `
  --calibration $CAL --optical-calibration $OPT `
  --wall-geometry "$DIR\chipA_walls.json" --wall-frame "$DIR\chipA_wall_frame.png" --wall-metadata "$DIR\chipA_wall_meta.json" `
  --pump-port COM3 --camera HIKROBOT:DIRECT:0 --camera-backend hikrobot `
  --chip-id chipA_exp1_proposed --oil-ul 900 --water-ul 950 --q1 50 --q2 20 `
  --target-um $D_STAR --windows 24 --baseline-attempts 6 `
  --confirmed-band 56.0 68.0 --safe-q1 $GRID
```
- **【首片健康门禁（Codex 跑完 A2 后自动核查，必须向用户汇报再决定继续）】**：
  - 🟢 **直接继续**：`status == "completed"`、`stop.verified == true`、末 6 窗稳态 MAE `≤ 1.2 µm`、确认停启 `≤ 4` 次、有效窗覆盖率正常。
  - 🟡/🔴 **立刻暂停并汇报给用户/架构师**：出现明显来回乒乓震荡（停启 `≥ 5` 次）、每窗大量拒收、串口事务超时失败、或长丝触发停机 → 此时绝不盲目开 A3 和后续芯片，先导出本管日志曲线排查原因。

#### 阶段 A3 · EXP-2 三台阶动态追踪 #1（约 10.5 min，~480 µL 油）
- **【人工操作】**：将油针补满至 `1000 µL`（不动芯片视野与焦距），通知 Codex 补油完成。
- **【Codex 执行】**：
```powershell
& $PY tools\run_control_tier1_experiment.py `
  --mode live --arm proposed --allow-in-chip-calibrated-live `
  --confirm-live-hardware --confirm-raw-review --confirm-stop-path `
  --output "$DIR\chipA_exp2_multistep.json" `
  --calibration $CAL --optical-calibration $OPT `
  --wall-geometry "$DIR\chipA_walls.json" --wall-frame "$DIR\chipA_wall_frame.png" --wall-metadata "$DIR\chipA_wall_meta.json" `
  --pump-port COM3 --camera HIKROBOT:DIRECT:0 --camera-backend hikrobot `
  --chip-id chipA_exp2_multistep --oil-ul 1000 --water-ul 1000 --q1 50 --q2 20 `
  --schedule $MULTI_STEPS --windows 63 --baseline-attempts 6 `
  --confirmed-band 56.0 68.0 --safe-q1 $GRID
```

---

### Chip B：EXP-1 定值拉齐 #2 + EXP-2 三台阶追踪 #2

1. **阶段 B0**：执行 Chip B 公共三连步（生成 `chipB_walls.json` 等）。
2. **阶段 B1（开环 8 窗）**：同 A1，输出 `chipB_exp1_openloop.json`，`--chip-id chipB_exp1_openloop`。
3. **阶段 B2（`proposed` 定值拉齐 24 窗，同管）**：同 A2，使用**与 Chip A 完全相同的 `$D_STAR`**，输出 `chipB_exp1_proposed.json`，`--oil-ul` 填 B1 实际剩余油量下取整。
4. **阶段 B3（EXP-2 三台阶 63 窗）**：【人工】补满油 `1000 µL` → 【Codex】同 A3，使用 `$MULTI_STEPS`，输出 `chipB_exp2_multistep.json`。

---

### Chip C：EXP-1 定值拉齐 #3 + EXP-3 原位 20 s 遮挡与域外目标拒接

1. **阶段 C0**：执行 Chip C 公共三连步（生成 `chipC_walls.json` 等）。
2. **阶段 C1（开环 8 窗）**：同 A1，输出 `chipC_exp1_openloop.json`，`--chip-id chipC_exp1_openloop`。
3. **阶段 C2（`proposed` 定值拉齐 + 原位 20 s 遮挡 + 域外 `90 µm` 拒接，同管 34 窗 / ~5.7 min）**：
   - **【Codex 执行】**（提前提醒用户手拿黑纸片准备，开跑后看时间提示）：
```powershell
& $PY tools\run_control_tier1_experiment.py `
  --mode live --arm proposed --allow-in-chip-calibrated-live `
  --confirm-live-hardware --confirm-raw-review --confirm-stop-path `
  --output "$DIR\chipC_exp1_exp3_disturbance.json" `
  --calibration $CAL --optical-calibration $OPT `
  --wall-geometry "$DIR\chipC_walls.json" --wall-frame "$DIR\chipC_wall_frame.png" --wall-metadata "$DIR\chipC_wall_meta.json" `
  --pump-port COM3 --camera HIKROBOT:DIRECT:0 --camera-backend hikrobot `
  --chip-id chipC_exp1_exp3 --oil-ul 900 --water-ul 950 --q1 50 --q2 20 `
  --schedule "0:$D_STAR,260:90.0" --windows 34 --baseline-attempts 6 `
  --confirmed-band 56.0 68.0 --safe-q1 $GRID
```
   - **【人工物理配合时间点】**：
     - `0–160 s`：不动，等待系统拉齐到 `$D_STAR` 并稳住；
     - **`160 s`**：将不透光黑纸片直接盖住光源/物镜上方，**保持整 20 s**；
     - **`180 s`**：移开黑纸片，不动任何按钮，观察至 `260 s` 自动恢复；
     - **`260–340 s`**：程序自动下发域外目标 `90.0 µm`，观察系统拒接且 `0` 调泵，直至自动停机。
   - **【Codex 自动核验】**：检查遮挡期间 `optical_fault == true` 且调泵 `0` 次、撤除后自动恢复 `accepted`、260 s 后 `target_status == "rejected"` 且调泵 `0` 次。

---

### Chip D：EXP-4 真机硬对照 #1（AB 顺序：`discrete_pi` → `proposed`）

1. **阶段 D0**：执行 Chip D 公共三连步（生成 `chipD_walls.json` 等）。
2. **阶段 D1（传统离散 PI 臂，48 窗 / ~8 min / ~380 µL）**：
```powershell
& $PY tools\run_control_tier1_experiment.py `
  --mode live --arm discrete_pi --allow-in-chip-calibrated-live `
  --confirm-live-hardware --confirm-raw-review --confirm-stop-path `
  --output "$DIR\chipD_exp4_discrete_pi.json" `
  --calibration $CAL --optical-calibration $OPT `
  --wall-geometry "$DIR\chipD_walls.json" --wall-frame "$DIR\chipD_wall_frame.png" --wall-metadata "$DIR\chipD_wall_meta.json" `
  --pump-port COM3 --camera HIKROBOT:DIRECT:0 --camera-backend hikrobot `
  --chip-id chipD_exp4_pi --oil-ul 1000 --water-ul 1000 --q1 50 --q2 20 `
  --schedule $DUAL_STEPS --windows 48 --baseline-attempts 6 `
  --confirmed-band 56.0 68.0 --safe-q1 $GRID
```
3. **【人工操作】**：不动视野与焦距，油针补满 `1000 µL`，通知 Codex 继续。
4. **阶段 D2（`proposed` 臂，同片同目标 48 窗）**：把 `--arm discrete_pi` 改为 `--arm proposed`，输出 `chipD_exp4_proposed.json`，`--chip-id chipD_exp4_proposed`，其余参数 100% 一致。

---

### Chip E：EXP-4 真机硬对照 #2（BA 反序：`proposed` → `standard_mpc`）

1. **阶段 E0**：执行 Chip E 公共三连步（生成 `chipE_walls.json` 等）。
2. **阶段 E1（先跑 `proposed` 臂，48 窗）**：同 D2，输出 `chipE_exp4_proposed.json`，`--chip-id chipE_exp4_proposed`，`--schedule $DUAL_STEPS`。
3. **【人工操作】**：不动视野与焦距，油针补满 `1000 µL`，通知 Codex 继续。
4. **阶段 E2（消融版无停启残差 `standard_mpc` 臂，同片同目标 48 窗）**：将 `--arm` 改为 `--arm standard_mpc`，输出 `chipE_exp4_standard_mpc.json`，`--chip-id chipE_exp4_standard_mpc`，其余参数 100% 一致。

---

## 3. 全天收尾自动汇总与封印（Codex 执行）

全部运行（或当日已完成片数）结束后，Codex 必须执行只读汇总脚本，向 `$DIR\daily_summary.json`、`$DIR\daily_summary.md` 与 `$DIR\manifest.json` 输出：
1. 每一管运行的完整对照表：`chip_id`、`arm`、`status`、开环/闭环稳态 MAE（µm）、调节时间（s）、最大超调（µm）、确认停启次数、累计耗油（µL）、最低剩余油量（µL）、遮挡期调泵数、域外期调泵数、P95 采集到识别延迟（ms）、`stop.verified`、落盘原始 PNG 帧数；
2. 核验 `E:\MCS_QT_Data\recognition\default.json` SHA-256 仍等于 `64a368a77dc610f001d08ad6b6dced7dc062bc0cd6e8bcbbda6f56963bed94fc`；
3. 封印当日全部 JSON 与原图清单哈希到 `$DIR\manifest.json`，不修改源码、不推送大数据文件到 Git。
