# 2026-12-09 批次二真机闭环实验 · Codex 现场执行指令书（3 s 高速预测模式）

> **日期**：2026-12-09  
> **执行分工**：**用户**仅负责物理操作（装片、补油、对焦锁台、20 s 放/撤黑纸、安全急停）；**Codex CLI** 负责全部相机抓壁线、静态预检、真机命令调度、每管结果自动核验、汇总统计与封印。  
> **高速控制参数**：默认启用 **3 s 高速预测控制模式**（`--period-s 3.0 --response-wait-s 12.0 --poll-interval-s 0.25`，Tier-1 视觉单帧直出 ~10 Hz、换目标首窗 `3 s` 立刻名义前馈直达、完整保持 `60 s` 物理预测时域、稳态与射流仍严格连续 2 窗确认 `6 s`）。单台阶到位仅需 **~30–35 s**，三台阶全程仅需 **~4.5 分钟**（耗油仅 ~210 µL）。

---

## 0. 强制路径与执行红线（Codex 必须逐条遵守）

| 固定项 | 精确路径 / 参数 |
| --- | --- |
| Python 解释器 | `E:\MCS_QT\.venv\Scripts\python.exe`（严禁裸用 `python`；PowerShell 5.1 禁止 `&&`/`||`） |
| 当日实验根目录 | `E:\MCS_QT_Data\experiments\tier1_live_20261209`（不存在则先创建；每次运行独立文件名，严禁覆盖已有文件） |
| 批次二标定档（已封印） | `E:\MCS_QT_Data\calibrations\tier1_batch2_in_chip_20261209\calibrated_metrology_batch2_in_chip.json`（`acceptance_status="accepted_in_chip_bias_observed"`, `physical_diameter_validated=false`，严禁擅自篡改） |
| 标准微米尺标定档 | `E:\MCS_QT_Data\calibrations\hikrobot_stage_micrometer_20261204_213025\optical_calibration.json`（`1.624667 ± 0.002859 µm/px`） |
| 固定相机与泵参数 | 相机 `HIKROBOT:DIRECT:0`（`hikrobot`，`80 µs / 100 FPS / gain 0 / 720×540 Mono8`）；泵 `COM3`（地址 `1`）；水相固定 `Q2 = 20 µL/min`；安全油相网格 `30 32 34 36 38 40 42 44 46 48 50 52 54 56 58 60` |
| 高速控制默认参数 | `--period-s 3.0 --response-wait-s 12.0 --poll-interval-s 0.25 --tolerance-um 1.0 --baseline-attempts 10`（如首片实测恢复慢于 12 s，可用 `--response-wait-s 15.0` 或 `18.0` 一键微调） |
| 受保护文件 | `E:\MCS_QT_Data\recognition\default.json`（全天前后 SHA-256 必须等于 `64a368a77dc610f001d08ad6b6dced7dc062bc0cd6e8bcbbda6f56963bed94fc`） |

**现场安全硬红线**：
1. **启泵前必须得到用户口头/文字确认**（芯片装好、油/水装满、焦距锁死、MVS 客户端预览已关闭、无明显气泡）。
2. **禁止跳过壁线捕获与 `--preflight-only`**：每片新芯片必须先完成公共三连步且 `ready_for_hardware == true`。
3. **每次运行结束必须立刻检查 `stop.verified == true`**；若任何一次运行出现 `stop.verified != true`，立即停止所有后续操作并提醒用户手动关闭注射泵电源。
4. **单管油量红线**：每管满油按 `1000 µL` 登记，任何运行若剩余油量接近 `150 µL` 系统会自动停机；两管之间传实际剩余油量 `--oil-ul` 或让用户补满 `1000 µL`。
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
   - **Codex 自动核验**：必须退出码 `0`、`qualified == true`、`status == "centered"`、`47.0 <= span_um <= 53.0`。回报 `<CHIP>_walls_overlay.png` 给用户 1 秒确认黄框贴合上下内壁；若不通过，让用户微调焦距或照明后换新前缀 `<CHIP>_try2` 重跑。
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
  --chip-id <CHIP> --oil-ul 1000 --water-ul 1000 --q1 50 --q2 20 `
  --period-s 3.0 --response-wait-s 12.0 --poll-interval-s 0.25
```
   - **Codex 自动核验**：读取 `<CHIP>_preflight.json`，确认 `ready_for_hardware == true`、`control_period_s == 3.0`、`immediate_nominal_on_target_change == true` 后，才可进入该芯片的正式启泵实验。

---

## 2. 逐片正式实验执行序列（Chip A → Chip E，全 3 s 高速模式）

> 在同一个 PowerShell 会话中先设定共用变量：
> ```powershell
> $PY   = "E:\MCS_QT\.venv\Scripts\python.exe"
> $DIR  = "E:\MCS_QT_Data\experiments\tier1_live_20261209"
> $OPT  = "E:\MCS_QT_Data\calibrations\hikrobot_stage_micrometer_20261204_213025\optical_calibration.json"
> $CAL  = "E:\MCS_QT_Data\calibrations\tier1_batch2_in_chip_20261209\calibrated_metrology_batch2_in_chip.json"
> $GRID = @(30,32,34,36,38,40,42,44,46,48,50,52,54,56,58,60)
> $FAST = @("--period-s","3.0","--response-wait-s","12.0","--poll-interval-s","0.25","--tolerance-um","1.0","--baseline-attempts","10")
> ```

---

### Chip A：EXP-1 定值拉齐 #1 + 首片健康门禁 + EXP-2 三台阶追踪 #1（一管油直接连跑完！）

#### 阶段 A0：执行 Chip A 公共三连步（生成 `chipA_walls.json` 等）。

#### 阶段 A1 · 开环对照基线（16 窗 × 3 s = **48 s**，约 45 µL 油）
```powershell
& $PY tools\run_control_tier1_experiment.py `
  --mode live --arm open_loop --allow-in-chip-calibrated-live `
  --confirm-live-hardware --confirm-raw-review --confirm-stop-path `
  --output "$DIR\chipA_exp1_openloop.json" `
  --calibration $CAL --optical-calibration $OPT `
  --wall-geometry "$DIR\chipA_walls.json" --wall-frame "$DIR\chipA_wall_frame.png" --wall-metadata "$DIR\chipA_wall_meta.json" `
  --pump-port COM3 --camera HIKROBOT:DIRECT:0 --camera-backend hikrobot `
  --chip-id chipA_exp1_openloop --oil-ul 1000 --water-ul 1000 --q1 50 --q2 20 `
  --target-um 61.0 --windows 16 @FAST `
  --confirmed-band 56.0 68.0 --safe-q1 $GRID
```
- **【Codex 立刻解析并向用户汇报】**：
  - `status`、`stop.verified`、每 3 s 窗平均有效帧数（正常应 ≥ 9/12）、末 12 窗中位数 $D_{A,50}$、`oil_remaining_ul`。
  - **锁定三片（Chip A/B/C）共同目标 `$D_STAR`**：默认 **`61.0`**（若 $D_{A,50}$ 整体偏高/偏低，由 Codex 建议一个距 $D_{A,50}$ 约 `+2.0 µm` 的安全内部值，用户确认后三片锁定不变）。
  - 确定三台阶序列 `$MULTI_STEPS`（默认 **`"0:63.0,90:59.0,180:61.5"`**，每台阶 90 s）和双台阶对照序列 `$DUAL_STEPS`（默认 **`"0:63.0,105:59.0"`**，每台阶 105 s）。

#### 阶段 A2 · `proposed` 定值拉齐（36 窗 × 3 s = **1.8 min**，约 90 µL 油，同管连跑）
```powershell
& $PY tools\run_control_tier1_experiment.py `
  --mode live --arm proposed --allow-in-chip-calibrated-live `
  --confirm-live-hardware --confirm-raw-review --confirm-stop-path `
  --output "$DIR\chipA_exp1_proposed.json" `
  --calibration $CAL --optical-calibration $OPT `
  --wall-geometry "$DIR\chipA_walls.json" --wall-frame "$DIR\chipA_wall_frame.png" --wall-metadata "$DIR\chipA_wall_meta.json" `
  --pump-port COM3 --camera HIKROBOT:DIRECT:0 --camera-backend hikrobot `
  --chip-id chipA_exp1_proposed --oil-ul 940 --water-ul 970 --q1 50 --q2 20 `
  --target-um $D_STAR --windows 36 @FAST `
  --confirmed-band 56.0 68.0 --safe-q1 $GRID
```
- **【首片健康门禁（Codex 自动核查汇报）】**：
  - 🟢 **直接继续**：`status == "completed"`、`stop.verified == true`、首步在 `≤ 6 s` 内发出、末 15 窗稳态 MAE `≤ 1.2 µm`、确认停启 `≤ 3` 次。
  - 🟡 **原地微调**：若因芯片真实压力恢复慢于 `12 s` 导致多调了 1–2 次，立刻把 `$FAST` 中的 `--response-wait-s` 调为 `15.0` 或 `18.0` 后继续，绝不废芯片。
  - 🔴 **暂停排障**：若频繁掉帧/壁线拒收、串口超时或连续长丝停机，立刻导出日志与原图排查。

#### 阶段 A3 · EXP-2 三台阶动态追踪 #1（90 窗 × 3 s = **4.5 min**，约 210 µL 油，同管余油 > 800 µL 可直接连跑！）
```powershell
& $PY tools\run_control_tier1_experiment.py `
  --mode live --arm proposed --allow-in-chip-calibrated-live `
  --confirm-live-hardware --confirm-raw-review --confirm-stop-path `
  --output "$DIR\chipA_exp2_multistep.json" `
  --calibration $CAL --optical-calibration $OPT `
  --wall-geometry "$DIR\chipA_walls.json" --wall-frame "$DIR\chipA_wall_frame.png" --wall-metadata "$DIR\chipA_wall_meta.json" `
  --pump-port COM3 --camera HIKROBOT:DIRECT:0 --camera-backend hikrobot `
  --chip-id chipA_exp2_multistep --oil-ul 820 --water-ul 900 --q1 50 --q2 20 `
  --schedule $MULTI_STEPS --windows 90 @FAST `
  --confirmed-band 56.0 68.0 --safe-q1 $GRID
```

---

### Chip B：EXP-1 定值拉齐 #2 + EXP-2 三台阶追踪 #2（同样 1 管满油 ~7 min 全部跑完！）

1. **阶段 B0**：执行 Chip B 公共三连步。
2. **阶段 B1（开环 16 窗 = 48 s）**：同 A1，输出 `chipB_exp1_openloop.json`。
3. **阶段 B2（`proposed` 定值拉齐 36 窗 = 1.8 min）**：同 A2，锁定同一 `$D_STAR`，输出 `chipB_exp1_proposed.json`（`--oil-ul` 填 B1 实际剩余下取整）。
4. **阶段 B3（EXP-2 三台阶 90 窗 = 4.5 min）**：同 A3，使用 `$MULTI_STEPS`，输出 `chipB_exp2_multistep.json`（`--oil-ul` 填 B2 实际剩余下取整；若 `< 450` 则先补满 `1000`）。

---

### Chip C：EXP-1 定值拉齐 #3 + EXP-3 原位 20 s 遮挡与域外目标拒接（1 管油 ~4.5 min 跑完！）

1. **阶段 C0**：执行 Chip C 公共三连步。
2. **阶段 C1（开环 16 窗 = 48 s）**：同 A1，输出 `chipC_exp1_openloop.json`。
3. **阶段 C2（`proposed` 拉齐 + 20 s 黑纸遮挡 + 域外 `90 µm` 拒接，66 窗 × 3 s = **3.3 min**）**：
```powershell
& $PY tools\run_control_tier1_experiment.py `
  --mode live --arm proposed --allow-in-chip-calibrated-live `
  --confirm-live-hardware --confirm-raw-review --confirm-stop-path `
  --output "$DIR\chipC_exp1_exp3_disturbance.json" `
  --calibration $CAL --optical-calibration $OPT `
  --wall-geometry "$DIR\chipC_walls.json" --wall-frame "$DIR\chipC_wall_frame.png" --wall-metadata "$DIR\chipC_wall_meta.json" `
  --pump-port COM3 --camera HIKROBOT:DIRECT:0 --camera-backend hikrobot `
  --chip-id chipC_exp1_exp3 --oil-ul 940 --water-ul 970 --q1 50 --q2 20 `
  --schedule "0:$D_STAR,150:90.0" --windows 66 @FAST `
  --confirmed-band 56.0 68.0 --safe-q1 $GRID
```
   - **【人工物理配合时间点（由 Codex 计时提示）】**：
     - `0–80 s`：不动，等待系统 35 s 内拉齐并稳住 `$D_STAR`；
     - **`80 s`**：黑纸片遮光整 **`20 s`**；
     - **`100 s`**：移开黑纸片，不动按钮，观察在 `6 s`（2 窗）内重建恢复；
     - **`150–198 s`**：程序自动切换域外目标 `90.0 µm`，验证安全拒接、`0` 调泵。

---

### Chip D：EXP-4 真机硬对照 #1（AB：`discrete_pi` → `proposed`，每臂仅 **3.5 min**，1 管油两臂都能跑完！）

1. **阶段 D0**：执行 Chip D 公共三连步。
2. **阶段 D1（`discrete_pi` 臂，70 窗 × 3 s = **3.5 min**，约 165 µL 油）**：
```powershell
& $PY tools\run_control_tier1_experiment.py `
  --mode live --arm discrete_pi --allow-in-chip-calibrated-live `
  --confirm-live-hardware --confirm-raw-review --confirm-stop-path `
  --output "$DIR\chipD_exp4_discrete_pi.json" `
  --calibration $CAL --optical-calibration $OPT `
  --wall-geometry "$DIR\chipD_walls.json" --wall-frame "$DIR\chipD_wall_frame.png" --wall-metadata "$DIR\chipD_wall_meta.json" `
  --pump-port COM3 --camera HIKROBOT:DIRECT:0 --camera-backend hikrobot `
  --chip-id chipD_exp4_pi --oil-ul 1000 --water-ul 1000 --q1 50 --q2 20 `
  --schedule $DUAL_STEPS --windows 70 @FAST `
  --confirmed-band 56.0 68.0 --safe-q1 $GRID
```
3. **阶段 D2（`proposed` 臂，同片同目标 70 窗 = **3.5 min**）**：把 `--arm discrete_pi` 改为 `--arm proposed`，输出 `chipD_exp4_proposed.json`，`--chip-id chipD_exp4_proposed`，`--oil-ul` 填 D1 实际剩余下取整（余油 > 750 µL 甚至免补油，或补满 `1000 µL` 更整齐）。

---

### Chip E：EXP-4 真机硬对照 #2（BA 反序：`proposed` → `standard_mpc`，每臂 **3.5 min**）

1. **阶段 E0**：执行 Chip E 公共三连步。
2. **阶段 E1（先跑 `proposed` 臂，70 窗 = 3.5 min）**：同 D2，输出 `chipE_exp4_proposed.json`，`--chip-id chipE_exp4_proposed`，`--schedule $DUAL_STEPS`。
3. **阶段 E2（无停启残差 `standard_mpc` 臂，同片同目标 70 窗 = 3.5 min）**：把 `--arm` 改为 `--arm standard_mpc`，输出 `chipE_exp4_standard_mpc.json`，`--chip-id chipE_exp4_standard_mpc`。

---

## 3. 全天收尾自动汇总与封印（Codex 执行）

全部运行（或当日已完成片数）结束后，Codex 必须执行只读汇总脚本，向 `$DIR\daily_summary.json`、`$DIR\daily_summary.md` 与 `$DIR\manifest.json` 输出：
1. 每一管运行的完整对照表：`chip_id`、`arm`、`status`、`control_period_s`、开环/闭环稳态 MAE（µm）、首次出手时间（s）、调节到位时间（s）、最大超调（µm）、确认停启次数、累计耗油（µL）、最低剩余油量（µL）、遮挡期调泵数、域外期调泵数、P95 采集到识别延迟（ms）、`stop.verified`、落盘原始 PNG 帧数；
2. 核验 `E:\MCS_QT_Data\recognition\default.json` SHA-256 仍等于 `64a368a77dc610f001d08ad6b6dced7dc062bc0cd6e8bcbbda6f56963bed94fc`；
3. 封印当日全部 JSON 与原图清单哈希到 `$DIR\manifest.json`，不修改源码、不推送大数据文件到 Git。
