# 2026-12-09 真机闭环试车与批次二实验操作计划

> **日期**：2026-12-09  
> **目标**：先用 **1 片普通 `50 µm` 芯片**做 30 分钟摸底试车（彻底摸清真机闭环真实能力底线与恢复时标），确认过关后再按优先级推进冲刺一区论文的 **EXP-1 ~ EXP-4** 真机闭环数据采集。  
> **核心原则**：**先小步试车、不赌运气、不白废芯片；全程锁死生成区、不动载物台；所有原始帧自动留档。**

---

## 一、固定硬件与标定基线（全天保持一致，中途不改）

| 项目 | 固定设定 / 路径 |
| --- | --- |
| 相机参数 | 海康 `HIKROBOT:DIRECT:0`，`720×540 Mono8`，曝光 **`80 µs`**，增益 **`0.0`**，帧率 **`100 FPS`** |
| 标准微米尺标定 | `E:\MCS_QT_Data\calibrations\hikrobot_stage_micrometer_20261204_213025\optical_calibration.json`（`1.624667 ± 0.002859 µm/px`，代码已锁死最高优先级，不会被通道宽覆盖） |
| 批次二真机标定档 | `E:\MCS_QT_Data\calibrations\tier1_batch2_in_chip_20261209\calibrated_metrology_batch2_in_chip.json`（片 2 `G1 M2`：`κ=0.9325, c_film=0.8479`，`acceptance_status="accepted_in_chip_bias_observed"`，诚实保持 `physical_diameter_validated=false`，由在线偏置观测器补偿片间静态偏置） |
| TS 注射泵 | 串口 `COM3`（地址 `1`），1 mL 油针装满 **`1000 µL`**（硬停机安全余量 `150 µL`，单管安全可用 **`850 µL`**，足够连续跑 `14–16 分钟`） |
| 流量安全域 | 固定水相 **`Q2 = 20 µL/min`**，油相安全域 **`Q1 ∈ [30, 60] µL/min`**（2 µL/min 编码网格，避开 70 档射流区） |
| Python 入口 | `E:\MCS_QT\.venv\Scripts\python.exe`（严禁裸用系统 Python） |
| 当日数据目录 | `E:\MCS_QT_Data\experiments\tier1_live_20261209\`（每次运行用独立时间戳文件名，严禁覆盖） |

---

## 二、每片芯片上机前必做 3 分钟预检（五步缺一不开泵）

1. **装片排泡**：确认油相 `1000 µL`、水相充足，目视生成区无大段空气柱、无纤维杂质、流向 `right_to_left`、成像清晰无明显虚焦。
2. **锁定视野**：将生成区直道居中对焦后**锁死载物台与焦距，整片实验期间绝不再动**。
3. **取壁线 + 静帧**：在软件界面或采集脚本保存当前视野 1 帧原始灰度图 `wall_frame.png`、对应元数据 `wall_metadata.json`（含 `"exposure_us": 80.0`）和两条生成区内壁 `wall_geometry.json`。
4. **零调泵静态预检（`--preflight-only`）**：运行下方预检命令，确认输出 JSON 中 **`ready_for_hardware: true`**（5 项检查全 `True`：油量与流率、微米尺、壁线居中、80 µs 曝光、标定授权）：

```powershell
E:\MCS_QT\.venv\Scripts\python.exe tools\run_control_tier1_experiment.py `
  --mode live --preflight-only --allow-in-chip-calibrated-live `
  --output E:\MCS_QT_Data\experiments\tier1_live_20261209\chip0_preflight.json `
  --calibration E:\MCS_QT_Data\calibrations\tier1_batch2_in_chip_20261209\calibrated_metrology_batch2_in_chip.json `
  --optical-calibration E:\MCS_QT_Data\calibrations\hikrobot_stage_micrometer_20261204_213025\optical_calibration.json `
  --wall-geometry E:\MCS_QT_Data\experiments\tier1_live_20261209\chip0_walls.json `
  --wall-frame E:\MCS_QT_Data\experiments\tier1_live_20261209\chip0_wall_frame.png `
  --wall-metadata E:\MCS_QT_Data\experiments\tier1_live_20261209\chip0_wall_meta.json `
  --pump-port COM3 --camera HIKROBOT:DIRECT:0 --camera-backend hikrobot `
  --chip-id chip0_shakedown --oil-ul 1000 --water-ul 1000 --q1 50 --q2 20
```

5. **确认急停通道**：手边备好电源/泵急停键和一块不透光黑纸片（供 20 s 遮挡实验用）。

---

## 三、上半场（核心摸底）：1 片普通芯片 · 30 分钟真机试车（Chip 0）

> **目的**：先只花 **1 片普通无观察区 `50 µm` 芯片**，用真实硬件彻底验出系统的真实调节能力与真实恢复时间，绝不盲目消耗后面 4 片。

### 步骤 A · 纯开环摸底（5 分钟，约耗油 220 µL）
1. 以 `--arm open_loop`（不调泵）在 **`50/20 µL/min`** 跑 **`120 s`（12 窗）**，记下稳态中位数 $D_{50}$ 与 10 s 窗内抖动幅度；
2. 停泵，再手动改起点 **`40/20 µL/min`** 跑 **`120 s`（12 窗）**，记下稳态中位数 $D_{40}$ 以及**从启泵到直径真正拉平经过了多少秒**（真实恢复时间 $T_{\text{settle}}$）。
3. **检查 3 个关键读数**：
   - 实时采集是否流畅、每个 10 s 窗 `valid_frames / expected_frames ≥ 0.9`？
   - $D_{50}$ 到 $D_{40}$ 的清晰变化量是否 ≥ `2.5–3.5 µm`（例如 `59.5 → 62.8 µm`）？
   - 稳态 10 s 窗之间的随机抖动是否在 `±0.6 µm` 以内？

### 步骤 B · 单台阶闭环试车 + 20 s 遮挡测试（8 分钟，换满油或同管余油充足时连跑）
- 设定 1 个落在 $(D_{50}, D_{40})$ 内部的目标 $D^*$（例如实测 $D_{50}=59.5\,\mu\text{m}$、$D_{40}=63.0\,\mu\text{m}$，则设 **`--target-um 62.0`**，`--confirmed-band 57.5 66.0`），运行：

```powershell
E:\MCS_QT\.venv\Scripts\python.exe tools\run_control_tier1_experiment.py `
  --mode live --arm proposed --allow-in-chip-calibrated-live `
  --confirm-live-hardware --confirm-raw-review --confirm-stop-path `
  --output E:\MCS_QT_Data\experiments\tier1_live_20261209\chip0_shakedown_live.json `
  --calibration E:\MCS_QT_Data\calibrations\tier1_batch2_in_chip_20261209\calibrated_metrology_batch2_in_chip.json `
  --optical-calibration E:\MCS_QT_Data\calibrations\hikrobot_stage_micrometer_20261204_213025\optical_calibration.json `
  --wall-geometry E:\MCS_QT_Data\experiments\tier1_live_20261209\chip0_walls.json `
  --wall-frame E:\MCS_QT_Data\experiments\tier1_live_20261209\chip0_wall_frame.png `
  --wall-metadata E:\MCS_QT_Data\experiments\tier1_live_20261209\chip0_wall_meta.json `
  --pump-port COM3 --camera HIKROBOT:DIRECT:0 --camera-backend hikrobot `
  --chip-id chip0_shakedown --oil-ul 1000 --water-ul 1000 --q1 50 --q2 20 `
  --target-um 62.0 --windows 30 --baseline-attempts 6 `
  --confirmed-band 57.5 66.0 `
  --safe-q1 30 32 34 36 38 40 42 44 46 48 50 52 54 56 58 60
```

- **现场操作节奏**：
  - `0–200 s`：不动任何东西，观察控制器是否经 **1–2 次停启** 把直径拉进 `62.0 ± 1.0 µm` 并稳住；
  - `200–220 s`（稳住后）：用黑纸片遮光整 **`20 s`**，220 s 移开，观察是否 **`0` 次调泵** 并在 2 窗内自动恢复；
  - 跑满 30 窗自动安全停机，自动生成 `chip0_shakedown_live.json` 与原始帧目录 `chip0_shakedown_live.raw_frames/`。

### 试车 Go / Tune / Stop 判定门禁（做完立刻把 JSON 发给我一起看）
- **🟢 绿灯（直接进入下半场正式实验）**：`status == "completed"`、每窗覆盖 ≥ 90%、1–3 次停启拉进目标 `±1.0 µm`、20 s 遮挡 `0` 误调泵且自愈、自动停机核验 `verified: true`。
- **🟡 黄灯（原地微调参数再跑 1 次，不废新芯片）**：出现以下任意情况，立刻把 `chip0_shakedown_live.json` 发我，5 分钟调好参数再开正式片：
  - 切档后真实恢复慢于 `20 s`（如需要 `30–40 s`）导致控制器过早补调 → 调大 `response_wait_s`；
  - 芯片固有窗抖动在 `±0.8–1.2 µm` 导致擦边触发多余微调 → 将容差带合理放宽到 `±1.2 µm` 或 `±1.5 µm`；
  - 串口单次调泵耗时 > `8 s` → 核对 `transaction_deadline_s`。
- **🔴 红灯（暂停正式实验，先排障）**：管路有脉动/进气、频繁掉帧/壁线不居中、或串口报错停机 → 直接发日志和 `raw_frames/` 里的原图给我逐帧排查。

---

## 四、下半场（试车绿灯后）：批次二正式实验（按论文价值从高到低排程）

> 按优先级推进；**时间够就多跑，哪怕当天先拿下优先级 1 + 2，已经握住论文最核心的两张主图**，优先级 3 可顺延次日。

### 优先级 1 · EXP-1 + EXP-3：跨 3 片定值拉齐 + 原位抗扰（Chip A、Chip B、Chip C，3 片普通片）
- **统一目标 $D^*$**：根据试车 Chip 0 与 Chip A 的实测范围，锁定一个对 3 片都处于安全中部的共同目标（推荐 **`61.0 µm`**，具体按 Chip A 实测中值微调后三片锁死不变）。
- **每片单管连跑流程（每片 ~10 分钟 / ~450 µL 油）**：
  1. **开环对照段**：先跑 `--arm open_loop`（`50/20`，`--windows 8`，约 80 s），录下该芯片的真实开环自然偏移；
  2. **闭环拉齐段**：同一片立刻换 `--arm proposed`（起点 `50/20`，目标 **`D*`**，`--windows 24`，约 4 分钟），拉齐至 `D* ± 1.0 µm` 并连续稳住 ≥ 6 窗（60 s）；
  3. **仅在 Chip C 末段顺手完成 EXP-3 原位抗扰**（把 Chip C 闭环段改为 `--windows 34` + `--schedule "0:61.0,260:90.0"`）：
     - `0–160 s`：正常闭环稳住 `61.0 µm`；
     - `160–180 s`：黑纸片遮光 **`20 s`**，180 s 撤开，观察至 `260 s` 自愈；
     - `260–340 s`：程序自动切换域外目标 **`90.0 µm`**，观察系统安全拒接、`0` 次调泵。

### 优先级 2 · EXP-2：单芯片多台阶动态追踪（复用 Chip A、Chip B，0 额外芯片，换满油 1000 µL）
- 跑 3 台阶（按本片实测安全内部设定 `3–4 µm` 舒适跨度，例如 `--schedule "0:63.0,210:59.0,420:61.5"`，`--windows 63`，全程约 `10.5 min` / `~480 µL`）：
```powershell
E:\MCS_QT\.venv\Scripts\python.exe tools\run_control_tier1_experiment.py `
  --mode live --arm proposed --allow-in-chip-calibrated-live `
  --confirm-live-hardware --confirm-raw-review --confirm-stop-path `
  --output E:\MCS_QT_Data\experiments\tier1_live_20261209\chipA_multistep_proposed.json `
  --calibration E:\MCS_QT_Data\calibrations\tier1_batch2_in_chip_20261209\calibrated_metrology_batch2_in_chip.json `
  --optical-calibration E:\MCS_QT_Data\calibrations\hikrobot_stage_micrometer_20261204_213025\optical_calibration.json `
  --wall-geometry E:\MCS_QT_Data\experiments\tier1_live_20261209\chipA_walls.json `
  --wall-frame E:\MCS_QT_Data\experiments\tier1_live_20261209\chipA_wall_frame.png `
  --wall-metadata E:\MCS_QT_Data\experiments\tier1_live_20261209\chipA_wall_meta.json `
  --pump-port COM3 --camera HIKROBOT:DIRECT:0 --camera-backend hikrobot `
  --chip-id chipA_multistep --oil-ul 1000 --water-ul 1000 --q1 50 --q2 20 `
  --schedule "0:63.0,210:59.0,420:61.5" --windows 63 --baseline-attempts 6 `
  --confirmed-band 57.5 66.0 `
  --safe-q1 30 32 34 36 38 40 42 44 46 48 50 52 54 56 58 60
```

### 优先级 3 · EXP-4：同芯片真机基线硬对照（Chip D、Chip E，2 片普通片，AB / BA 配对）
- **Chip D（传统离散 PI vs Proposed）**：
  - 第 1 管：`--arm discrete_pi`，`--schedule "0:63.0,240:59.0"`，`--windows 48`（~8 min）；
  - 停泵补满油至 `1000 µL`；
  - 第 2 管（同片同视野）：`--arm proposed`，完全相同 `--schedule "0:63.0,240:59.0"`，`--windows 48`（~8 min）。
- **Chip E（反序 BA：Proposed vs 无停启残差 Standard MPC）**：
  - 第 1 管：`--arm proposed`，`--schedule "0:63.0,240:59.0"`，`--windows 48`；
  - 停泵补满油至 `1000 µL`；
  - 第 2 管：`--arm standard_mpc`，完全相同 `--schedule "0:63.0,240:59.0"`，`--windows 48`。

### 可选加分项 · EXP-0（仅当天时间充裕、且有洁净观察区芯片时补拍）
- 1 片带 `430×50 µm` 观察区洁净片，固定 **`50/20 µL/min`、`80 µs`**，**全程绝不停泵、绝不断流**：稳流 60 s 后先录生成区 `60 s` → 泵不停、轻移载物台对焦观察区录 `60 s` → 移回生成区再录 `30 s`。用于把跨片静态盲测本身进一步压进 `< 2 µm`。

---

## 五、现场突发状况快速处置表

| 现象 | 立刻处置 |
| --- | --- |
| 原图出现厚黑边空气柱 / 气泡 | 立即停止本次采集，冲洗排气确认干净再重开新时间戳文件（**原文件保留并登记为气泡排除**） |
| 某档突然变成连续长丝 / 射流 | **不要手动乱调**，观察门控是否在连续 2 窗确认后自动回锚或安全停机；若持续长丝则检查针管余液与芯片堵管 |
| `--preflight-only` 报 `wall_centered: false` | 重新精调焦距与照明亮度，重取当前视野 `wall_geometry.json` 再测，绝不手改数字硬跑 |
| 窗口 `valid_frames` 频繁掉到 `< 9/10` | 检查是否误开了其他占用 CPU/相机的软件（如 MVS 客户端），关闭 MVS 预览独占后再跑 |
| 油相剩余逼近 `150 µL` | 系统会自动 `oil_or_water_reserve_stop` 安全停机；补满 1000 µL 再开下一管 |

---

## 六、现场记录速记表（每跑完一管填一行）

| 序号 | 芯片编号 | 实验项 & 臂 | 起始/目标设定 | 实测开环均值 (µm) | 确认停启次数 | 剩余油量 (µL) | 状态 / 异常备注 | 输出 JSON 文件名 |
| :---: | --- | --- | --- | :---: | :---: | :---: | --- | --- |
| 1 | Chip 0 | 开环摸底 `50→40` | `50/20`, `40/20` | | 0 | | 记恢复秒数 $T_{\text{settle}}$ | |
| 2 | Chip 0 | 闭环试车 + 20s遮挡 | `proposed` | | | | 绿/黄/红灯判定 | |
| 3 | Chip A | EXP-1 开环 + 拉齐 | `open_loop` → `proposed` | | | | | |
| 4 | Chip A | EXP-2 三台阶 | `proposed` | — | | | | |
| 5 | Chip B | EXP-1 开环 + 拉齐 | `open_loop` → `proposed` | | | | | |
| 6 | Chip B | EXP-2 三台阶 | `proposed` | — | | | | |
| 7 | Chip C | EXP-1 + EXP-3 抗扰 | `open_loop` → `proposed` | | | | 记遮挡起止秒数 | |
| 8 | Chip D | EXP-4 AB 对照 | `discrete_pi` → `proposed` | | | | | |
| 9 | Chip E | EXP-4 BA 对照 | `proposed` → `standard_mpc` | | | | | |
