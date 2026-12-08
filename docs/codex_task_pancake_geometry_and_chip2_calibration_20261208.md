# Codex 执行指令书：`H = 50 µm` 扁饼几何物理重构、2026-12-08 洁净片 2 与三曝光消融标定、全三片跨片盲测及 `70/20` 真实射流验证

- **任务编号**：`CODEX-PANCAKE-CHIP2-METROLOGY-20261208`
- **制定日期**：2026 年 12 月 8 日
- **架构师 / 验收方**：Antigravity (Gemini)
- **执行方**：Codex CLI
- **重大物理事实更正（用户于 2026-12-08 20:47 确认并附全芯片 CAD 结构图）**：
  1. **整片芯片为单层刻蚀，全通道统一高度 `H = 50 µm`**（CAD 平面图确认：右侧双入口均带微柱过滤阵列，油相外框环绕对称汇入十字聚焦口 → `50 × 50 µm` 生成区直道 → 喇叭口扩张 → **`430 µm` 宽 × `50 µm` 高观察区直道** → 左侧出口）。
  2. 此前将观察区误记为 `430 × 430 µm` 深腔并直接套用自由球体积 $V = \frac{\pi}{6} D_{\text{proj}}^3$ 的假设**正式废止**。当 $D_{\text{proj}} > H = 50\,\mu\text{m}$ 时，液滴受上下平壁约束变扁，界面力学中存在两种核心几何模型（用户特别提醒：未必是刚性平顶圆角扁饼，也可能是光滑“压扁的圆”/扁椭球）：
     - **几何 G1 · 圆角扁饼（Toroidal-Rim Pancake，Musterd et al., *Lab Chip* 2015 / Nie et al. 2008，最小表面能平顶贴壁模型）**：$r_0 = (D_{\text{proj}}-H)/2,\; V_{\text{pancake}} = \pi H r_0^2 + \frac{\pi^2}{4} H^2 r_0 + \frac{\pi}{6} H^3$；
     - **几何 G2 · 扁椭球（Oblate Spheroid / 压扁的圆，光滑无平顶曲率模型）**：$V_{\text{oblate}} = \frac{\pi}{6} D_{\text{proj}}^2 H,\; D_{\text{eq, oblate}} = (D_{\text{proj}}^2 H)^{1/3}$（与 G1 在 `58–73 µm` 区间相差 `1.0–2.6 µm` / 体积差 `5%–11%`，构成受限压缩几何的物理下界）；
     - **几何 G3 · 润滑膜修正 / Young-Laplace 过渡敏感性**：以 $H_{\text{eff}} \in \{45, 47, 48, 50, 52, 55\}\,\mu\text{m}$ 覆盖上下壁 Bretherton 油膜厚度（每侧 `~0.5–1.5 µm`）与微通道刻蚀公差。
     - **本轮必须将 G1（圆角扁饼）与 G2（扁椭球）并列实现与系统对比**（并结合生成区 $c_{\text{film}} < 1$ 物理自洽性及节距/三曝光质量守恒检验哪一几何更贴合实验真值），彻底消除几何形状假设争议！
  3. 观察区与生成区的真实截面积比为 **`(430 × 50) / (50 × 50) = 8.6 倍`**（此前 `74 倍` 表述同步更正）。

---

## 零、全局不可逾越红线（全程逐项核验）

1. **零硬件操作**：全程纯离线分析、物理重构、录制帧演练与单元测试，严禁连接或操控真实相机、TS 泵或串口。
2. **环境与 Shell 约束**：所有 Python 与 `pytest` 命令必须使用 `.venv\Scripts\python.exe` 并设置 `$env:QT_QPA_PLATFORM = 'offscreen'`；Windows PowerShell 5.1 严禁使用 `&&` 或 `||`。
3. **只读保护**：
   - 严禁修改 `E:\MCS_QT_Data\recognition\default.json`（前后核验 SHA-256 为 `64a368a77dc610f001d08ad6b6dced7dc062bc0cd6e8bcbbda6f56963bed94fc`）；
   - 严禁修改 `E:\MCS_QT_Data\experiments\*20261208*`、`*20261207*`、`*20261204*` 下任何原始采集数据；
   - 严禁覆写 `E:\MCS_QT_Data\analysis\` 下任何已有分析目录（包括 `batch1_paired_metrology_20261207/`）；本轮全部产物写入独立新目录 `E:\MCS_QT_Data\analysis\chip2_pancake_exposure_metrology_20261208\`。
4. **物理诚实与签发权限红线**：
   - 无参默认 `Tier1Metrology()` 的 `physical_diameter_validated` 必须继续保持 `False`；
   - 新产出的轻量标定档案 `calibrated_metrology_pancake_v2.json` 先置 `acceptance_status = "pending_architect_review"`、`physical_diameter_validated = false`，待架构师独立审图验收通过后再由显式步骤正式签发；
   - 严禁隐瞒任何中断目录、跨片差异或非单分散样本：必须明确登记 `new_chip_50_paired_20261208_175204`（20.2 s 泵状态异常中断，排除拟合但记入总目录）、`50/20 20 µs` 右侧断滴拉伸颈部、以及 12-08 / 12-04 / 12-07 三片实测观察区宽度的细微差异。

---

## 一、已核实的 2026-12-08 洁净片 2 全套新数据清单与预检核心发现

2026-12-08 采回了一整套**极高单分散性（观察区 CV 低至 `2.0%–4.8%`、零合并、无杂质、稳定亮度 `~123 DN @ 80 µs`）的标定片 2 数据**，并包含梦寐以求的 **`50/20` 三曝光消融（`80 / 40 / 20 µs`）** 及 **`70/20` 真实连续射流/长丝序列**：

| 序号 | 目录（`E:\MCS_QT_Data\experiments\`） | 子目录与曝光 | 实际回读 `Q1 / Q2` | 状态与预检结论 |
| :---: | --- | --- | :---: | --- |
| 1 | `new_chip_30_paired_20261208_173655` | `generation` / `observation` (`80 µs`) | `30.030 / 20.000` | 均完整 180 s / 3600 帧；单分散洁净，观察区 $D_{\text{proj}} \approx 72.6\,\mu\text{m}$ → 扁饼 $D_{\text{eq}}(H=50) \approx 66.7\,\mu\text{m}$ |
| 2 | `new_chip_40_paired_20261208_174424` | `generation` / `observation` (`80 µs`) | `40.000 / 20.000` | 均完整 180 s / 3600 帧；**核心同片留出盲测档**，CV `~4.2%`，扁饼 $D_{\text{eq}} \approx 62.4\,\mu\text{m}$ |
| 3 | `new_chip_50_paired_20261208_175204` | `generation` (`80 µs`) | `50.000 / 20.000` | **20.2 s 中断**（`Unexpected pump channel run state`），完整登记后排除拟合 |
| 4 | `new_chip_50_paired_20261208_175342` | `generation` / `observation` (`80 µs`)<br>`generation_40us` / `observation_40us` (`40 µs`)<br>`generation_20us` / `observation_20us` (`20 µs`) | `50.000 / 20.000` | **6 段全部 180 s / 3600 帧大满贯！** 灰度线性响应 `122.8 / 61.1 / 30.3 DN`；观察区 CV 仅 `2.0%–4.0%`，扁饼 $D_{\text{eq}} \approx 58.8\text{–}60.7\,\mu\text{m}$ |
| 5 | `new_chip_60_paired_20261208_181049` | `generation` / `observation` (`80 µs`) | `59.880 / 20.000` | 均完整 180 s / 3600 帧；单分散洁净，CV `~4.8%`，扁饼 $D_{\text{eq}} \approx 57.5\,\mu\text{m}$ |
| 6 | `new_chip_70_paired_20261208_181806` | `generation` (`80 µs`，无观察区) | `69.930 / 20.000` | 完整 180 s / 3600 帧；**全程真实连续射流／长丝**，用于容错视觉与门控零泄漏盲测！ |

**架构师预检已验证的重大物理突破（本轮建模核心指导）**：
- 在 `50/20` 三曝光消融中，默认 YOLO 链测出的表观轴长随曝光时间严格呈线性缩短：`80 µs → 105.30 µm`、`40 µs → 95.49 µm`、`20 µs → 90.03 µm`（斜率 **`0.255 µm/µs`**，对应有效拖影响应系数 $\alpha_{\text{eff}} = (\Delta L / \Delta T_e) / \bar{v} \approx \mathbf{0.55}$，外推零曝光截距 `~84.9 µm` 明显大于肉眼实际液滴长度 `~60–65 µm`，揭示了 YOLO 框在前后明场弯月面折射晕环上存在 **`~15–22 µm` 的固定外扩偏置 $\Delta L_{\text{end}}$**！）；
- 一旦采用 **`H = 50 µm` 扁饼真值** + **由三曝光锁定的有效拖影系数 $\alpha_{\text{eff}}$ 与端点偏置 $\Delta L_{\text{end}}$**，仅粗略试算就使 2026-12-08 全部 6 组（含留出 `40/20` 与跨曝光 `40 µs / 20 µs`）误差全面掉入 **`±0.18 ~ ±1.03 µm`**（`40/20` 留出误差仅 **`+0.48 µm`** / `0.77%`）！

---

## 二、5 阶段精准执行任务规格

### Phase 1：升级共享物理几何核心（`backend/vision/plug_geometry.py` & `backend/campaign/tier1_supervision.py`）

1. **在 `backend/vision/plug_geometry.py` 新增受限观测几何（圆角扁饼 G1 + 扁椭球 G2）与向后兼容端点偏置函数**（不得破坏任何现有函数签名或历史测试！）：
   - **G1 · 圆角扁饼（Toroidal-Rim Pancake）**：
     - `confined_pancake_volume_um3(projected_diameter_um: float, channel_height_um: float = 50.0) -> float`：校验有限正数；$D_{\text{proj}} \le H$ 退化为自由球 $\frac{\pi}{6} D_{\text{proj}}^3$；$D_{\text{proj}} > H$ 按 $r_0 = (D_{\text{proj}} - H)/2,\; V = \pi H r_0^2 + \frac{\pi^2}{4} H^2 r_0 + \frac{\pi}{6} H^3$；
     - `confined_pancake_equivalent_sphere_diameter_um(projected_diameter_um: float, channel_height_um: float = 50.0) -> float`：返回 $(6 V / \pi)^{1/3}$；
     - `confined_pancake_projected_diameter_um(volume_um3: float, channel_height_um: float = 50.0) -> float`：闭式一元二次精确反解（往返误差 `< 1e-9 µm`）；
   - **G2 · 扁椭球（Oblate Spheroid / 压扁的圆）**：
     - `confined_oblate_volume_um3(projected_diameter_um: float, channel_height_um: float = 50.0) -> float`：$D_{\text{proj}} \le H$ 退化为自由球；$D_{\text{proj}} > H$ 返回 $\frac{\pi}{6} D_{\text{proj}}^2 H$；
     - `confined_oblate_equivalent_sphere_diameter_um(projected_diameter_um: float, channel_height_um: float = 50.0) -> float`：返回 $(6 V / \pi)^{1/3}$；
     - `confined_oblate_projected_diameter_um(volume_um3: float, channel_height_um: float = 50.0) -> float`：精确反解（$V \le \frac{\pi}{6} H^3$ 返回 $(6V/\pi)^{1/3}$，否则返回 $\sqrt{6 V / (\pi H)}$，往返误差 `< 1e-9 µm`）；
   - `motion_blur_compensated_plug_length_um(..., endpoint_offset_um: float = 0.0)`：新增默认 `0.0` 的 `endpoint_offset_um` 参数（校验有限值），执行 `apparent_length_um - endpoint_offset_um - motion_um` 并保持 `> channel_width_um / 3` 校验。
2. **在 `backend/campaign/tier1_supervision.py` 扩展 `Tier1Metrology`**（严格向后兼容）：
   - 新增默认字段 `endpoint_offset_um: float = 0.0`、`observation_geometry: str = "confined_pancake_50um"` 与 `model_name: str | None = None`；
   - `diameter_um()` 将 `endpoint_offset_um` 传入 `motion_blur_compensated_plug_length_um()`；
   - `from_calibration_file()` 支持读取可选 `endpoint_offset_um`（缺省 `0.0`），将受控物理模型白名单扩展为 `{"M1_mean_velocity", "M2_joint_blur_film", "M4_exposure_anchored_offset"}`（其中 `M4` 校验 `0.25 <= kappa <= 1.50`、`0.50 <= c_film <= 1.05`、`-10.0 <= endpoint_offset_um <= 40.0`；`M1` 仍强制 `kappa == 1.0` 且 `endpoint_offset_um == 0.0`），并兼容 `schema_version in {1, 2}`（v2 明确记录 `observation_geometry` 与 `manifest_sha256` 轻量指针）；
   - 无参 `Tier1Metrology()` 默认行为与 `physical_diameter_validated = False` 100% 保持不变。

---

### Phase 2：2026-12-08 洁净片 2 全量审计、三曝光物理解耦与 `70/20` 真实射流验证

新建模块化分析入口 `tools/analyze_chip2_pancake_metrology.py`（复用已有通用工具，合理拆分模块），输出全部写入 `E:\MCS_QT_Data\analysis\chip2_pancake_exposure_metrology_20261208\`：

1. **6 组生成区全时程审计、精准内壁居中与三方法长度量测**（`30_80, 40_80, 50_80, 50_40, 50_20, 60_80`）：
   - 全 3600 帧活动度扫描，确定每段稳定成滴窗口（核查起滴延迟；重点核查 `50_20us` 全段右侧颈部拉丝行为，区分左侧独立液滴与右侧拉伸颈部，保证只统计完整独立液滴）；
   - 逐段独立内壁定位并通过 `precheck_wall_centering()` 严格居中（**注意防止 `50_80 / 50_40 / 60_80` 误吸附到外侧暗壁导致跨度偏大到 `~34 px`！务必核验 6 段内壁跨度一致在 `~30–31.5 px` ≈ `49–51 µm` 附近并导出全部壁线+检测框审核叠图！**；对暗图 `40 µs / 20 µs` 仅允许在定位内壁时做线性归一化，**推理模型同时报告原图与线性增益对齐对照**，确认模型输出无亮度漂移偏差）；
   - 在每段稳态帧（建议均匀采样 `≥ 60–100` 帧）上同时输出 **3 套生成区轴长测量**：
     1. **冻结默认 YOLO 链**（线上同源主口径）；
     2. **Route 1 候选链**（严格不重叠参考帧初始化）；
     3. **原图直接物理弯月面光学端帽量测**（沿扶正通道中线对单个液滴剖面同时记录外包络 10% 阈值长度与半高宽 50% 梯度峰长度——用于与 YOLO 框对照，直接验证肉眼看到的外扩偏置 $\Delta L_{\text{end}}$ 与卷积半高宽效应！）；
   - 同步量测 4 档（`30/40/50/60 @ 80 µs`）及 `50/20 @ 40 µs` 的同帧相邻液滴节距 $\text{pitch}_i$，结合扁饼真实体积 $V_{\text{pancake}, i}$ 独立计算连续性液滴速度 $v_{d,\text{pitch}}$ 与物理滑移比 $\kappa_{\text{pitch}} = v_{d,\text{pitch}} / \bar{v}$！
2. **6 组观察区 `H = 50 µm` 扁饼真值提取与单分散审计**：
   - 核验 6 组观察区宽通道跨度（记录实测 `~434–441 µm` 并与标称 `430 µm` 对比分析）；
   - 审计冲洗稳定段（例如对比 `[60, 180) s` vs `[100, 180) s` 稳定性，剔除早期切档残留）；
   - 对每组同时计算并报告：
     - 投影圆径 $D_{\text{proj}}$（中位数、均值、SD、CV%、帧级 bootstrap 95% CI、是否单峰单分散）；
     - **G1 圆角扁饼（`H = 50 µm`）** 真实体积 $V_{\text{pancake}}$（pL）与等效自由球径 $D_{\text{eq, pancake}}$（µm）；
     - **G2 扁椭球（`H = 50 µm`，压扁的圆）** 体积 $V_{\text{oblate}}$（pL）与等效自由球径 $D_{\text{eq, oblate}}$（µm），明确列出 G1 − G2 几何模型差值；
     - 深度/润滑膜厚度敏感性 $H_{\text{eff}} \in \{45, 47, 48, 50, 52, 55\}\,\mu\text{m}$；
     - 与此前错误球体体积 $\frac{\pi}{6} D_{\text{proj}}^3$ 的偏差对比；
   - 特别检查 `50/20` 三曝光（`80 / 40 / 20 µs`）的观察区 $D_{\text{eq}}$ 漂移量（如 `59.4 / 60.7 / 58.8 µm`），在推导 `50/20` 曝光拖影斜率时**同时汇报原始斜率与经观察区微小尺寸漂移校正后的精确斜率 $\alpha_{\text{eff}}$**！
   - 导出 6 组观察区叠图（`overlays/obs_chip2_*.png`）。
3. **2026-12-08 `70/20` 真实连续射流／长丝序列的容错视觉与门控盲测**：
   - 在 `new_chip_70_paired_20261208_181806\generation` 全 3600 帧（全时程扫描 + 均匀抽样 `≥ 100` 帧）上评估 **默认 YOLO 链**、**Route 1 链**、**`SpecialCaseGate`** 与 **`FaultTolerantSupervisoryGate`**；
   - 统计：完整液滴假阳性提交帧率（检验是否 0 误提交）、未断长丝识别率、连续窗触发回锚与安全停机状态转换日志，并导出代表原图叠图（`overlays/gen_chip2_70_jetting_*.png`）。

---

### Phase 3：统一 `H = 50 µm` 扁饼口径下的全三片物理标定与严格多维盲测（彻底封死审评 `P0-1`）

**全部三片芯片（12-08 洁净片 2、12-04 洁净片、12-07 脉动片 1）统一采用 `H = 50 µm` 圆角扁饼等效球径 $D_{\text{eq}}$！**

1. **严格零泄漏的训练 / 留出 / 跨曝光 / 跨芯片四重测试矩阵**：
   - **主训练集（仅 2026-12-08 片 2）**：
     - 流量训练档：`30/20, 50/20, 60/20`（`80 µs`）；
     - 曝光斜率锚定（仅用于 `M4`）：先给 **严格跨曝光盲测版 `M4_80_40`**（仅用 `50_80` 与 `50_40` 锁定 $\alpha_{\text{eff}}$，**将 `50_20` 彻底留出做纯跨曝光盲测！**），再给 **三曝光锚定版 `M4_80_40_20`**（用 `50/20` 三曝光回归锁定 $\alpha_{\text{eff}}$，对比两者一致性！）；
   - **测试集 1 · 同片留出流量档**：2026-12-08 片 2 的 **`40/20`（`80 µs`）**（完全未参与任何训练与选参）；
   - **测试集 2 · 同片跨曝光盲测**：2026-12-08 片 2 的 **`50/20 @ 20 µs`**（对 `M0/M1/M2/M4_80_40` 完全留出）与 **`50/20 @ 40 µs`**（对 `M0/M1/M2` 完全留出）；
   - **测试集 3 · 独立洁净芯片跨片零微调盲测**：**2026-12-04 独立标定片 `50.51/20`**（用已封存观测投影径 `58.405 µm` 按 `H = 50 µm` 扁饼公式重算真值 **`56.44 µm`**，冻结调用片 2 参数零微调预测；同时定量诊断 12-08 与 12-04 实测通道跨度 `~435 µm vs 425.5 µm` 差异及可能刻蚀深度差 `±2–3 µm` 的影响！）；
   - **测试集 4 · 独立恶劣/脉动芯片压力测试（零微调）**：**2026-12-07 片 1 全 5 档（`30/40/50/60/70`）**：
     - 升级 12-07 片 1 观察区合并混合模型，将组分中心从错误的三维球 $n^{1/3} D_1$ **修正为精确扁饼体积守恒 $D_{\text{proj}}(n V_1, H=50)$**（并转化为扁饼等效球径 $D_{\text{eq}, 1}$！）；
     - 冻结调用片 2 参数，分别评估片 1 全中位数口径与生成区短峰主模口径的盲测误差，诚实展示“脉动/杂质芯片 vs 洁净芯片”的误差对比。
   - **额外对照**：在片 2 洁净 4 档（`30/40/50/60 @ 80 µs`）上补跑 4 折留一交叉验证（LOOCV），并同步汇报 Route 1 链与物理弯月面端帽量测的对照表。
2. **公平模型对照表（分别在 G1 圆角扁饼与 G2 扁椭球两套受限真值口径下完整评分，检验 `c_film < 1` 物理自洽性、与节距质量守恒的一致性，分别报告绝对误差 µm、相对误差 %、体积相对误差 % 与深度包络）**：
   - `M0_no_blur`（$\alpha=0, \Delta L_{\text{end}}=0$）
   - `M1_mean_velocity`（$\alpha=1.0, \Delta L_{\text{end}}=0$）
   - `M2_joint_blur_film`（$\Delta L_{\text{end}}=0$，联合拟 $\alpha, c_{\text{film}}$）
   - `M4_exposure_anchored_offset`（**主候选**：由曝光消融锁定 $\alpha_{\text{eff}}$，由 `80 µs` 训练档拟合 $c_{\text{film}}$ 与 $\Delta L_{\text{end}}$；区分 `M4_80_40` 严格留出 `20 µs` 与 `M4_80_40_20` 全三曝光）
   - 明确比较 G1（圆角扁饼）与 G2（扁椭球）下拟合出的 $c_{\text{film}}$（例如检验在 G1 下 $c_{\text{film}}$ 是否偏高贴近 `1.0`，而在 G2 或 $H_{\text{eff}} \approx 47\text{–}48\,\mu\text{m}$ 润滑膜修正下 $c_{\text{film}}$ 是否自然落回物理油膜区间 `0.80–0.93`）以及两者在跨流量/跨曝光/跨片盲测上的表现！
   - 另附**按实测通道宽 `W_meas` 敏感性对照**。

---

### Phase 4：出版级四联图、轻量标定档案、录制帧真图闭环演练与上位文档物理口径更正

1. **生成高清出版级 4 子图 `chip2_pancake_metrology_figure.png` 与 `.svg`**（含自动防文字碰撞检查）：
   - Panel (a)：`50/20` 三曝光（`80 / 40 / 20 µs`）扶正液滴对比条带 + $L_{\text{app}}$ vs $T_e$ 直线回归（并列展示默认 YOLO、Route 1 与物理端帽三条线，直观给出 $\alpha_{\text{eff}}$ 与 $\Delta L_{\text{end}}$）；
   - Panel (b)：`H = 50 µm` 受限几何对照曲线（自由球旧假设 vs G1 圆角扁饼 vs G2 扁椭球压扁圆，附油膜有效高度包络）+ 2026-12-08 四档观察区单分散直方图（CV `2–4.8%`）；
   - Panel (c)：`M0 / M1 / M2 / M4` 跨流量 × 跨曝光 × 跨芯片（片 2 训练/留出/跨曝光 + 12-04 独立洁净片 + 12-07 脉动压力片）1:1 预测-真值散点对照（含 `±1.0 / ±2.0 µm` 容差带）；
   - Panel (d)：2026-12-08 `70/20` 真实射流原图与门控零误提交汇总 + 跨档节距连续性滑移比交叉验证。
2. **输出轻量版本化标定档案 `calibrated_metrology_pancake_v2.json`**（几 KB，引用 `manifest.json` SHA-256，不内嵌逐帧哈希；含推荐模型参数、`observation_geometry = "confined_pancake_50um"`、`acceptance_status = "pending_architect_review"`、`physical_diameter_validated = false`）。
3. **升级版录制帧真图闭环演练（`recorded_live_readiness_drill_chip2/`）**：
   - 使用 2026-12-08 `50/20` 洁净生成区真图 + 候选 `calibrated_metrology_pancake_v2.json` 跑正常闭环（核验基准换算球径与同档扁饼真值 `~59.4 µm` 对齐度、遮挡保持、域外拒接、延迟分解与 `stop_verified=True`）；
   - 额外串联注入 2026-12-08 **`70/20` 真实连续射流帧**，验证 `LiveOrchestratorGateway` + `FaultTolerantSupervisoryGate` 在真实新片射流下 0 假尺寸污染并按规范执行“受控回锚核验 → 持续射流触发 `safe_stop_required`”完整动作序列！
4. **同步更正现行主用文档物理口径**（不修改历史过程归档文档）：
   - 更新 `docs/control_tier1_paper_and_experiment_plan_20261206.md` 中“观察区 `430 × 430 µm`（`74 倍` 截面积比）”与自由球表述，更正为“全片单层统一刻蚀高度 `50 µm`、观察区 `430 × 50 µm`（`8.6 倍` 截面积比 + 实测 `60–100 s` 冲洗滞后 + `H = 50 µm` 圆角扁饼等效球径换算）”，并标注 `2026-12-08` 事实更正记录；
   - 更新 `docs/INDEX.md` 登记本任务书。

---

### Phase 5：回归测试、封印清单与验收交付

- 新增 `tests/test_pancake_metrology_and_chip2_20261208.py`，全面覆盖：
  1. 精确圆角扁饼（G1）与扁椭球（G2）体积、等效球径与反解投影直径的边界连续性、单调性、$V_{\text{oblate}} < V_{\text{pancake}} < V_{\text{sphere}}$（$D_{\text{proj}} > H$ 时）及往返 `< 1e-9` 精度；
  2. 扁饼几何下二聚体投影比 $D_{\text{proj}}(2V_1, H)/D_{\text{proj},1} \in (2^{1/3}, 2^{1/2})$ 验证；
  3. `Tier1Metrology` 带 `endpoint_offset_um` 的计算、`M4_exposure_anchored_offset` 轻量标定档校验与 fail-closed 权限保护；
  4. `LiveOrchestratorGateway` 对接真实射流特征与新扁饼标定的端到端 mock 闭环测试；
- 运行定向测试与全库 `pytest`（`.venv\Scripts\python.exe`, `$env:QT_QPA_PLATFORM = 'offscreen'`），要求 **0 失败**；
- 产出完整 `manifest.json` SHA-256 封印清单，核验 `default.json` 哈希未变；
- **完成后暂不 `git push`**，向架构师汇报：
  1. 2026-12-08 六组洁净配对数据表（生成区 3 种长度 + 节距 + 观察区投影径/CV/扁饼等效球径 $D_{\text{eq}}$）；
  2. `50/20` 三曝光（`80/40/20 µs`）解耦得到的 $\alpha_{\text{eff}}$、$\Delta L_{\text{end}}$ 与物理端帽对比；
  3. `M0 / M1 / M2 / M4_80_40 / M4_80_40_20` 在片 2 训练、片 2 留出（`40/20`、`20 µs`）、12-04 独立洁净片与 12-07 脉动压力片上的完整误差对比表；
  4. `70/20` 真实射流门控测试与双演练（正常闭环 + 真实射流回锚/停机）摘要；
  5. 改动文件清单、`manifest.json` 与 `default.json` 哈希及完整 `pytest` 结果，等待架构师独立审图并决定是否正式签发 `physical_diameter_validated = True`！
