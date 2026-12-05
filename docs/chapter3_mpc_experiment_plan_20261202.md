# 第三章对比试验具体方案（PI / 固定 MPC / 自适应 MPC）

2026 年 12 月 2 日 · 精简可执行版（供离线代码实现与后续实机直接执行）

> **一句话目标**：在同一片芯片、同一份冻结的本片模型、同一套视觉识别和同一台注射泵约束下，公平对比 **PI、固定 MPC、自适应 MPC**（离线仿真额外附 1 组 **普通在线 MPC** 拆解防抖机制），验证谁更能稳定达标、动泵重启最少且更省油。

---

## 一、对比组定义

| 组别 | 名称 | 控制逻辑 | 实机 | 离线仿真 |
| :--- | :--- | :--- | :---: | :---: |
| **1** | **PI** | 不用预测模型，按本片局部增益与延迟做标准 PI 整定（有死区 `±ε`、抗积分饱和、单步限幅、泵编码量化），只看当前直径误差调泵 | 必测 | 必测 |
| **2** | **固定 MPC** | 用同一份冻结的本片模型反解并受限步进到目标名义流量，**关闭在线残差／模型修正**（调过去后不再改模型） | 必测 | 必测 |
| **3** | **自适应 MPC（主力）** | 先用本片模型到位，调完泵先等液路延迟；稳住后持续看图——偶然抖动、遮挡或长丝**忍住不动泵**，只有连续有效窗确认真的超带、且超出测量不确定度与切换代价时，才更新模型残差并补调一次泵 | 必测 | 必测 |
| **4** | **普通在线 MPC（补充）** | 与第 3 组一样会在线修正残差，但**关闭持续多窗确认、共形不确定度死区与停启切换代价**（稍微波动就重调），用于量化“防抖／少动泵”本身的收益 | 不必测 | 必测 |

### 所有组必须统一的条件（防止对比不公平）

1. **同一输入与约束**：同一 `10 s` 周期、同一泵编码、同一单步最大流量变化、同一常用低耗油工作区（例如固定 `Q2 = 20 µL/min`，`Q1 ∈ [30, 80]`；`100、110 µL/min` 属扩展工况）。
2. **严格流量差红线**：请求（requested）、编码（encoded）、回读（readback）三处均必须满足 `Q1 > Q2` 且 `Q1 - Q2 ≥ 0.2 µL/min`（见 [AGENTS.md](../AGENTS.md)）。
3. **同一视觉保护**：所有组在无效窗（覆盖率 < 90%）、遮挡、未断长丝告警或未决窗口上统一保持当前流量，不允许某组吃脏帧而另一组拒识。
4. **同一停泵验收**：统一经 [backend/campaign/](../backend/campaign/README.md) 托管耗液监控与结束验停（`stop_verified = True`）。

---

## 二、打分标准（严格按 `AGENTS.md` 三项优先级）

所有失败、超时、缺测和中断都保留在分母中，不事后放宽容差：

1. **第 1 优先级（硬门槛）— 主动到达并保持**：
   - 起点经 6 窗复核确认在目标带外（`|D_base - D*| > ε`），且至少有 1 次已确认有效调泵；
   - 在 `300 s` 内调进目标带 `[D* - ε, D* + ε]`，并连续稳住 **6 个有效 `10 s` 窗（60 s，每窗覆盖 ≥ 90%、同流量回读）**。
2. **第 2 优先级（同等达标的核心比拼）— 确认停泵重启次数**：
   - 都达标时，比较总 `confirmed_restarts`（`nominal_step + feedback_correction`，不含臂间复位），越少越好；持平再比额外反馈纠偏次数 `feedback_correction`。
3. **第 3 优先级（前两项相当时）— 油水比与耗油量**：
   - 比较最终 `Q1/Q2`（胜负门槛 `ΔR > 0.10`）；无论是否平局，均单独报告最终实际 `Q1` 与全过程累计耗油量（µL）。
4. **辅助记录**：
   - 确认保持总耗时 `time_to_confirmed_hold_s`（有意义差异门槛 `20 s`）、保持段 6 窗 RMSE / MAE、单滴 CV（单独报告）；
   - 视觉异常／遮挡／长丝窗内的**误触发调泵次数**；
   - 单次停启的五阶段事务耗时拆解（停泵→验停→写参回读→启动→验运）与等待时间。

---

## 三、交给 Codex 执行的 4 项具体开发与离线实验任务

> **运行规范**：全程使用项目虚拟环境 `.venv/Scripts/python.exe`；**零硬件操作**（不连相机、串口或泵）；不修改桌面默认前端入口和生产控制器资格；所有输出写入用户数据目录新建目录，拒绝覆盖已有结果。

### 任务 1：在 `backend/campaign/runners.py` 新增多臂顺序执行器

- **文件**：[backend/campaign/runners.py](../backend/campaign/runners.py)（并在 [backend/campaign/__init__.py](../backend/campaign/__init__.py) 导出）
- **函数**：`run_multi_arm_closed_loop(gateway, protocol, arms, *, order=None, time_threshold_s=20.0, ratio_threshold=0.10)`
- **要求**：
  - 复用现有 `_run_single_closed_loop_arm`、`check_baseline_ready`、`compare_paired_win_ratio` 与 `try/finally gateway.verify_stop()` 逻辑，不破坏现有 `run_paired_closed_loop`；
  - 支持任意 `N ≥ 2` 组按指定 `order`（例如 `("pi", "fixed_mpc", "adaptive_mpc")`）依次执行，每组切换前自动复位到 `protocol.baseline_flow` 并核验 6 窗基线稳态与跨臂漂移（超过 `protocol.max_baseline_drift_um` 时记为不可比）；
  - 输出结构包含：`completed`、`stop_verified`、`comparable`、`execution_order`、`arms`（每组完整结果、五阶段事务耗时与累计耗油量）、`reset_transactions`、`pairwise_win_ratio`（两两分层胜负表）及 `stop`。

### 任务 2：新建第三章 4 臂控制器适配器

- **文件**：`backend/campaign/chapter3_controllers.py`
- **接口**：4 个类全部实现 [CampaignController](../backend/campaign/protocols.py#L28-L41) 协议（`name`、`reset(context)`、`propose(observation, history, transactions) -> ControllerAction`），统一输入同一份本片标定节点、泵编码网格、最大单步与容差：
  1. `CalibratedPIController`：复用 [diameter_pid.py](../backend/pid_control/diameter_pid.py) 核心思想，由同片辨识的局部灵敏度与延迟自动整定公平 PI 参数（带目标死区 `±ε`、抗饱和、单步限幅、离散网格／泵编码量化，避免无意义微小停启，绝不做弱化基线）；
  2. `FixedModelMPCController`：复用本片冻结物理趋势模型（[decoupled_quality_mpc.py](../backend/pid_control/model_library/decoupled_quality_mpc.py)）反解并有界步进到目标名义工作点，到达名义点后关闭在线模型／残差更新；
  3. `StandardOnlineMPCController`：开启每窗在线残差／偏移更新并按周期重规划，但关闭持续多窗确认、共形不确定度死区与停启切换代价（`enable_event_trigger=False`, `persistent_error_windows=1`）；
  4. `AdaptiveSparseMPCController`：直接封装或配置 [DecoupledQualityMPCController](../backend/campaign/decoupled_controller.py#L68-L424)（`enable_event_trigger=True`，带延迟等待 `settle_windows_after_move`、持续超带确认、共形不确定度死区、停启切换代价与长丝／遮挡静默保持）。

### 任务 3：编写并运行第三章离线 4 臂对比基准脚本

- **文件**：`tools/benchmark_chapter3_local_mpc.py`
- **真实数据来源**：读取 `E:/MCS_QT_Data/analysis/quality_calibration_20261128_v1/cohort.json` 中具备足够稳态节点的真实归档芯片曲线作为被控对象稳态骨架（按片保留原始编号，不篡改原文件），并接入独立的一阶延迟＋纯滞后动态（如 `delay = 12–20 s`, `tau = 15–30 s`）、五阶段停启事务耗时与泵编码量化。
- **4 类必测情景**（覆盖升径与降径目标，固定随机种子可复现）：
  1. **常规到达 + 模型轻度失配**：注入 `±5% / ±10%` 模型增益或档间误差，验证 **PI vs 固定 MPC vs 自适应 MPC** 的达标率与停启数；
  2. **缓慢时间漂移**：到达稳定后注入缓慢持续漂移（如累计 `+1.8 至 +2.5 µm`），检验 **固定 MPC 掉带** vs **自适应 MPC 单次纠偏拉回**；
  3. **视觉噪声毛刺 + 短时遮挡／长丝突发**：注入 2 窗高 CV 低有效滴数噪声、2–3 窗长丝告警或低覆盖遮挡，检验 **普通在线 MPC 误触发停启** vs **自适应 MPC 零误触发**；
  4. **多芯片顺序轮换对照**：在多片归档芯片曲线上以不同排列顺序跑 `run_multi_arm_closed_loop`，汇总逐片与总体成绩、两两分层 Win Ratio 及耗油量。
- **输出目录**：写入新建目录（如 `E:/MCS_QT_Data/analysis/chapter3_local_mpc_20261203/`，若目录已存在则报错退出不覆盖），落盘：
  - `protocol.json`（固定配置、种子、输入队列与源码 SHA256，显式标记 `offline_simulation=True, hardware_operations=0`）；
  - `summary.json`、`per_scenario.csv`、`trajectories.ndjson`、`report.md`（简洁中英文汇总表，如实保留失败与退步情景）。

### 任务 4：一键出图与自动化测试验收

- **绘图脚本**：`tools/render_chapter3_mpc_figure.py`
  - 读取任务 3 输出目录，生成 Fig. 3 离线预演图（PNG + SVG + PDF），包含 4 个子图：
    - `a`：典型场景下 4 组控制器的液滴直径时序对比（标出目标带、漂移／遮挡区与每次确认停启竖线）；
    - `b`：各组控制器的工作点跳变轨迹叠画在本片稳态曲线与容差带上；
    - `c`：全部情景的达标率、确认停启次数、累计耗油量与确认保持用时汇总对比；
    - `d`：视觉噪声／遮挡／长丝干扰情景下的误触发停启数与带内保持比例对比。
- **回归测试**：`tests/test_chapter3_local_mpc.py`
  - 覆盖 `run_multi_arm_closed_loop`（3 臂轮换、臂间复位、漂移熔断、强制验停）；
  - 覆盖 4 个控制器适配器（均严守 `Q1 - Q2 ≥ 0.2`、无效／遮挡窗静默保持、零硬件调用）；
  - 覆盖基准脚本端到端确定性复现与拒绝覆盖检查。
- **提交前测试命令**（必须用 `.venv`）：
  ```powershell
  $env:QT_QPA_PLATFORM = 'offscreen'
  .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider `
    tests/test_chapter3_local_mpc.py tests/test_campaign_kernel.py tests/test_sjr1_upgrades.py
  ```

---

## 四、后续上真机执行清单（极简 3 步）

离线对比跑通并冻结参数后，上真机只跑 **3 组（PI / 固定 MPC / 自适应 MPC）**：

1. **上机前 3 项核对**：
   - 确认当前芯片视野、内壁尺度与视觉识别正常；
   - 测出本片稳态档位并锁住模型，核对本片可调跨度足够宽（满足 `check_span_feasibility`），且选定起点确实在目标容差带之外；
   - 检查注射器余量（单目标 3 臂连跑约需 `20–25 min`，油相约 `1.2–1.5 mL`、水相约 `0.5–0.6 mL` + 各 `0.15 mL` 余量），确保**一管液内连跑完、中途不补液**。
2. **同片轮流跑 3 组，换片轮换顺序**：
   - 每跑完 1 组调回共同起点流量（如 `50/20`），连续 6 个 `10 s` 窗稳住且漂移未超限再跑下一组；
   - 芯片顺序轮换：片 1 `PI → 固定 → 自适应`、片 2 `固定 → 自适应 → PI`、片 3 `自适应 → PI → 固定`（先跑 3 片看实机效果；条件允许补齐 6 片全部 6 种排列用于正式统计）。
3. **落盘与审计**：
   - 每轮通过 `write_campaign_bundle` 不可变落盘，并用 [validate_sjr1_lab_session.py](../tools/validate_sjr1_lab_session.py) 核验原图索引、流量差红线与停泵记录。
