# backend/pid_control

本目录用于 PID 反馈部分。

## 预测加反馈实验

`HistoricalPredictionFeedbackController` 使用历史模型的绝对目标工作点作为缓慢接近的
预测建议，再根据当前在线尺寸误差作有界PI修正。绝对工作点按目标缓存，避免重复把
前馈当累计增量；当前模型残差增大时预测权重单调降低。反馈方向仍来自历史局部梯度，
不是新辨识的物理响应，错误方向和测量偏差仍需实机检验。

`tools/run_live_historical_mpc_trial.py --controller prediction-feedback` 选择该实验模式，
默认仍为原MPC。模型凸包、比例、单步、等待、新周期、用液和原停机事务继续生效，
不绕开50/20处的历史支持域限制。分量、残差和预测权重写入提案证据；投影饱和时不
累计积分。沿用`propose_input()`的副本计算，事务失败或停止时不提交控制状态。
该模式不获得正式MPC资格，实机是否改善目标误差单独报告。

2026-11-09实机调节审计后：目标反解残差超过控制死区时禁用该次预测前馈；
前馈方向与反馈冲突时也禁用前馈。约束分配完成后再检查非线性模型输出方向，
模型预计增大目标误差的动作保持，不靠扩大步长或越出支持域解决。
运行器使用六周期综合中心与CV作输入，与前后对比口径一致，不取末尾单周期作中心。

`observe_settled_response()`只接收已回读事务前后各六个连续完整周期；
严格排除事务和重启等待期。用新工作点的实测长度更新绝对预测锚点，清除旧目标反解
和积分，但不修改历史增益或tau/delay。一条两路混合输入只有秩一；变化小于工程
分辨尺度时保留原始结果、标记响应未分辨，不据此改变增益符号。
`settled_response.py`记录工程分辨尺度，不把100Hz重复帧数当独立液滴样本或置信区间。

## 受限历史模型 MPC 实验

### 按实测响应搜索

`MeasuredResponseSearchController`（实验入口`--controller measured-search`）把历史模型
仅用于输入凸包限制，不使用其梯度符号。未知方向时一次只改变一路，单次仍≤1μL/min；
每次必须完成原事务和新的稳态观察。弱响应连续累积到更大的工作点间距，单路请求
总辨识行程约4μL/min；到限后尝试另一路，无可行路径则停止。实际量化偏差另记录。

累计只沿连续、同向、同一路的实际回读路径进行；反向、混合动作、输入重置或明显
基线偏移断开累计。已分辨的响应形成局部割线。两段时间不重叠、符号一致且工程
增益区间有交集时，才使用实测局部增益作半幅误差修正，仍限制于已观测的该路区间
和另一相近流量上下文。工程区间不是统计置信区间，也不授予正式控制资格。

探索、实测反馈和保持分别标为`MEASURED_EXPLORATION`、`MEASURED_FEEDBACK`和
`MEASURED_SEARCH_HOLD`。`--max-search-moves 1..6`只限定事务次数，默认块期限仍420秒；
实测搜索可显式设置`--max-block-seconds`到1200秒，基线仍300秒未合格即停，
其他控制模式保持原420秒上限。延长请求必须通过原累计耗液及可用量预算；
不足以观察下一次响应时不下发动作。默认仍为原历史MPC入口。
原图、未分辨和反方向观测都保留，不按理论一致性筛除。

`HistoricalCommissioningMPCController` 是明确授权的实验入口，和正式
`DiameterMPCController` 分开。它接收真实 `HistoricalResponseAdapter`、
本次在线稳态建立的 `MeasurementAnchor`，以及实验编号和模型来源；
不得使用旧单帧锚点冒充本次基线。历史 tau/delay 只作为预测先验记录，
不是实测响应时延。正式 MPC 的 schema-v3 资格检查保持原样。

实验控制器的整条预测计划受历史输入凸包、`Q1>=2Q2`、`Q1<=100`、
`Q2<=25`、总流量限制及各路单步不超过 `1μL/min` 约束；边界内无
有益局部动作时允许保持，不能为演示控制而强迫调泵。

调用 `candidate, command = controller.propose_input(pid_input)` 后，只有
泵双通道事务成功回读且运行生命周期仍有效，调用方才以 candidate 替换
controller。停止、暂停或失败应丢弃 candidate。该类不连接设备，也不安排
控制时钟；新源样本、响应等待、测量质量、实验期限、用液及安全停机仍由
在线运行器负责。`evidence` 始终标明 `formal_mpc_qualified=False` 和
`delay_is_measured_device_response=False`；实验表现及晋升须另存真实证据，
不能因调用此类而生成正式合格标志。

2026-11-07：新增显式离线的提交输入历史核、分通道延迟响应和输出扰动移动窗估计；
局部模型/估计器的历史比较未胜出，生产MPC不变。
详见[离线工作总表](../../docs/offline_completion_20261107.md)。

2026-11-07：新增按日期嵌套验证的ARX/NARX离线比较，
见[精度研究入口](../../docs/precision_upgrade_lab_20261107.md)。
四种候选均未超过现有观察器，保留当前MPC，不用历史像素模型覆盖正式标定。

2026-11-07：MPC增加CV感知偏差更新、分通道保守延迟、可行移位计划初始化和
非线性线性化误差检查。数值改进与配对合成回放见[尺寸MPC](../../docs/diameter_mpc.md)，
不覆盖正式标定、不将实验观测尺寸范围当作闭环控制资格。

## 当前控制链路

- 当前仅保留“液滴平均直径”这一条反馈链路。

## 输入

- 目标平均直径
- 当前平均直径
- 当前泵状态

## 输出

- 两个泵的目标流速：`Q1`、`Q2`

## 控制约束

- 单胞率仅识别和显示，不参与控制。
- 当样本不足时，应冻结控制输出。
- 当任一关键流速小于等于 0 时，应触发停机逻辑。
- 当前实验包络固定为 Q1 `20–200 uL/min`、Q2 `5–25 uL/min`，PID 与 BO 使用同一边界。
- 1200 波特率泵的实时闭环周期下限为 `7500 ms`。
# PID Control

`pid_control` owns all feedback-control math. The orchestrator passes a
`PIDInput` and receives a `PIDCommand`; it does not calculate PID gains or
feedforward compensation itself.

Supported modes:

- `MPC`: qualified FOPDT diameter model, locally linear constrained optimization
  of both pump flows and a scalar output-disturbance observer. See
  [diameter MPC](../../docs/diameter_mpc.md) for selection, limits and validation.
- `CLASSIC_PID`: fixed base `kp/ki/kd`.
- `ADAPTIVE_PID`: bounded, interval-based `kp/ki/kd` adaptation.
- `ADAPTIVE_PID_WITH_FEEDFORWARD`: legacy combined selection, retained for old
  callers. Explicit `disturbance_feedforward_enabled` overrides that selection
  without changing the feedback mode; `target_feedforward_enabled` is separate.

Production defaults both feedforward switches to false. A validated generation
calibration still selects fixed PI (Kd=0); enabling target feedforward does not
enable the old heuristic adaptation. The target compensator inverts the local
log-diameter model along the existing Q1/Q2 allocation direction. It computes an
absolute correction relative to the saved operating-point bias, so identical
targets do not accumulate repeated flow increments. The requested target must
be reachable inside the calibrated/local pump ranges, phase gap and total-flow
limit; otherwise target feedforward is zero and bounded PI remains available.
PI and both feedforward terms share the original saturation, step limits,
anti-windup and speculative transaction commit path. Component outputs are
requested corrections; the final pump command may be limited.

The legacy disturbance gain has incompatible units with calibrated log-diameter
control and remains blocked in that path, even when the independent switch is
selected. A plant/target calibration does not authorize disturbance feedforward.
Existing calibration, causal lead, freshness and confidence gates remain in
place for the legacy compatible-unit path.

Safety behavior is internal to this package:

- invalid vision or pump communication freezes feedback,
- repeated `frame_id` is rejected,
- integral/output/feedforward are bounded,
- output rate changes are limited,
- optional `PIDInput.integration_dt` limits integration without changing the
  actual derivative time base; orchestration commits speculative PID state only
  after a successful pump transaction,
- feedforward falls back to zero when the model is stale, invalid, or low
  confidence.
- BO hands its confirmed Q1/Q2 point to `set_operating_point()`, which resets
  controller history before using that point as the PID bias.
- PID and feedforward are summed inside this package and pass through one
  actuator allocator. Saturation is reported and integral windup is prevented.
- A validated model-supplied local inverse may provide bounded low-weight
  feedforward. Static-gain feedforward still requires a measured physical pump
  response delay and a causal signal whose lead exceeds that delay plus margin.

Generation-zone plant calibration now writes schema-v3 records. Visible
channel width and out-of-plane depth are independent. Full combined-step
curves are robustly fitted to a shared FOPDT model, followed by separate
validation steps. Old schema-v1/v2 records remain loadable for audit but do not
authorize the real-time PI loop.

Calibration observation horizons are persisted with experiment settings:
`minimum_response_wait_s=30`, `low_response_wait_s=60`, and
`stability_duration_s=3`. These are operator-adjustable starting values, not
identified pump constants. A confirmed onset permits response completion before
the 30-second horizon, using a full stable window after both onset and transaction
completion. Baseline waiting has an independent optional `baseline_wait_s`
(finite, nonnegative); omitted values retain `minimum_response_wait_s` for
backward compatibility. Zero removes only the fixed wait, preserving stable
sample gates. The low-response horizon and
stable window run concurrently. Orchestration requires valid droplet counts
and elapsed capture time before classifying a stable response; full transient
curves remain available for fitting. The default is now 8 trials (6 modeling
steps plus 2 held-out validation steps), with one modeling repetition. Saved
settings remain respected; the dialog offers an explicit single-pass preset.
Validation thresholds are unchanged. Repeatability studies require additional
repetitions; fewer trials do not establish equivalent identification precision.

Identification now compares changes relative to each trial's own baseline in
linear and log space. Between-trial baseline offsets are not actuator gain;
unobserved drift during a trial is not corrected by this method. FOPDT fitting
uses a mean of per-trial median normalized errors, giving each curve equal weight.
Held-out validation does not set the baseline operating point or flow envelope.

Only explicit legacy linear mode ends identification before validation when
all combined trials lack a detected response. Default nonlinear mode completes
the planned trials first. Failed/cancelled experiments archive
completed measurements and the partial trial after safety cleanup in a non-loadable
`incomplete_*.measurements.json`. Successful audits include `diagnostics` with
response counts, repeated-direction changes, baseline spans and per-validation
predicted/observed changes, MAE and NRMSE. No trials are discarded and authorization
thresholds remain unchanged. A separate non-authorizing MPC dataset is also saved.

## Validated delivery

Default identification is `quadratic_response`: fit five scaled flow terms
(Q1, Q2, Q1 squared, Q1*Q2, Q2 squared) to per-trial diameter changes, using
feature differences between verified baseline and step flows. All training
trials participate, including observations below the per-droplet onset threshold.
Held-out validation never changes coefficients, dynamics, operating point or bounds.
Dynamic curves fit a shared first-order lag and delay; this is a local empirical
model, not a claim of a universal physical law. Local derivatives yield PI
allocation and tuning; curvature restricts the deployment range.
Rank deficiency, uncertain/zero local slopes or poor held-out prediction prevent
PI authorization but preserve a separate MPC building dataset and fitted surface
when available. Raw curves remain suitable for evaluating other black-box models.
The explicit `legacy_local_linear` mode retains the previous API behavior.

`maximum_attempts` defaults to 1; legacy values (1–5) remain readable, but the
orchestrator always executes a single round. `require_mpc_validation` defaults
to false. Desktop calibration requires PI qualification; explicit API callers
may require MPC qualification too, without automatic retries.
`accepted`/`require_accepted()` distinguish an internal
candidate from success; export rejects unaccepted candidates before writing files.

Accepted export writes the loadable JSON and `.measurements.json`, plus
`.mpc-training.json` regardless of current MPC qualification. The package records
`validated_for_mpc` without authorizing deployment. Training and held-out validation trials
remain separate with flows, times, observations, conditions and units. Readback
flows are device parameters, not independent physical measurements. This dataset
supports subsequent MPC training. The separate online MPC controller requires
the formal schema-v3 record with independent MPC qualification; a dataset alone
does not authorize its use.
Formal JSON is written last. Failures retain non-loadable diagnostic measurements;
they do not automatically restart or become a deployable PID calibration.
# 历史候选模型适配

`historical_adapter.py`提供历史对数长度模型的条件尺寸预测、目标逆换算、
局部直径灵敏度及只读工作点建议。按训练输入几何限制外推，保持域/单位声明；
不创建正式控制资格。见[适配与已有记录验证](../../docs/historical_model_adapter_20261108.md)。
