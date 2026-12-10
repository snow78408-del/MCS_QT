# 控制一区混合系统模型、递归可行性与有界误差

## 模型和代码对应

令 $T_s$ 为名义观测周期。实际窗口 $[s_k,e_k]$ 以单调时钟记录，判决在窗末可用后发生。事务、观测和派发之间允许存在间隔。$T_{dead}$ 指复启确认后允许下一次动作的最短恢复时间，$H_w$ 指预测窗数。

| 工作点 | $T_s$ | $T_{dead}$ | $H_w$ | 代码入口 |
| --- | ---: | ---: | ---: | --- |
| 当前离线及 v3_fixed 仿真默认 | 10 s | 20 s | 6 | `Tier1Settings()` |
| 离线 10 窗对照工作点 | 10 s | 30 s | 10 | `Tier1Settings(period_s=10., response_wait_s=30., horizon_windows=10)` |
| 真机 fast-live 默认 | 3 s | 12 s | 20 | `Tier1Settings.fast_live()` |

事务依次记录 `stop_started_s`、`stop_verified_s`、`params_verified_s`、`start_called_s`、`run_verified_s`，另记录调用派发时刻。五段耗时由 `chapter3_runtime.transaction_evidence` 生成。恢复零时刻使用最后一项运行核验时刻 $c_i$。保持原流量无需开启新事务。`--max-elapsed-s` 的原点是基线锚定窗末。运行器在每窗取得后按其起点检查截止条件，达到阈值便结束决策并验停。边界观测和验停各有实测耗时。

TS 编码每路为 $E(q)=10^4/\operatorname{round}(10^4/q)$。令 $\mathcal U_q$ 为冻结的当前片安全编码档集合。`FlowPair`、`request_encoding` 和 `run_tier1_campaign` 分别核验请求、编码、回读及固定水相和单步限幅。只接纳 $Q_1>Q_2$ 且 $Q_1-Q_2\ge0.2\,\mu\mathrm L/\mathrm{min}$ 的配对。运行器按当前流率预留完整下一窗用油，启动事务前预留最大事务时长用油。150 µL 为停机底线。

对锚点流率 $u_a$ 用 $x(u)=\ln[(Q_1/Q_2)/(Q_{1,a}/Q_{2,a})]$。稳态名义输出为 $\hat D_{ss}(u)=D_a+\hat g x(u)+\hat b$。历史归档由实际两相回读换算轴向曝光位移，先去拖影，再通过圆角截面和体积系数计算条件球径。逐片拟合该球径对 $\ln(Q_1/Q_2)$ 的斜率，跨片中位数和标准差进入先验，单位为 µm 每单位对数油水比。历史未验证尺度仍为 `provisional_blur_physics`。兼容入口可用锚点几何导数转换旧无量纲输入。起点锚点初始化 $D_a$ 与偏置协方差，第二独立锚点用一次联合更新并入。冷启动使用质量 0.5、斜率 −6 和较宽斜率先验。控制候选共用编码网格和本片独立安全支持，缺档不会扩张实机许可。

`RestartResidualModel` 实现

\[
r(a)=\mathbf1_{a\ge0}\left(A_1e^{-a/\tau_1}+A_2e^{-a/\tau_2}\right),\qquad
R(t)=\operatorname{clip}_{[-R_m,R_m]}\sum_i r(t-c_i).
\]

在被批准的窗口上，`window_mean` 对 $R$ 按事件时刻分段积分，采用八点 Gauss 积分。门控 $\gamma_k$ 由 `FaultTolerantSupervisoryGate` 给出。遮挡、壁线未居中、静止污点、低覆盖、经阈值确认的未断长丝及重启恢复期均置 $\gamma_k=0$。伸入不足或位置未决的疑似液丝帧剔除尺寸，窗能否更新仍由有效帧门槛决定。长丝处置依探索、恢复和稳态三种上下文运行。稳态持续失稳允许一次安全回锚核验，回锚失败或不具备可达安全回锚时停机。

MPC 每次枚举保持及一个编码首步，并对首步之后的流率保持到时域末尾。每窗中点预测为 $\hat D_{ss}(u)+(D_0-\hat D_{ss}(u))\exp[-(t-d)_+/\tau]+R(t)$。默认 $\tau=19\,\mathrm{s}$。$d$ 是名义事务用时与液体响应死区之和，保持分支为零。重启脉冲的起点仍为运行核验时刻。`_plan` 直接比较所有合法可达分支的下列代价。

\[
J(u)=w_{\rm tr}\operatorname{mean}_h[(\hat D_{k+h}(u)-D^*)^2]
+w_{\rm term}(\hat D_{ss}(u)-D^*)^2+\lambda_{\rm tx}\,\mathbf 1_{u\ne u_k}
+\lambda_{\rm oil}Q_1/Q_2+w_{\rm unc}[1,x(u)]P[1,x(u)]^\top .
\]

默认权重 $w_{\rm tr}=1,w_{\rm term}=2,w_{\rm unc}=0.04$。同价时先保持，再比较油水比。已在实测目标带内时保持。对稀疏臂，同号偏差未持续时保持，过渡期若稳态预测仍在带内也保持。标准 MPC 共用初始历史模型、联合估计和安全网格，关闭双段残差与事务代价，持久确认取一窗。

## Proposition 1 · 正常运行域内递归可行与非 Zeno

考虑时钟可信、余量足以完成下一周期、当前回读 $u_k\in\mathcal U_q$、管路仍处于已确认可用状态的正常运行域。$\mathcal U_q$ 是本片证据支持的有限有界集合。可行首步要求固定 $Q_2$、编码有效、相对当前步幅不超限、事务结束后才提交新状态。保持 $u_{\rm hold}=u_k$ 的步幅为零，流率和编码安全性由归纳假设成立，保持尾序列每步同样成立。因此计价时有限时域问题始终非空。若执行保持，下一状态的流率不变。若执行调泵，只在事务核验且回读仍为选定编码档后提交，下一状态也属于 $\mathcal U_q$。余量耗尽、持续失稳和事务失败由监督器或运行器退出，真实停泵状态由回执核验。递归可行结论适用于留在正常域内的动作。

令 $T_{dead}$ 为 `response_wait_s`。下一事务必须源于起点不早于 $c_i+T_{dead}$ 的可用窗。长丝回锚也经过此恢复门槛。单次事务起始与其核验完成之间非负，因此相邻已确认事务起始至少相隔 $T_{dead}$。长度 $T$ 的闭区间内 $N\le1+\lfloor T/T_{dead}\rfloor$。整个会话先取得锚点和首个控制窗口，首事务严格晚于时钟原点，因而对会话区间有 $N<1+T/T_{dead}$。$\lambda_{tx}>0$ 给出变更分支需要克服的严格成本，计数上界由时间门槛保证。

## Theorem 1 · 联合观察器输出 ISS 与实际闭环包络

令 $j$ 只索引门控批准的更新。$\theta=[b,g]^\top$，$\mathcal B=[-B,B]\times[g_-,g_+]$，初态为 $[0,g_0]^\top$。$P_0=\operatorname{diag}(\sigma_a^2,\sigma_g^2)$，其中第一项来自独立锚点，第二项来自跨片先验或冷启动。`JointAnchorObserver` 记下通过收敛门槛的跨档观测。每个原始窗口只进入一次更新，同一数据的锚点记录不作为额外的独立样本重复更新协方差。

fast-live 的 $y_j$ 是异步取得的窗内新鲜合格帧等效径中位数，每帧先汇总该帧的合格液滴。以 $\bar D_j$ 表示同一估计量口径下的理论时间窗均值。测量界 $\bar e_s$ 须覆盖 $|y_j-\bar D_j|$，其中包括时间采样、中位数和均值的统计差异，以及图像测量误差。同片估计量有界扰动的条件需单独验证。绝对物理计量与跨片偏差另按独立标定披露。

令 $x_j$ 为一阶响应的流量比对数窗均值。对每次确认事务的对数油水比阶跃 $\Delta x_i$，设窗端相对生效时刻 $c_i+d_l$ 的截断时间为 $a_i=(s_j-c_i-d_l)_+$、$z_i=(e_j-c_i-d_l)_+$，则其贡献为 $\Delta x_i[(z_i-a_i)+\tau(e^{-z_i/\tau}-e^{-a_i/\tau})]/(e_j-s_j)$。$h_j=[1,x_j]$。收敛度 $p_j=1-e^{-(m_j-c_{last}-d_l)_+/\tau}$ 用窗中点 $m_j$ 计算，无事务时为 1。$R_j=R_0+[c_{tr}(p_s-p_j)_+]^2$，默认 $p_s=0.88$。

\[
\begin{aligned}
P^-_j&=P_{j-1}+\operatorname{diag}(q_b,q_g),\
\widetilde K_j&=P^-_jh_j^\top/(h_jP^-_jh_j^\top+R_j),\
K_j&=\widetilde K_j\min(1,k_{\max}/(h_j\widetilde K_j)),\
\nu_j&=y_j-D_a-\bar R_j-h_j\hat\theta_{j-1},\\
\hat\theta_j&=\Pi_{\mathcal B}(\hat\theta_{j-1}+K_j\nu_j),\\
P_j&=(I-K_jh_j)P^-_j(I-K_jh_j)^\top+R_jK_jK_j^\top.
\end{aligned}
\]

最后在代码中对 $P_j$ 做浮点对称化。$\bar R_j$ 是窗均值重启残差。$K_j$ 按观测方向标量裁剪，保留两分量的协方差分配。偏置先验方差由独立起点锚定。过渡期方差放大降低模型尚未稳定时的增益，进入稳态区后恢复 $R_0$。

设真实参考参数 $\theta_j^*=[b_j^*,g^*]^\top\in\mathcal B$，$g^*$ 固定，$|b_j^*-b_{j-1}^*|\le d\Delta t_j$。非线性余项、感测、恢复误差和未建模动态合并为 $|\eta_j|\le\delta=\bar e_s+\bar e_m+\bar e_r+\bar e_d$。令 $E_j=|h_j(\theta_j^*-\hat\theta_j)|$，$k_j=h_jK_j$，$\rho_j=1-k_j$，$G=g_+-g_-$，以及 $\pi_j=h_j[\hat\theta_j-(\hat\theta_{j-1}+K_j\nu_j)]$。将 Joseph 更新前后的**参数**递推投影到 $h_j$，再对上一窗到当前窗的设计向量变化用三角不等式，可得

\[
E_j\le \rho_j[E_{j-1}+d\Delta t_j+G|x_j-x_{j-1}|]+k_j\delta+|\pi_j|.
\]

该式显式保留箱投影项。对稳态窗 $R_j=R_0$ 且 $h_jP^-_jh_j^\top\ge q_b$，所以 $\rho_j\le\rho=1-\min(k_{\max},q_b/(q_b+R_0))<1$。当 $\Delta t\le H$、相邻设计变化不超过 $v$、投影项不超过 $\bar\pi$ 时，取 $M=\delta+[\rho(dH+Gv)+\bar\pi]/(1-\rho)$ 可得 $E_j\le M+\rho^j(E_0-M)_+$。同档稳定段的 $v$ 趋于零。该收缩约束预测输出方向。两参数分别可辨识仍需要足够的跨档激励，失窗不计更新次数。

令经更新的窗口预测为 $\hat D_j=D_a+h_j\hat\theta_j+\bar R_j$。对实际闭环的真实窗口均值 $D_j$，去掉独立传感器噪声后，三角不等式给出

\[
|D_j-D^*|\le|\hat D_j-D^*|+E_j+\bar e_s+\bar e_d+\bar e_r.
\]

核验用上一式逐窗传播 $E$ 的上界，并保留实际预测偏差项。稳态预测落入参考容差且恢复残差趋零时，该项以参考容差限界。长时间壁线阻断或遮挡期间无批准更新，观测器收缩不随墙钟时间累积。相邻批准更新时间超过 $H$ 或扰动界缺失时，条件包络暂停适用。停止、域外拒接、低覆盖和遮挡均计入结果分母，另报告可用于保持、事务和稳态增益检查的各自分母。

## 自动数值核验

`tier1_theory.verify_transactions` 核对合法保持、时间界、次数界与稳态的观测方向收缩上界。`verify_joint_tracking` 从完整闭环轨迹复算向量递推，分别核验测量、恢复、动态、静态与漂移预算，记录适用窗口数和越界数。图 D 右侧使用共享五臂中的正式闭环轨迹。原标量应力测试继续单独覆盖标量对照推导。

2026-12-10 五份正式真机轨迹按 `Tier1Settings.fast_live()` 离线核验事务和已记录的收缩增益。PI 没有联合观测器更新，收缩检查不适用。真机缺少独立物理真值及逐窗扰动预算，`physical_diameter_validated=False`。逐笔停启后壁线恢复、缺窗、延迟及适用分母见 `E:/MCS_QT_Data/analysis/tier1_live_closeout_20261210_theory_audit/`。复现入口为 `tools/audit_tier1_live_theory_and_timing_20261211.py`。
