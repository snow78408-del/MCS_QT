# 最新人工留出后的论文与GitHub借鉴筛选

2026-11-07。只做来源核对与适配方案，不安装第三方仓库、不运行外部脚本，不改变
冻结模型、正式标定或实时控制。GitHub检查包括README与具体分类源码，论文采用作者、
期刊或会议原始来源；没有声称直接访问了Google Scholar检索结果。

## 当前问题决定优先级

第六份人工答案28图、49滴：保守细化TP44/FP1/FN5，长度MAE3.939px；高召回候选
TP49/FP4/FN0，长度MAE3.580px。高召回在90/20的R023无完整滴图有误报。
这些新答案只用于冻结评分，尚未训练；若以后用它们开发，需另留验收集。
当前新增研究应优先解决真假主体及稳定区域，已有ARX/NARX、移动窗扰动估计和局部
模型库均未在整体历史RMSE上超过现有观察器，不因工具更复杂而升级默认模型。

## 1. 检测与流态分类分开，但标签要适配当前视野

来源：[Auto-Fluidics](https://github.com/FinOrr/auto-fluidics)，
[实际规则分类源码](https://github.com/FinOrr/auto-fluidics/blob/main/bacha_vision/classification/regime_detector.py)。
仓库提供独立的检测、规则/学习流态分类层，值得借鉴职责拆分和时序质量输入。

源码有两项不能照搬：`num_particles < min_particles`默认返回`NO_FLOW`且置信1；
高长宽比或高CV会推为`JETTING`。本机没有检出可能是液丝、ROI外断滴或漏检，长塞状
液滴也不自动等于射流。应使用可由当前图像标注的“完整滴/连接主体/截断/不确定”状态；
dripping/jetting需要夹断过程证据，不能凭框长短命名。

建议：高召回候选后加完整性判别，结合两端载液和轴向连通证据，再测量端点。
以整时段/整流量留出比较，必须报告负样本误报、漏检和同对象端点误差。

## 2. 借鉴检测工程与歧义标记，保留本机体积口径

来源：[Droplet AInalysis](https://github.com/wenzel-lab/droplet_AInalysis)，
[DropletTracker](https://github.com/ottobonn/DropletTracker)。
前者的边缘对象排除、批量模型对照和逐对象导出适合离线评测；它以YOLO框为检测，
以椭圆面积和平均框轴球径估体积，不适合直接替换本机50×50通道中的塞状体积公式。
后者显式输出运动歧义，要求帧间位移相对滴间距足够小，适合作为跨帧资格设计参考。
它的最近邻跟踪不优于本机现有全局指派，应借鉴歧义语义而非整体替换。

建议：保持单一`plug_geometry`公式；在独立运动界存在时才做轨迹去重，否则统计
“候选出现”而不输出独立生成滴数。外部预训练权重必须以本机图像检验，不承诺迁移收益。

## 3. 把稳定边界距离纳入工作点评分

来源：[Versatility and stability optimization of flow-focusing droplet generators via
quality metric-driven design automation](https://pmc.ncbi.nlm.nih.gov/articles/PMC10694034/)。
论文对预测流态邻接变化定义边界，以流量空间到边界的距离作为稳定性评分，并对设计
进行实验验证。该评分是论文的工作点/几何指标，不等同本机逐滴CV或生成概率。

适配推论：满足同一目标直径的多个Q1/Q2点中，优先选择在已核对稳定区内部、
对扰动有余量的点，再做局部MPC。不能用现有固定Q2的一维扫描补出完整二维稳定边界。

## 4. 主动学习可达集合，而非只寻一个最优点

来源：[Active Learning for Level Set Estimation, IJCAI 2013](https://ijcai.org/proceedings/2013/202)。
论文使用GP与置信界选择下一次采样，区分未知函数在给定阈值上/下的集合。

适配推论：把尺寸带内且质量达标的集合分为“已有支持/已有反例/证据不足”，在边界
未知且预计信息量高的位置安排后续实验。这与用户需要整个范围相符，且不同于只追踪
EI最优点。定义约束时需区分算法检出覆盖与物理生成概率。论文保证依赖其假设，不能
作为本机物理安全或范围认证；真实采样还受既有硬流量、用液和停止流程约束。

## 5. 对有噪声的目标与质量约束建模

来源：[BoTorch仓库](https://github.com/meta-pytorch/botorch)，
[官方qLogNEI约束闭环示例](https://botorch.org/docs/tutorials/closed_loop_botorch_only)，
[约束定义](https://botorch.org/docs/constraints)。
现有实验类以EI乘质量可行性近似概率；下一层候选是显式考虑目标和约束观测噪声的
qLogNEI，并比较重复观测对不确定性的影响。单台装置先采用q=1，不并行执行流量点。

建议：尺寸误差、CV、连续完整滴质量分别建模，继续使用原硬流量约束和独立成功门槛。
比较有限预算内确认成功率、窗口数与用液；预算耗尽不写成物理不可达。该方法的噪声
处理不能修正相位误认、几何偏差或独立标尺缺失。

## 6. 分离慢漂移和快速泵致波动

来源：[Li等, Lab on a Chip 2014, DOI 10.1039/c3lc51176f，作者PDF](https://sauretlab.umd.edu/publications/2014_Li_LabChip_SyringePumps_FlowRateFluctuations_AllAqueous.pdf)，
[Image-based closed-loop feedback for highly mono-dispersed microdroplet production](https://pmc.ncbi.nlm.nih.gov/articles/PMC5585215/)。
前者在全水相体系中证实步进驱动可引起流量波动；后者比较泵送及图像闭环方案。
这支持把泵脉动列为候选原因，不能直接诊断本机所有波动均由泵产生，也不能移植
压力泵系统的精度与速度。

建议：使用准确帧时间，在固定输入段分析尺寸及界面信号频谱；不同帧率段分开，
不要把非均匀采样直接作普通FFT。先检查混叠与测量周期再归因。慢漂移由MPC处理；
高于有效控制带宽的波动需另评泵、管路或传感条件，不能用更频繁下指令保证消除。

## 建议顺序

先做完整性判别与既有高召回候选的误报分析；再原型化主动范围学习与噪声约束BO；
同步做固定输入时域/频谱诊断。稳定边界与控制带宽的最终结论仍需补齐实测数据。
这些是本次筛选出的新增方案，不表示已经实现或验证提高精度。
