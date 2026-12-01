# 视觉、预测和辅助标注的跨领域离线验证

2026-10-25：三项工具已实现并用本地历史数据实跑。它们不连接相机或泵，不修改生产识别、控制器、标定授权或实验计划。
这些结果是开发比较，不是新独立实验验收；人工复核尚未完成，不自动训练或替换原学习模型。

## 1. DINOv2 难例筛选和视野差异

`prepare_research_inputs.py` 在每段已有记录约30/150/270秒固定取样，保存原图哈希、实验组、几何排除原因和参考图。
最早日期的两个实验组作为探索性特征参考，其余作为候选；参考与候选不得共享实验组或相同图像哈希。
参考不是人工确认的正常标签，原有几何排除信息不能因为新模型输出而解除。

`research_visual.py` 使用 DINOv2-small 的全局特征进行余弦距离多样性选样，另将原规则在四个平滑尺度下的候选数分歧作为固定权重提示。
这不是规则真实错误率，也没有读取人工端点来挑出“好成绩”。重复原图不会占据多个人工复核名额。

局部patch特征在参考图中建立最多256项的最远点记忆库，输出最近邻余弦距离热图和P95。
此实现借鉴PatchCore的特征记忆思想，**不是原版PatchCore实现或其基准复现**。
图像完整缩放至224×224而不中心裁剪；热图统一使用0–2距离尺度，不逐图拉伸。细管壁在此分辨率下可能丢失，热图只用于复核提示。
同时运行已有冻结管壁参考诊断，明确显示其不确定结果；不会自动重定参考、冻结控制或停泵。

实跑174张原图，其中12张参考、162张候选，选出24张优先复核。输出 `visual/review.html` 可人工填写类别并导出JSON。
缺少人工正常/异常标签，因此暂不报告缺壁检出率、误报率或标注效率提升。

## 2. 动态预测对比

`research_forecast.py` 比较保持值、事前趋势、一阶、FIR、ARX、低阶NARX和Chronos-2。
一阶/FIR复用既有实现。ARX/NARX为透明的NumPy岭回归小基线，未引入完整SysIdentPy依赖；固定正则0.01，不在验证块选参数。
模型特征是前两步相对对数滴长与Q2对数变化；NARX另加状态×输入、输入×绝对输入两项。当前仅支持Q1不变的孤立Q2变化。

- 仅使用验证日期之前的合格实验块训练；训练与验证按整块隔离。Chronos-2使用预训练权重零样本推理，不混入其他验证块作联合预测。
- 递归ARX/NARX只能读取前段和已知输入，不进行读取后段真实值的一步预测。缺最后两箱时记录失败，不补值。
- Chronos只接收前段滴长和已知流量计划；未来测量不作为协变量。流量计划不是实际芯片流量测量。
- 输入保持30个10秒箱（中心5…295秒），缺失仍为null。沿用历史分析的前末60秒至少4箱和后段覆盖门槛，不宣称符合新现场检查点的5/6要求。
- 每块先写预测文件和哈希，再评分；这是本次离线过程顺序，不能证明历史采集前已经预测。
- 所有模型共同使用观测起点零时刻作为切换代理，不重建未知命令生效时间，不做停启因果扣除。与旧卷积工具使用回读偏移时会有小差异。
- 所有成功模型在共同有效箱评分，失败模型单列；不通过删掉模型失败记录制造收益。

首轮同为1Hz原图采样的历史比较：

|模型|F1 RMSE（条带px）|F2 RMSE（条带px）|
|---|---:|---:|
|保持|3.199|5.198|
|趋势|2.388|20.795|
|一阶|2.107|1.379|
|FIR|1.823|1.300|
|ARX|1.307|2.164|
|NARX|1.327|2.142|
|Chronos-2|1.249|3.131|

另单独比较历史1Hz训练／当前5Hz主采样评分（各方法共享同一评分数据，不能把两表混合）：

|模型|F1 RMSE（条带px）|F2 RMSE（条带px）|
|---|---:|---:|
|保持|3.975|3.576|
|趋势|2.007|2.150|
|一阶|1.437|1.879|
|FIR|1.105|1.644|
|ARX|1.111|1.505|
|NARX|1.105|1.519|
|Chronos-2|2.733|1.192|

只有两个合格历史正向验证块，且几何仍有既有不确定性。模型排名依赖实验块与采样口径，不能宣布某模型整体领先。
没有新增独立反向、连续频繁调流或实机闭环证据。更复杂的预测器也不能补齐这些证据。

## 3. SAM 2辅助标注

`research_sam.py` 使用 SAM 2.1 Hiera-tiny，支持1–32帧同组短片、前景/背景点、范围框、多对象和视频传播。
只从本地模型加载，不默默下载。逐帧记录原图、掩膜哈希、提示来源和未复核状态。

第一轮使用三个日期各一张已有训练图，以及一个6帧实测短片。静态图提示来自历史粗端点中心；短片提示来自原规则候选。
均明确标为推导提示，**不能冒充本轮人工点击或人工确认**。保留单点和单点加框两种对照，框亦由同一粗边界推导。
单点试跑在部分弱对比画面中分出了整条通道，说明零样本分割不能直接成为精确液滴真值。
范围框试验属于开发诊断；用同一粗端点提供框再比较端点误差不能作为独立精度验证。
实跑保留18项候选（3张静态图和6帧短片，分别运行两种提示）。两张单点误分整条通道的图在加入范围框后能限制到局部对象；
三个静态样本的粗端点平均差由9.81/333.49/337.57变为7.64/5.15/3.92传感器轴向像素。
这些数值使用了提示来源，只是开发诊断，不能当作独立分割精度或新标注真值。

复核时分别检查横向贴壁与轴向弯月面。上下轮廓贴近管壁可作为几何一致性线索，但整条通道误分也可能贴壁，
不能据此认定完整滴。左右端点、两端闭合及邻滴间载液间隙需要独立复核；后续可研究管壁约束的局部分割，
本轮尚未增加该约束或宣称其收益。

操作路径：

复核页现在按数据包哈希自动保存浏览器本地草稿，包含复核人、类别、状态和未完成的多边形；
重新打开相同来源的页面会恢复。保存失败会在页面显示提示，仍可导出JSON备份。
浏览器草稿不会自动更新已下载的JSON文件，清除浏览器数据或切换浏览器/端口后也不保证恢复。
难例复核增加“仅管道，无液滴”类别。保存草稿不等于接受标注，也不会启动训练或控制。

标注精度与审核状态分开保存：`coarse_region`是人工粗范围，`pixel_reviewed`表示逐像素边界已复核，
未说明精度时为`unspecified`。导出格式升级为`reviewed-annotations-v2`；粗范围输出`region_mask`，
用途固定为`search_region_only`，不提供精确对象`mask`字段，也不允许像素监督。
未说明精度的已接受标注同样不能自动用于像素监督。旧格式消费者需要显式适配，不应绕过版本检查。

`research_coarse_region.py --annotations <annotations.json> --output <新目录>`用粗范围外接框加固定16像素余量，
比较原有管壁检测器在整帧与局部图像上的候选。保留原始像素，不把多边形外置黑，避免制造人工边缘。
该工具仅为单帧诊断，检测器返回`calibrated`也不代表完成真实时序标定；分数不是独立边界精度。
本次V2_001两种视图均产生候选，整帧分数0.825、局部分数0.788；不能据此宣称裁剪提高了精度。
用户已明确此前4点是管道粗范围，旧管壁导出已标为被替代；仍缺精确液滴监督标签。

1. `prepare`生成提示编辑页，选帧、前景/背景点，可用两个对角点框定对象范围，导出 `prompts.json`。
2. `propose`读取绑定本片段哈希的提示，生成原图、叠加图和 `review.html`。
3. 复核页逐项选择类别和接受/拒绝/不确定。可在原图画多边形修正，并导出复核JSON；支持重新导入继续编辑。
4. `export`只导出具名复核人明确接受的对象掩膜。包不匹配、掩膜变动、越界多边形、重复条目或全部未复核时拒绝导出。

输出对象标注不把其余像素自动当负类。只有这些人工复核结果完成后，才能另行构建训练集、保留新日期测试集并改进现有轻量网络。
当前尚无新人工接受标签，不声称已完成模型重训、精度提升、跟踪身份验收或人工节时验证。

## 安装与复现

### 局部纹理与类别平衡（2026-10-26）

`research_local_vision.py`在36张已审图上比较DINO最近邻、类别平衡DINO岭分类、局部纹理岭分类和融合。
纹理使用上下亮度差、中心曲率、横纵梯度及六个轴向区域分位数；标准化仅拟合训练折，正则固定1。
融合跨组正确数30/36（基线33/36），液丝/间隙1/3（基线0/3）；跨日期32/36（基线31/36），
少数类仍0/3。没有稳定整体收益，不替换生产模型。原排除5张另作31张子集对照，未解除争议。
分歧提示跨组9张仅覆盖1张少数类，跨日期10张覆盖2张少数类，不能当可靠异常判定。
从104张剩余合格原图按跨组纹理少数类得分选12张，每组最多2张，页面支持自动保存及导出。
导入工具新增`--package`及`--reference`以支持后续批次冻结参考评价。受影响11项测试通过。

```powershell
.venv/Scripts/python.exe tools/research_local_vision.py --root <研究根目录> --output <新局部分析目录>
.venv/Scripts/python.exe tools/import_visual_review.py --root <研究根目录> --answers <新复核JSON> --model <DINO目录> --package <本批results.json> --reference <前批合并参考目录> --output <新导入目录>
```

### 第二批人工复核导入（2026-10-26）

`import_visual_review.py`核对包哈希、完整且唯一的样本ID、原图哈希和模型身份，归档原答案。
新增12张均完成：完整滴9、仅管道2、液丝/间隙1；合并后36张分别26、7、3。
先冻结原24张参考、排除同组或同日期，评价新12张，再生成合并开发结果；不把新标签反向用于首项预测。
新批跨组最近邻11/12、类别中心5/12，跨日期分别9/12、8/12。最近邻仍漏掉新增液丝/间隙。
合并36张跨组最近邻33/36、类别中心31/36，少数类依然不足；不能沿用前轮类别中心23/24作为稳定收益结论。
队列由模型选取，仍非随机独立测试。导入及相关9项测试通过，生产配置不变。

```powershell
.venv/Scripts/python.exe tools/import_visual_review.py --root <研究根目录> --answers <复核JSON> --model <DINO目录> --output <新导入目录>
```

### 视觉类别平衡与预测稳健处理（2026-10-26）

新增`research_refinement.py`。视觉在既有24张管道特征上比较最近邻、每类中心及固定0.03间隔拒绝。
最近邻跨组/跨日期均22/24；每类中心跨组21/24、跨日期23/24，液丝/间隙从0/2变1/2，尚无稳定优势。
拒绝策略必须同时报告覆盖率，间隔不是校准概率。保留历史争议，不宣称独立新测试。
对116张无源排除、未复核且去重的图像实际提取管道特征，按跨组少数类中心相似度筛12张，
每组最多2张，输出支持自动保存的`visual/review.html`。建议没有进入训练标签。

预测使用同样两个历史块、两种采样口径的44个合成条件，比较原历史/因果三点中值历史，
另增加普通与中位数斜率60秒阻尼。缺失仍保留，预测先存盘后评分。普通趋势最坏RMSE为24.088/29.947px，
普通阻尼11.318/12.959px，稳健阻尼12.785/11.960px；FIR仍为3.120/3.964px。
中值处理使Chronos最坏误差从4.643/5.403增加到7.283/9.487px，不默认采用。
最终带`controlled`后缀的目录包含普通阻尼消融对照；初步运行不计为新增实验块。
本轮27项受影响测试通过，保留生产模型及原控制行为。

```powershell
.venv/Scripts/python.exe tools/research_refinement.py visual --root <研究根目录> --model <DINO目录> --output <新视觉目录>
.venv/Scripts/python.exe tools/research_refinement.py forecast --training <训练JSON> --evaluation <评价JSON> --model <Chronos目录> --output <新预测目录>
```

### 管道区域适配与压力测试（2026-10-25）

新增`research_adaptation.py`，实际提取24张复核图的管道和局部DINO特征，并使用跨组/跨日期最近邻诊断。
管道特征22/24正确（全图跨组11/24，多数类17/24），但2张液丝/间隙全部失败，宏召回0.667。
排除5张既有争议记录后管道特征17/19、全图跨组11/19。保留原排除，不视为独立新测试或生产分类器。

预测分别在1Hz与5Hz原有两块数据上实跑11种历史测量输入条件，共44个合成条件，覆盖噪声、偏移和缺箱。
Chronos最坏RMSE分别4.643/5.403px，FIR为3.120/3.964px；ARX/NARX在每种采样的4/22条件下拒绝缺尾箱预测。
拒绝输出与误差一起报告，不用成功子集隐藏失败。没有新增物理实验，不做实时期限声明。

SAM扩样器增加`--count`参数；本次最多请求18张额外训练组样本，实际仅4张合格，共13个弱候选。
训练函数支持固定噪声增强和种子参数，三种子配对普通续训/SAM续训，共6次30轮。
SAM历史测试MAE均值5.13531px，对照5.14950px，额外改善约0.28%，验证仍多1个误检，保留原模型。
弱标签信息量检查显示1076列中1061列重复已有正类，新增未知15列，负类冲突0列；应转向未覆盖工况和分歧区域。

```powershell
.venv/Scripts/python.exe tools/research_adaptation.py visual --root <研究根目录> --model <DINO目录> --output <新视觉目录>
.venv/Scripts/python.exe tools/research_adaptation.py forecast --training <训练JSON> --evaluation <评价JSON> --model <Chronos目录> --output <新压力测试目录>
```

所有结果仍是历史探索性比较；受影响40项测试通过，不替换实时识别或控制配置。

### 三线后续分析（2026-10-25）

`research_followup.py`用24张已复核图进行跨实验组最近邻诊断，不同组可共享日期。
全图DINO特征仅11/24分类一致，5张仅管道全部被预测为完整滴；该选择样本结果不能代表总体准确率。
不将距离热图解释为缺陷分类器。另按跨组类别相似度差值由小到大选12张新原图，每组最多2张、原图哈希去重，
输出浏览页和清单。建议类别明确不是人工标签，也没有写入训练集。

预测分析复用已冻结预测，将300秒分为三个100秒窗口，在共同有效箱上分别报告RMSE及偏差。
1Hz F2趋势模型后段RMSE为28.60px，偏差为-28.55px；Chronos后段偏差为+3.61px，
FIR后段RMSE为1.21px。5Hz口径下Chronos F2后段RMSE为1.16px，排名随采样改变，不能混合两口径挑选赢家。
已有CPU调用记录中Chronos耗时44–61ms；传统拟合记录约1.4–1.5ms，二者计时范围不同，不是严格速度比或实时延迟上限。

`expand_sam_training.py`按清单顺序从训练集选择6张新图，与原3张图的原图哈希和date/block组去重，
使用粗训练端点推导框提示，实际生成候选后再运行弱训练。9个候选通过现有弱核心筛选。
扩充版历史测试端点MAE为5.14394px，普通续训对照5.14950px；验证集两者均多1个误检。
没有明确额外收益，保留原生产模型；这轮是同一历史测试集上的开发实验，不升级为独立验证。

```powershell
.venv/Scripts/python.exe tools/research_followup.py --root <研究根目录> --output <新分析目录>
.venv/Scripts/python.exe tools/expand_sam_training.py --dataset <dataset_manifest.json> --previous <final_v2目录> --model <本地SAM模型目录> --output <新候选目录>
```

### SAM弱标签试训练（2026-10-25）

`tools/train_sam_weak_phase.py`已完成首轮实跑。固定采用框提示版本，只有能匹配到历史训练集注册原图的
3个静态候选进入训练；单点变体及没有对应训练几何的短片条目保留排除原因。SAM投影到现有条带后，
仅覆盖率至少50%、向内收缩3列的内部列作为弱正标签；未知区域不作负类，通道贯穿候选拒绝。
这不是SAM精确轮廓蒸馏，也没有把人工管道粗范围作为像素真值。

从原轻量网络分别进行30轮旧数据续训、旧数据加0.2权重弱正标签续训；学习率0.0001，沿用原阈值0.55，
不依测试集调整训练轮数、超参数或阈值。训练/验证/测试按历史实验组隔离，日期共享，原图哈希也检查隔离。
结果属于已使用过的历史粗标签分组对比，不能宣称新的独立测试或跨日期泛化。

|模型|验证F1|历史测试端点MAE px|
|---|---:|---:|
|原模型|0.9821|5.3441|
|仅旧数据续训|0.9735|5.1495|
|加入SAM弱标签|0.9735|5.1432|

三者历史测试均为44个匹配、0误检、0漏检；这里是原始网络提议的评估，不是实时完整流程准确率。
弱标签相对续训对照仅减少约0.006像素误差，且验证集较原模型多1个误检，尚无明确额外收益。
用户确认的5张仅管道图像上，三者经过既有提议接口均未输出液滴候选。保留原模型，不替换生产配置。

```powershell
.venv/Scripts/python.exe tools/train_sam_weak_phase.py --dataset <历史训练目录> --research <三项验证目录> --output <新结果目录>
.venv/Scripts/python.exe -m pytest tests/test_sam_weak_training.py tests/test_learned_phase.py tests/test_research_workflows.py -q -p no:cacheprovider
```

输出包括两个离线模型、候选取舍审计、逐轮损失、预测概率、历史对比及报告；本次相关30项测试通过。

全部使用项目虚拟环境。模型/结果放入既有用户数据目录，源码中不保存权重或媒体。
研究依赖为可选项，主应用不因本次工作强制加载Torch/Transformers。
本机测试版本：torch 2.14.1+cpu、torchvision 0.29.1+cpu、transformers 5.20.2、chronos-forecasting 2.3.2。
仅CPU实跑，模型速度不是生产采集帧率；模型和数据没有上传到第三方。

```powershell
.venv/Scripts/python.exe -m pip install -e ".[research-models,offline-analysis]"
.venv/Scripts/python.exe tools/download_research_models.py --output <数据目录/cache/research_models>
.venv/Scripts/python.exe archive/legacy_tools/run_foundation_research.py --source <source_manifest_curated.json> --labels <dataset_manifest.json> --dataset <cross_date_1hz_curated.json> --evaluation-dataset <primary_5hz_curated.json> --models <数据目录/cache/research_models> --output <新的结果目录>
```

全部输出目录必须新建，拒绝覆盖。入口结果为 `index.html`、`report.md` 和 `delivery.json`；HTML可在本机浏览器打开。
每个模型结果保留输入哈希、实际模型文件哈希、包版本及相关源码哈希。`--evaluation-dataset`可省略，只评价同一来源数据。

```powershell
.venv/Scripts/python.exe tools/research_sam.py prepare --clip <clip.json> --output <新的提示目录>
.venv/Scripts/python.exe tools/research_sam.py propose --clip <clip.json> --prompts <prompts.json> --model <sam2-tiny目录> --output <新的候选目录>
.venv/Scripts/python.exe tools/research_sam.py export --proposals <proposals.json> --answers <sam_review.json> --output <新的已复核标注目录>
.venv/Scripts/python.exe -m pytest tests/test_research_workflows.py tests/test_convolution_extensions.py tests/test_learned_phase.py tests/test_blind_boundary_review.py tests/test_score_blind_boundary_review.py -q -p no:cacheprovider
```

测试覆盖训练/验证隔离、修改后段不改变预测、预测先保存后评分、缺失末箱、递归发散、源图/提示/掩膜身份、短片时序、参考泄漏以及未复核标注禁止导出。
模型权重不在自动测试中下载；实际模型推理通过独立的本机实跑验证。

本次完整回归1398项、6个子测试通过（126.37秒）；之后增加框提示及页面文案调整，相关47项再次通过（4.10秒）。
完整回归使用隔离的 `MCS_DATA_DIR`、临时目录及 `QT_QPA_PLATFORM=offscreen`，未连接设备。

## 方法来源

- [DINOv2](https://github.com/facebookresearch/dinov2)：预训练全局与patch特征。
- [PatchCore](https://github.com/amazon-science/patchcore-inspection)：局部特征记忆库的思路；本项目实现并非原版复现。
- [Chronos](https://github.com/amazon-science/chronos-forecasting)：带协变量的时间序列预训练预测。
- [SAM 2](https://github.com/facebookresearch/sam2)、[Transformers视频接口](https://huggingface.co/docs/transformers/model_doc/sam2_video)：提示分割与短片传播。
- [SysIdentPy](https://github.com/wilsonrljr/sysidentpy)：ARX/NARX系统辨识方法参考；本次小基线直接使用NumPy实现。
