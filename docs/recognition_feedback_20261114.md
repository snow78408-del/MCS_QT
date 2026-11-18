# 液滴识别反馈修正

`ReviewedEndpointModel`支持CNN、端点模型和DINO的反馈修正。每张原图先运行一次CNN和端点模型，随后对候选进行实际DINO推理。CNN概率图保留原始轴向分辨率，复核发现候选不足或端点分歧时，重新解码阈值、长主体候选和窄缺口连接。每个新候选再次进入DINO复核。

DINO分类头输出相位与完整范围两个分数，训练裁剪包含候选和周围图像。训练样本包括完整液滴、端点截短、主体碎片、两滴合并和已标注背景。两个分数与CNN两端、原始相位证据共同决定候选资格，选择结果保留逐项意见。

反馈搜索最多三次解码、32个不同候选，允许通过模型包指定更小预算。相同图像裁剪编码在本帧复用，缓存随本帧结束释放。输出包含`feedback_trace`、`selected_parameters`、`feedback_budget_exhausted`及实际`model_calls`。预算耗尽有明确记录。

## 参数延续与生命周期

正常`VisionPipeline.configure_reviewed_recognition()`和`OnlineDropletObserver`为每个视野创建独立反馈状态。相位和完整范围均有较高支持、CNN端点一致的结果，可缓慢更新下帧的CNN阈值和长度搜索范围。

状态采用上下文代次与帧顺序校验。异步观察器只提交当前工况中仍新鲜且几何有效的结果。换工况会撤销在途旧结果的更新资格，并保留相同视野的光学参数。定位失效或显式失效会清空参数。不同观察器共享权重，各自保存反馈状态。

离线单张`predict()`执行同图反馈。按时间顺序回放时先调用`new_session()`启用跨帧延续，独立图像评分可直接使用加载的模型保持每张输入初态一致。

## 私库适配

训练入口使用项目虚拟环境。

```powershell
.venv\Scripts\python.exe tools/train_recognition_reviewers.py --manifest <training.json> --parent-bundle <bundle.json> --output <new_directory>
.venv\Scripts\python.exe tools/audit_reviewed_recognition.py --manifest <validation.json> --bundle <new_directory/bundle.json> --output <new_audit_directory>
```

训练清单为JSON数组，每项提供`source`、`source_sha256`、`walls`、`references`、`q1`、`target_s`和`flow_direction`。完整参考使用扶正通道的轴向像素坐标。已明确检查的载液背景使用`negative_ranges`并设置`negative_ranges_reviewed: true`，未标明区域保持未知。完整对象的标注补集不能直接作为载液相位标签。存疑区域使用`training_excluded_ranges`。所有参考需保留人工或助手来源。训练图必须去重。新增的相位未知监督、双端点融合与范围统计见[准确率优先实现](recognition_accuracy_priority_20261114.md)。

`--epochs`默认140，`--image-size`默认112。原图CNN上下文分类器转换为等价卷积网络，保留原图轴向采样。DINO输入分辨率与分类头绑定，改变分辨率需要重新训练分类头。`--reuse-cnn`允许保留已验证的私库CNN，仍会重新拟合端点与DINO模型并记录来源。

模型包继续兼容已有`reviewed-endpoint-bundle-v1`，新增可选`feedback`、`dino_input_size`、`inference_device`及`measurement_coordinates`。省略新字段时沿用既有入口行为。新训练包使用`inference_device=auto`，环境具备CUDA时加载GPU推理，CPU环境继续使用CPU。实际耗时以原图回放为依据。

审核同时记录端点、CNN、DINO训练图重叠情况。训练来源缺失时显示未知。参考图曾参与参数选择的情况应在研究报告中继续标记，训练源去重本身不能证明独立盲测。

## 尺寸定义

新包使用`source_channel_metric`，将两端投影回原图，取原图轴向长度与候选中心处内壁宽度之比。该步骤修正扶正图横纵像素取整产生的比例变化。原端点区间和用于体积计算的长度分别保留。

体积等效直径继续采用显式通道宽、深和体积修正参数。内壁、物理通道尺寸、成像模糊以及完整两端的误差分别记录。光学复核输出、尺寸资格与MPC来源检查沿用现有接口。

## 本轮执行结果

本轮开发复测使用实际端点、CNN和DINO权重。10月26日39个用户参考匹配37个、误检0个，11月5日256个用户参考匹配242个、误检8个，11月12日47个清楚对象匹配47个、误检0个。11月13日21个助手近似参考匹配21个，评分范围仅覆盖列出的清楚对象。

同一权重的配对检查显示11月5日的误检下降，同时漏检增加。跨日精度和完整端点误差仍有缺口。全部历史的逐日完整物理尺寸范围尚未完成。

按原始20Hz投递120张原图的短时回放中，快速阶段完成120张，完整DINO复核23次，输出约3.87Hz，中位延迟230ms、P95为663ms。队列保留最新待复核帧，替换97张旧待复核图。本段没有完整10秒控制窗口。

完整自动化测试为2915项及6项子测试通过，36条警告。实际模型、图像来源、逐候选意见、三组桌面视野配置和未解决项位于[本轮报告](E:/MCS_QT_Data/analysis/recognition_feedback_20261114_v5/report_zh.md)。
