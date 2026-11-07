# 固定原图识别回归与复核

`tools/fixed_measurement_review.py` 仅离线读取存档原图，不导入设备适配器，不连接相机或泵。
新工具不修改生产识别、原冻结模型和已有测量。输出必须为新路径。

## 固定抽样

从复用数据集中，每块取切换前245/275/295秒，以及切换后15/75/105/135/165/175/185/245/285/295秒。
另从历史索引的20261023各块第二段取75/165/245秒所在1秒窗口首帧。
这是一批已查看实验结果后的开发回归样本，不是新的独立留出集；R1/R2历史缺壁记录保留并跳过测量。
各图绑定SHA256、原用途、时间、几何和显式强度标定：本日2、历史1，不跨批次默默共用标定。

## 使用

Windows PowerShell（参数路径为用户选择的数据位置）：

```powershell
.\.venv\Scripts\python.exe tools/fixed_measurement_review.py prepare --reuse <复用目录> --history <历史source_manifest.json> --output <新评测集目录>
.\.venv\Scripts\python.exe tools/fixed_measurement_review.py run --suite <评测集目录/suite.json> --output <新结果目录>
.\.venv\Scripts\python.exe tools/fixed_measurement_review.py replay-history --reuse <复用目录> --suite <评测集目录/suite.json> --output <新连续回放目录>
.\.venv\Scripts\python.exe tools/fixed_measurement_review.py compare --reference <旧结果/results.json> --candidate <新结果/results.json> --output <新比较.json>
```

运行会重测固定原图，核对保存的长度、直接相位算法与pipeline的一致性，并记录耗时。
`run`是逐图新建pipeline的冷启动检查，原存档结果则来自整段连续帧。检测器有历史尺寸守卫，
因此二者不一致不能直接判定为错误。`replay-history`读取原5 Hz网格全部帧、核对每张图哈希，
仅在原始阶段边界重置pipeline，不用稀疏抽样或注入旧测量值替代历史。它逐帧比较保存值，
可区分冷启动差异与完整历史下的真实复现差异；缺失/重复时格和不完整阶段会失败。
平移、宽度、倾斜分别施加±1传感器像素扰动；端点只作相互唯一重叠匹配，分裂、合并、消失和新增均保留。
端点变化超过2扶正像素只是敏感性提示，不是2像素人工精度验收。耗时包含七种几何、直接相位与新pipeline实例，不代表实时帧率。

`gallery.html` 同时提供未标记的扶正图和候选端点叠加图；2–98%对比度拉伸和x2/y3放大仅用于显示。
缺壁图的扶正预览只能检查旧几何失败，不能用于有效端点标注。
`review_template.json` 默认全部未复核；没有独立标签时不能计算真实漏检率、误检率、端点精度或把空候选当作无液滴。
比较器拒绝不同评测集、缺失案例和重复ID；报告行为变化，不自动把候选减少或误差缩小称作识别改善。

## 检查

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_fixed_measurement_review.py tests/test_phase_intensity_calibration.py tests/test_offline_q2_delivery.py
```

训练/验证的既有身份保留。后续人工标注或模型开发使用过的样本继续标为开发集；原事前验证评分独立保存。
