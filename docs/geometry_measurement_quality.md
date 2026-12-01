# 逐候选几何敏感性诊断

## 当前交付

`backend/vision/geometry_uncertainty.py` 提供纯数据接口 `assess_geometry_variants()`。
输入包含原几何与平移、宽度、倾斜的±1传感器像素扰动，共七组候选区间；
输出保留每个原候选长度、每种几何的匹配端点、端点跨度、长度范围及未匹配原因。
没有连接设备，也没有改变生产pipeline或反馈资格。

操作者反馈今天自动识别的管壁贴合准确。本实验只人为扰动已注册坐标来检查算法敏感性，
没有测得实际管壁误差为±1像素；不得据此否定今天的定位或剔除今天的数据。
当前长度保持固定管壁的原结果，优先检查液滴端点与原图的对应关系。

## 固定管壁端点复核

`tools/review_fixed_wall_endpoints.py` 保持注册管壁、载液支撑0.02和完整性守卫不变，
仅比较端点尾部收紧0.02/0.03/0.04；0.03为原口径，不择优修改参数。
每张图的原口径结果必须与固定评测基准一致，否则失败。

```powershell
.\.venv\Scripts\python.exe tools/review_fixed_wall_endpoints.py --suite <固定suite.json> --baseline <固定评测results.json> --output <新目录>
```

2026-10-27复核2026-10-26数据：104张固定样本的465个候选没有新增、消失或匹配变化，
38张图存在大于2像素的匹配端点变化，最大7像素。各块均有此现象，不能把它解释为反向验证独有异常。
F_val/R_val各13张样本中分别2/3张超过2像素。此结果仅说明参数敏感性，
不能证明真实端点误差，也不能否定操作者观察到的流态稳定。另12张历史可测样本单独记录，未合并拟合。

三种候选状态：

- `consistent`：七组几何均相互唯一匹配，全部匹配端点的最大跨度不超过2扶正像素。
- `sensitive`：全部匹配成功，但最大跨度超过2像素。
- `unresolved`：至少一种几何缺失候选，或发生分裂、合并、歧义。

原候选不删除、不改长。仅在变体中出现的新候选另存索引，不冒充原始检出。
`no_main_candidate`不表示确认无液滴。长度范围只描述所测扰动，缺失匹配时显式标为不完整，
不能当作真实尺寸置信区间。所有状态都保持 `measurement_accepted=False`、`accepted_for_control=False`。

这和旧评测的“任意变体相对main偏移超过2像素”不同：这里使用七组端点总跨度，
因此main两侧各移动2像素的情况会得到4像素跨度，不会被误报为一致。

## 运行与查看

```powershell
.\.venv\Scripts\python.exe archive/legacy_tools/annotate_geometry_quality.py --suite <固定suite.json> --baseline <固定评测results.json> --output <新目录>
```

工具验证清单哈希与案例完整性，读取原图并检查哈希，输出逐候选JSON及 `gallery.html`。
图中绿色表示算法一致、橙色表示敏感、红色表示匹配不确定；颜色都不代表真实液滴已验收。
未标记图和端点叠加图并列，显示拉伸不会进入测量计算。

本次固定评测：122张图中6张历史缺壁图保留为不可测；其他116张有516个原相位候选。
228个一致、261个敏感、27个匹配不确定。它们是候选实例，不能解释为独立液滴数量或误检率。
固定抽样含开发和已看过结果的验证数据，不是新增独立留出验证。

## 连续加权取样实验

`tools/experimental_fractional_phase.py` 是隔离的研究快照，保留实验复现代码。
生产相位模块未加入这个选项，原冻结源文件哈希保持不变。它用像素覆盖权重积分取样带，
消除行边界取整跳变；不改载液完整性、信噪比、边缘与端点支撑守卫。

```powershell
.\.venv\Scripts\python.exe archive/legacy_tools/evaluate_fractional_phase.py --suite <固定suite.json> --output <新目录>
```

本次敏感帧仅从98/116降到97/116，7张变好、6张变差，原516候选变为514候选。
收益不足，不启用到生产。实验结果保留供复现，不宣称端点精度改善。
修改后的默认路径在固定122案例上和旧基准的端点、状态完全一致。

## 测试

新增测试覆盖连续积分、默认兼容、连续相拒绝、对向端点扰动、候选消失、新增、分裂、合并、
空结果和不完整几何组。新模块没有状态、线程或设备生命周期。

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_geometry_uncertainty.py tests/test_fractional_phase_bands.py tests/test_fixed_measurement_review.py
.\.venv\Scripts\python.exe -m pytest -q
```
