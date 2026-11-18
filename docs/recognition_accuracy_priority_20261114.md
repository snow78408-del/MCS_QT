# 准确率优先的识别与范围统计

本轮按“准确率优先、漏检第二”的要求修复训练语义、端点复核和范围统计。检测是否匹配、端点误差、长度误差分别报告。`measurement_precision`额外将长度误差超过10%的匹配计为不准确测量；10%是本工具的诊断口径，原有实验验收阈值保持不变。

## 训练与复核

`tools/train_recognition_reviewers.py`保留亚像素端点对应的像素覆盖率。CNN使用真实传感器裁剪学习画面边界处的连续主体；裁剪不会人为产生新端点。DINO训练同时包含过短、过长、合并以及真实裁剪导致的端点缺失。

仅标注完整液滴的图片，其余区域不等于已知载液背景。`negative_ranges`只有同时提供`negative_ranges_reviewed: true`时，才作为已复核的载液相位监督。未确认区域保存在`withheld_negative_ranges`；若`annotation_exhaustive: true`明确表示完整对象已穷尽标注，它们可用于完整性反例，相位记为未知。相位分类头忽略未知相位，完整性分类头继续学习“不完整”。有效训练清单单独写入`effective_training_references.json`，原始清单保持不变。

新DINO布局`candidate_context_with_endpoints_v1`同时使用实际DINO编码与原分辨率的端点局部图像特征，避免缩放编码抹去细小端点位移。原有布局继续可读。新训练模型默认关闭低完整性分数的相位投票补救。

反馈包可选择启用`minimum_endpoint_score`和`strong_extent_score`。当DINO完整性支持不足时，要求端点模型同时支持两端；端点图和原有候选共享一次森林推理。每个候选保存两端分数，缺少同帧端点图时拒绝启用该模式。旧包默认不启用此附加条件。

`endpoint_search_fraction`允许在现有候选预算内试探端点的局部收缩和扩张。每个新裁剪再次实际进入DINO。该搜索可能增加耗时，默认值为0；训练工具通过`--endpoint-search-fraction`显式开启。已有的视野隔离、工况代次、过期结果与停止保护继续生效。

```powershell
.venv\Scripts\python.exe tools/train_recognition_reviewers.py --manifest <references.json> --parent-bundle <bundle.json> --output <new_model_directory>
.venv\Scripts\python.exe tools/audit_reviewed_recognition.py --manifest <source_disjoint_checks.json> --bundle <new_model_directory/bundle.json> --output <new_audit_directory>
```

`tools/fit_endpoint_residual.py`提供有界的局部端点残差适配，并保留来源与图像分组交叉检查。该工具只导出候选，仍需原图复测；本轮发现部分数据上的误差长尾会变差，未自动替换当前配置。

## 单滴范围与工况响应

`backend/pid_control/model_library/observed_range.py`使用原图两端长度／内壁宽度比建立统一的观察范围，并分别输出：

- 全部实测极值，保留偶发值。
- 跨至少3个时间窗口、5张不同原图反复出现的小值和大值。
- 两侧流量比例档位实际出现的大值，不预设哪一侧必然最大。
- 各工况的采样窗口均值范围。

同一原图不会因为重复导入而增加支持次数。小值可以来自内部档位；没有采样的40–50等区间保持未观测，不用插值伪造更小液滴。图像空候选继续记为未决。

```powershell
.venv\Scripts\python.exe tools/report_optical_envelope.py --manifest <references.json> --results <audit/results.json> --chip-group <chip_identity> --output <new_report_directory> --fixed-q2 20 --nominal-square-channel-um 50
```

Q2若未记录，必须显式提供固定Q2上下文。微米结果要求明确声明方形通道尺寸，继续标记为条件换算。长度均值换算为平均体积的等效直径，不能混称为单滴直径的算术平均。

重复出现的小液滴扩大了观察到的单滴分布。能否持续将均值调到该值，仍需对应工况和真实输入响应支持。共库框架、本片分化、独立检查及下一代回流继续沿用现有控制接口，研究范围报告不直接授权泵操作。

## 本轮证据

实际训练与前期原图复测位于[执行报告](E:/MCS_QT_Data/analysis/measurement_control_20261114_v1/report_zh.md)。13个历史实验日已执行阶段清单抽样重放及候选模型闭环复测。逐滴端点参考、全量原始录像与物理标尺的核验继续登记为待完成项。

## 后续端点适配与整链复测

局部端点残差支持 `context_mlp_v1`，在原图分组交叉检查后与 CNN、DINO 的候选复核组合。11月5日76张原图、113个人工参考液滴的开发复测中，106滴检出、7滴漏检、1滴误检。长度误差在10%以内的液滴由85滴增加至92滴，长度误差第95百分位由14.19%降至12.50%。评分权重使用了复用开发参考中的部分时间段，训练原图与这些验证原图分离。

用户对11月2日第一滴的反馈已登记为48至65.1像素的总长度开区间。此前48像素的助手点参考已在新评测清单中撤回，该滴通过区间约束继续复核。其他液滴保留各自的参考来源，后续跨日候选继续检查误差长尾。

本地项目虚拟环境启用了同版本 CUDA 运行包，五类模型共119张原图已完成 CPU／GPU 输出一致性复核。实际耗时、逐滴差异、历史统一尺寸、共享框架回流、私库分化与完整模型范围的随机目标复测汇总在[后续报告](E:/MCS_QT_Data/analysis/recognition_precision_20261114_v6/report_zh.md)。
