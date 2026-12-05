# 第二章　11 月 19 日反馈复查与三片验收

## 两帧退化的原因

| 工况 | 原路线 | 换新 CNN、保留原框 | 换新 CNN、启用旧端点 MLP | 原图判断 |
| --- | --- | --- | --- | --- |
| 60/20 µL/min | 3 滴，帧轴长误差 9.30% | 同 3 滴，9.30% | 同 3 滴，12.70% | 上游液丝仍连到进液口，三个下游液滴彼此分离。端点修正把平均长度从 61.94 px 增到 63.86 px，参考为 56.67 px |
| 70/20 µL/min | 1 滴，帧轴长误差 9.18% | 无合格输出 | 无合格输出 | 原图中约 74–131 px 的滴清楚分离。换 CNN 后该滴因 YOLO–CNN 分歧转入灰区，本片颈部异常分数暂挂。训练后的连丝分数约 0.026，低于 0.25 门槛。靠近长丝头的另一对象保留原标签，端部请独立复核 |

60/20 的参考与预测按同一像素坐标、同一完整滴集合配对。70/20 的原输出只保留两条冻结参考中的一条，9.18% 为自动保留滴对整帧可见参考均值的误差。缺测仍占第二轮的合格帧分母。

固定原候选、DINO 两路得分及相同计分口径，做一次回顾性复算。使用原框排除了 60/20 的长度放大；在 70/20 仅撤去没有亮芯支持、而 CNN 显示清楚油隙的孤立本片颈部暂挂。没有放开硬连续液丝。11 月 19 日回到 8/8 个合格帧，另三片没有受这条暂挂复算影响。该组合在全部 29 张中为 20/29 个合格帧，较已封试验组合的 24/29 少四帧。这个复算足以定位失败的来源，冻结链路选用既有的 24/29 组合。

## 已冻结的三片实验

运行基准沿用原 YOLO、原 CNN、原框和训练版路线一 DINO。候选固定同一 YOLO，换入新 CNN 并开启旧端点 MLP。CNN 单独消融保持原框；端点用同一组 YOLO 框比较原框、CNN 单阈值、CNN 多阈值和旧 MLP；DINO 用同一候选池和硬门禁比较灰区暂挂、灰区直接提交和训练版裁决。冻结文件记录权重、代码、已用原图与已见芯片的 SHA-256。结果分芯片保存。

| 现场记录 | 冻结要求 |
| --- | --- |
| 芯片、泵和视野 | 三片未进入开发的不同芯片。登记原芯片身份、换泵后来源、原始流向、两条内壁、视野资格、曝光与增益 |
| 本片启动参考 | 每片先从任意有稳定独立成滴的档取 5–10 个确认完整滴，至少两张原图。启动图与计分图原始哈希零重合 |
| 每片计分取样 | 10 张常规、10 张低对比或贴壁、10 张难例。按实际持续成滴与视野取样，难例优先同时含完整滴和连丝、半滴或遮挡 |
| 盲标 | 查看原图和测量 ROI，逐对象标左右端及流态。原图半滴与 ROI 裁切分别登记。争议端点保留待定区间。用新原图标注完成后才打开推理结果 |
| 判定分母 | 三片累计至少 90 对同滴轴向端点，实际进入灰区的已标非完整候选至少 60 个。未断长丝、半滴、遮挡各要有实际分母。普通固定裁剪另作机制诊断 |

先看逐片污染和有参考的合格反馈覆盖。每片合格反馈不得低于基准，已知污染或未计分候选进入反馈的帧均不得增加，合计合格帧须增加。端点 P95 逐片不得变坏，最差片须有改善。DINO 须较直接提交减少污染，并在每片至少维持灰区暂挂基准的合格反馈。轴长光学诊断以帧均值误差不超过 10% 计，条件等效球径另报 ±1%，闭环物理尺寸还需独立标尺和球径记录。

## 输入和执行

每片对象填写 `chip_id`、`flow_direction`、`pump_status`、`identity_evidence`、`geometry_evidence`、`blind_annotation_evidence` 以及 `startup`、`frames`。帧记录沿用 `known.json` 的 `id`、`source`、`source_sha256`、`view_path`、`view_sha256`、`shape`、`chip_group`、`flow_direction`、`references`、`ignored_ranges`、`scoring_excluded_ranges` 和 `reference_kind`。计分帧附加 `stratum`，取 `routine`、`low_contrast_or_wall_contact` 或 `hard_phase`，并给出 `chapter2_phase_regions`，每项为 `[左端, 右端, 类型]`。类型使用 `unbroken_filament`、`half_droplet`、`occlusion` 或 `roi_truncated`。匹配与误检只在冻结的可计分范围内评估。

用户数据目录的 **analysis/chapter2_feedback_failure_20261202** 保存两帧原图放大、`raw_review_addendum.json`、`paired_failure_diagnosis.json`、`three_chip_protocol.json`、空白三片清单及原图试跑结果。三片新片尚无原图输入。归档试跑独立标记为 pilot。

~~~powershell
.venv/Scripts/python.exe -m tools.run_chapter2_acceptance run --protocol "$studyDir/three_chip_protocol.json" --manifest "$studyDir/new_chip_manifest.json" --output "$studyDir/prospective_results"
~~~
