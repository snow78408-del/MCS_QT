# 第二章　YOLO、CNN 与端点测量的原图标注和微调

2026 年 12 月 2 日 · 归档原图试验

## 原图标注与训练

从 11 月 17、18、20 日四片芯片的登记采集中，按档位和预选时点取 18 张原图。查看原图与扶正条带后，冻结 63 个两端可见的完整滴和两处连续水丝范围。原图标签同时记录管壁、流向、固定污点、边缘裁切和待定区间。两处连续水丝在上游与进液口相连，同帧仍保留可判定的分离液滴。

| 模块 | 如何使用原图标注 | 本轮实际训练 |
| --- | --- | --- |
| YOLO26n | 完整滴标轴向框。裁去未确认区间，只在确认的液丝内部生成非完整滴样本 | 原部署权重微调 14 轮。61 张训练原图生成 66 条训练视图和 224 个框，28 张验证原图生成 90 个框 |
| CNN | 独立液滴主体和连续水丝均为水相，油隙为载液相。固定污点、未知范围及不确定端点附近排除监督 | 原 CNN 微调 200 步，按 11 月 26 日验证集相位损失选择第 40 步 |
| 局部端点 MLP | 分别学习左右端。新标近似端点低权重参与，已有操作者端点保留原权重 | 第一版学习局部模拟框偏移，第二版直接从 57 张训练原图的 212 个实际 YOLO 配对框学习端点误差，并加轴长误差项 |

拟合来源为 10 月 26 日、11 月 5、12、17、18、20 日。11 月 26 日全日用于检查点或端点选择。11 月 19、27 日由任务训练、继承部署权重的任务开发和本次选择全部留出。评价集为四片 39 张原图、118 个参考滴。原图、扶正视图、初始权重与输出权重分别按哈希核对。11 月 27 日参考端点来自助手原图盲标，为近似光学位置。

## 分模块结果

| 验证项 | 原算法 | 训练后 | 证据范围 |
| --- | ---: | ---: | --- |
| YOLO 主阈值 0.75 检出 | 60/118 | **96/118** | 计分误检 0→1。同帧范围内，错误或裁切候选提交污染 2→6 帧 |
| YOLO 宽松阈值 0.25 检出 | 97/118 | **117/118** | 计分误检 0→3，污染 3→12 帧。此档用于观察候选上限 |
| CNN 水相召回 | 79.8% | **95.1%** | 已标可信列，按片与图加权 |
| CNN 油相特异性 | 70.7% | **89.9%** | 同一列口径 |
| CNN 单独候选，阈值 0.30 | 49 真滴、126 误检 | **109 真滴、5 误检** | 与人工完整滴一对一配对，CNN 仍需要候选和完整性验证 |
| CNN 单独换权重，部署链路检出 | 60/118 | 60/118 | 原补检资格约束和 DINO 分数固定 |

按相同的 97 个旧 YOLO 框配对，原框、以前的端点 MLP、本轮模拟偏移 MLP 的轴长绝对相对误差中位数依次为 8.18%、6.48% 和 6.43%，P95 依次为 18.04%、16.79% 和 16.53%。本轮模型对原框 65 滴改善、32 滴退化。

以新 YOLO 的 117 个共同配对框重新实测，实际框重训后的端点 P95 为 **14.05%**，原框为 17.64%，旧端点 MLP 为 16.90%，模拟偏移训练为 15.20%。11 月 26 日的验证选择先看最差片 P95。同口径下，旧 MLP、实际框重训、原框、模拟偏移训练的最差片分别为 15.56%、16.96%、20.12%、20.94%，因此验证选中的仍是旧 MLP。新实际框权重留作候选，测试期优势属于该批留出图。

## 接回 Gemini 路线一

对四片的 29 张非启动参考图，固定同一训练版 DINO、流向、物理门控及本片启动参考库，分别更换定位、相位和端点模块。目标为增加干净的尺寸反馈帧。完整滴检出、尺寸反馈误差和污染分别记账。

| 更换项 | 完整滴检出 / 87 | 干净轴长反馈 / 29 | 污染帧 | DINO 候选调用 |
| --- | ---: | ---: | ---: | ---: |
| 原 YOLO 与 CNN | 63 | 20 | 1 | 39 |
| 只换 YOLO | 65 | 15 | 2 | 39 |
| 只换 CNN | 73 | 19 | 1 | 37 |
| 换 YOLO 与 CNN | 75 | 15 | 2 | 30 |
| 换 YOLO、CNN 和新端点 MLP | 74 | 22 | 2 | 30 |
| 原 YOLO、新 CNN、启用旧端点 MLP | **74** | **24** | **1** | 36 |
| 新 YOLO、新 CNN、启用旧端点 MLP | 75 | **24** | **1** | 30 |

换 CNN 在第 01 片找回 7 滴、在第 03 片找回 4 滴，第 19 日芯片暂挂多 1 滴。三项同时替换在第 02、03 片提高干净轴长反馈，11 月 19 日由 8/8 降到 6/8。宽松候选、MPC 尺寸资格和真实连丝进入灰区后的拦截率各自验收。条件等效球径依赖名义几何，报告保留独立物理校准状态。

两种启用旧端点 MLP 的组合都有 24 帧干净轴长反馈。保留原 YOLO 的组合在本批图上有 5 帧进入条件等效球径的 ±1% 诊断带，原路线为 4 帧，使用新 YOLO 的组合为 2 帧。原 YOLO、新 CNN、旧端点 MLP 的组合作为离线试验包。低对比的第 02 片干净轴长从 1/7 升至 5/7，11 月 19 日仍由 8/8 降至 6/8。逐片退化与物理球径未验收状态使这批权重保留为实验用途。

11 月 19 日的两帧已用原图拆分为端点长度放大与灰区颈部暂挂，后续三片执行配置已冻结。 [原图故障复查与三片验收](chapter2_three_chip_acceptance_20261202.md)

## 本地证据

- **chapter2_frontend_labels_20261202** 保存 18 张图的冻结标注、来源哈希和复核图片。
- **chapter2_optics_training_20261202_v2** 保存三项权重、bundle.json、训练与留出清单。
- **chapter2_optics_evaluation_20261202_v2** 保存固定门槛、端点配对、路线一逐片逐候选结果，以及可复现载入的 route1_cnn_candidate.json。
- **chapter2_actual_endpoints_20261202** 保存实际框训练权重、先冻结的选择结果与留出逐滴输出。
- 81 项相关回归测试通过。试验包在真实归档条带上复跑一个既有留出帧，输出与保存的同组配对结果一致。

从工作目录运行以下项目虚拟环境命令。将 chapterData 指向本机的数据目录。

~~~powershell
.venv/Scripts/python.exe -m tools.train_chapter2_optics --archive "$chapterData/analysis/droplet_all_history_joint_20261127" --bundle "$chapterData/analysis/online_default_mpc_20261115_v15/deployment/bundle.json" --labels "$chapterData/analysis/chapter2_frontend_labels_20261202/frozen_labels.json" --pilot "$chapterData/analysis/chapter2_raw_review_20261202/frozen_labels.json" --output "$chapterData/analysis/chapter2_optics_training_replay"
.venv/Scripts/python.exe -m tools.evaluate_chapter2_optics --base "$chapterData/analysis/online_default_mpc_20261115_v15/deployment/bundle.json" --experiment "$chapterData/analysis/chapter2_optics_training_replay" --output "$chapterData/analysis/chapter2_optics_evaluation_replay"
.venv/Scripts/python.exe -m tools.train_chapter2_actual_endpoints --experiment "$chapterData/analysis/chapter2_optics_training_replay" --previous-bundle "$chapterData/analysis/online_default_mpc_20261115_v15/deployment/bundle.json" --output "$chapterData/analysis/chapter2_actual_endpoints_replay"
~~~
