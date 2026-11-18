# 识别研究与发布的统一入口

本次整理前的代码已在`sjr`分支保存并上传：提交`1683a3da12bd5a8f49bb61bb2cb119100050f43a`。
整理保持现有YOLO/CNN/DINO架构，集中研究流程和结果表达，不改变泵通信、MPC或运行中的模型选择。

## 目录与职责

| 文件 | 职责 |
|---|---|
| `tools/recognition_workflow.py` | 离线命令入口与参数解析 |
| `backend/vision/recognition_research.py` | 原图清单、整组划分、实际回放、验收 |
| `backend/vision/recognition_training.py` | 原YOLO/CNN/DINO架构的共享训练适配器 |
| `backend/vision/recognition_scoring.py` | 检出、漏检、误检和端点误差的唯一共用评分实现 |
| `backend/vision/recognition_observation.py` | 检出、完整性、尺寸和反馈的统一只读表达 |
| `backend/vision/recognition_release.py` | 显式发布及已核验的注册回退 |

原图、权重、训练输出、日志仍保存在用户数据目录。旧研究脚本保留追溯，不逐个移入线上流程。

## 标准清单

清单为JSON数组，每张原图一项，例如：

```json
[
  {
    "source": "<absolute-original-path.png>",
    "source_sha256": "<original-file-sha256>",
    "chip_group": "<explicit-chip-or-day-group>",
    "pump_status": "verified_post_replacement",
    "references": [[25.5, 85.5], [135.0, 195.0]],
    "reference_kind": "reviewed_exact_endpoints",
    "annotation_exhaustive": true,
    "reference_weight": 1.0
  }
]
```

`source`支持原始灰度图片或二维`.npy`；相对路径按清单位置解析。有`walls`时沿用已有
`bounded_channel_view`变换，端点必须属于该观察带。没有`walls`时输入本身须为经复核的通道带。
参考不能落在画外或评分排除区。`ignored_ranges`保留固定遮罩，`scoring_excluded_ranges`声明不评分范围。

`references: null`表示没有可评分标注，不等于无滴。`references: []`必须已有充分观察依据。
四类语义不能替代精确端点，也不能把非穷尽正例标注的其他区域自动当作背景。
同一文件内容哈希不得通过不同路径重复占据训练／验证角色。

`plan`至少需要3个完整组；默认每轮留一组测试，再留另一组验证。
共享训练至少需要2个训练组，因此完整`train`操作至少需要4组。可用
`--group-key day`按整个实验日留出；当天明确换片仍在原始`chip_group`中保留身份。
禁止事后把同一芯片拆成多个名字增加独立组数量。

## 离线操作

所有命令使用项目虚拟环境。Windows示例：

```powershell
.venv/Scripts/python.exe tools/recognition_workflow.py plan --manifest <manifest.json> --output <plan.json>
.venv/Scripts/python.exe tools/recognition_workflow.py train --plan <plan.json> --test-group <held-group> --initialization <generic.json> --output <new-training-directory>
.venv/Scripts/python.exe tools/recognition_workflow.py replay --plan <plan.json> --test-group <held-group> --bundle <bundle.json> --output <new-replay-directory>
.venv/Scripts/python.exe tools/recognition_workflow.py assess --bundle <bundle.json> --replay <replay-a.json> <replay-b.json> <replay-c.json> --output <assessment.json>
.venv/Scripts/python.exe tools/recognition_workflow.py status
```

初始化记录绑定通用预训练来源，格式为：

```json
{
  "schema": "recognition-generic-initialization-v1",
  "task_training_groups": [],
  "yolo": {"path": "<generic-yolo.pt>", "sha256": "<weight-sha256>"},
  "dino": {"path": "<generic-dino-directory>", "sha256": "<model.safetensors-sha256>"}
}
```

来源声明需经核对，不能仅凭文件名认定通用预训练。训练还检查YOLO不是本地单类任务起点，
沿用原CNN结构和原DINO特征布局，输出同一种可执行模型包。默认40轮YOLO训练、240步CNN训练；
训练按组均衡采样。DINO骨干冻结，已有两头复核结构在外层训练组拟合；验证组只选择YOLO检查点，
外层测试组不参与拟合。此入口使用固定、记录在包内的初始筛选配置，不根据外层结果调参。

当前通用训练适配器只接受来源核定、端点已复核、标注穷尽且无遮罩／评分排除的清单。
弱框、稀疏点、遮挡和不完整图仍可保留在计划／诊断回放中，不能绕过适配器的训练检查。
此限制使弱监督策略需要明确实现和独立记录，避免重复使用过去有错误的助手背景点。

训练需要项目基础依赖及可选依赖：

```powershell
.venv/Scripts/python.exe -m pip install -e ".[research-vision]"
```

没有外网下载或设备连接步骤，通用初始化权重必须已在本地。缺少依赖或权重时报错，不自动连接相机或串口。

## 统一结果表达

`VisionPipeline`原有识别追溯增加`observation`，以及离线回放中的同名标准对象：

- `schema: recognition-observation-v1`
- `frame_status: objects_proposed / unresolved`
- `objects[].detection_status: detected / excluded`
- `objects[].extent_status`表示完整对象候选、明确未断长丝、测量观察带截断、明确遮挡或未决。
- `objects[].size_status: optical_geometry_only / unavailable`
- `feedback_eligible: false`及`qualification_stage: model_output_before_observer_gates`

这是识别模型边界的表达，不能代替后续Observer的时效、几何和控制验收。
原`intervals`、`candidate_reviews`、模型调用、尺寸换算和跟踪接口保留。
检出对象不自动获得物理尺寸资格；测量ROI截断不能登记为原图中的真实半滴；与遮罩交叉不自动证明完全遮挡。

## 发布和回退

发布要求同一个精确模型包在未参加其训练和检查点／阈值选择的组上有独立证据；
模型包必须声明`training.group_ids`和`training.selection_group_ids`，来源不明保留未验收。
多套外层模型的交叉验证成绩不能用于直接发布
见过所有这些组的最终共享权重。未说明训练组、证据不全、错误尺寸或标签等级不足会明确拒绝。

当前标准光学发布要求至少3个独立组，每组至少10张可评分原图、20个参考完整滴；每组精确率至少98%、
召回率至少90%、长度误差在10%以内的测量精确率至少90%、轴向相对长度误差P95不超过10%。
这些是发布策略的光学检查口径，不是物理直径和正式MPC资格。未来修改验收标准必须明确变更策略和测试。

```powershell
.venv/Scripts/python.exe tools/recognition_workflow.py publish --bundle <bundle.json> --assessment <assessment.json>
.venv/Scripts/python.exe tools/recognition_workflow.py rollback
```

发布会重新核验原图、标注、划分、代码实现、模型源和评估统计；不能只把`accepted`改为真。
不能用自定义宽松策略绕过标准发布要求。新发布包绑定评估文件及DINO的配置／预处理文件哈希，
保持原研究包不变，再原子更新默认注册文件，保存前一注册用于回退。
回退前先验证旧包与组件，失败时保持当前注册。

两条命令均为显式操作；计划、训练、回放、验收均不修改默认模型。
注册变化在新的识别会话加载时生效，不改动已经运行的泵事务或控制器。
旧`tools/install_default_recognition.py --verify-only`继续可用；实际安装现在需要`--assessment`。

## 验证记录

新增回归覆盖整组泄漏、重复原图、标注篡改、模型／实现变化、弱证据拒绝、错误尺寸、
显式发布、生产加载兼容、回退和损坏回退目标。真实历史图已走通一轮短训练及回放，
其低质量候选被验收明确拒绝；训练运行检查不冒充模型精度提升。

实际执行日志与整理前后默认模型哈希保存在：

`E:/MCS_QT_Data/analysis/recognition_workflow_cleanup_20261119/`

最终串行全量回归3278项及6项子测试通过，37条既有数值／优化警告；相关129项回归通过。
编译和CI所用的致命错误静态检查通过。226张原图的默认识别区间与整理前回放一致，
评分函数与上传基线的语法树相同，默认模型和注册文件哈希未改变。

一次较早的全量运行中，Windows进程锁回收测试失败；该文件独立23项及最终串行全量重跑通过。
未修改设备锁实现或弱化其校验，原失败日志保留。本次运行检查只验证工程流程，不代表模型精度提升。
