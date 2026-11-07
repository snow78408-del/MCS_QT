# 端点精度优化与新时段人工验收

`backend/vision/endpoint_shadow.py`提供离线端点残差修正，不注册到实时检测器，
不授予物相、标尺或控制资格。模型使用两侧局部像素块预测端点偏移，单端最多8 px。
端点越界、反序、移动超限或相邻对象重叠时保留原值；冲突回退传播至无重叠。
不新增、删除、拆分或合并候选，不能据此声称漏检/误报改善。

2026-11-07开发评估覆盖旧标注125个完整滴中可匹配的107个对象。
按流量组留出，并在同一开发集上挑选正则强度；因此不是独立验收。
条件长度MAE从5.660降到5.051 px，P95从13.350降到12.492 px；
单端点MAE从4.016降到3.390 px，P95从9.205降到7.768 px。
原来的5个误报、18个漏检另外保留，不能从匹配误差表消失。
新图可能达不到这些结果；即使重复性良好也不能代替独立微米标尺。

## 冻结新样本

```powershell
.\.venv\Scripts\python.exe tools/endpoint_precision_review.py build `
  --previous <merged-review-directory> `
  --geometry <geometry-results.json> `
  --tuning <vision-tuning.json> `
  --model <shadow_endpoint_model.npz> `
  --output <new-review-directory>
```

七档每档45、105、205、285秒共28张，按预定时间选取，不按候选好坏筛图。
核对与已有人工标注不重复且至少相隔3秒，随机顺序显示原扶正条带，初始无算法框。
该批来自相同已记录会话，曾有其他全程扫描，不是新成像条件或完全未接触的数据集。
它们的新人工答案未用于当前模型训练；后续如再拿答案调参，则需另留验收集。

`freeze.json`锁定模型、代码、参数、对应关系、空白答案和页面哈希。
模型和两套预测在标注前固定；`key_keep_closed.json`不在标注页展示。
此页复用原`strip_endpoint_review.html`，标注/备注/不确定/无完整滴和JSON下载方式相同。

## 导入与评分

```powershell
.\.venv\Scripts\python.exe tools/endpoint_precision_review.py score `
  --package <frozen-review-directory> `
  --answers <downloaded-answers.json> `
  --output <new-score-directory>
```

评分先核对冻结文件、代码及原图哈希，再用原标注契约校验所有图片和端点。
拒绝未完成的标注，不把不确定/截断对象当作完整滴真值；排除数可由图片总数与
`scored_images`核对。IoU≥0.5一对一匹配，分别报告TP/FP/FN、长度MAE/P95和
端点MAE/P95。评分不执行训练、不用新答案选择参数，也不自动打开实机控制权限。

实现回归覆盖冲突传播、错误模型、端点有限性/边界、灰度偏置、等长整体偏移、
冻结包变更拒绝和人工评分不训练等情形。大媒体及模型保存在实验数据目录，不提交源码库。
