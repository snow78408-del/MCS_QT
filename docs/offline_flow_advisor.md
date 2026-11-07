# 离线选流量原型

`tools/offline_flow_advisor.py` 将条件候选分布和现有短期预测接入同一离线接口。它不连接泵/相机，不修改生产代码。当前仅支持已登记的26日测量域、Q1=70、Q2=20/25。

准备数据：

```powershell
.venv\Scripts\python.exe tools\offline_flow_advisor.py prepare --root <实验根目录> --output <新目录>
```

每段固定10个时点抽样，共160张原图并核对哈希，输出`image_state_samples.json`。参考外观范围取非验证6轮的观察最小最大值；对比度和清晰度指标是整图描述，不是质量验收或物理状态分类。未测量的管壁配准、切割位置、流态标签明确留空。

查询文件示例（同一已登记域的历史回放，不代表当前硬件）：

```json
{
  "domain": "new_chip_20261026_01",
  "target_px": [65, 70],
  "window": "tail"
}
```

可添加`current_image`原图绝对路径。没有图或外观越出参考范围时仍显示历史候选比较，但不给首选设置。不同测量域不返回候选。外观在范围内也不能确认芯片物理状态相同。

```powershell
.venv\Scripts\python.exe tools\offline_flow_advisor.py query --bundle <bundle.json> --request <request.json> --output <新result.json>
```

要同时预测当前正在进行的阶跃，提供`pre_bins`（切换前30个10秒箱）、`completed_bins`（当前已完成箱）、`q_before`和`q_current`；四项必须一起提供。缺测保留null。输出的10/30/60秒预测属于当前阶跃，不能解释为尚未执行的新候选流量的响应。

候选排序按目标区间在历史检出分布中的比例，并给出跨块最小最大比例、检测覆盖率。它是观测条件比较，不是未来合格率保证；跨块范围不是置信区间。Q1未扫到的其他值不插值补出。单位仍是轴向像素滴长，不接受未标定的物理直径目标。

分布使用已有全部26日数据，包括验证轮，因此整体原型是回顾性开发。原预测参数仍保持此前训练隔离；不得把两者组合后宣称新增独立验证通过。
