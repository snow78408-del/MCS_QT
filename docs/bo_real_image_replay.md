# 真实原图到BO成功判定的离线核查

`tools/replay_bo_measurement.py`只读原图、人工端点、几何和已保存识别配置。
不创建相机、串口或orchestrator实例，不调用`start_optimization()`，不改写用户配置。

```powershell
.\.venv\Scripts\python.exe tools/replay_bo_measurement.py `
  --review <merged-review-directory> `
  --geometry <geometry-results.json> `
  --capture-summary <capture-completion.json> `
  --tuning <vision-tuning-parameters.json> `
  --output <new-audit-directory>
```

人工复核目录包含`merged_sources.json`、`merged_answers.json`，顺序和ID必须一致。
逐张核对原图SHA256，未确定图片不参与真值评分；完整滴按IoU≥0.5全局一对一匹配。
这是开发标注复核，不是未使用过的新测试集。

两条路径共用生产`detect_rectified_generation_plugs()`入口：

- `saved_config_diagnostic`：读取并按现有兼容规则解码保存参数；
- `reviewed_phase_diagnostic`：显式反相并改用`transverse_bounded`及0.12支撑阈值，
  仅作当前成像批次的影子诊断，不自动写入线上。

二者均使用人工复核阶段的固定壁线和像素截面声明，不能当作生产管壁定位验证。
微米值是50×50 μm通道模型估计，全部输出保留`physical_scale_validated=False`。
这条诊断链没有执行线上完整标尺/位置资格闸门，不代表当前实机已允许使用其输出。

时序核查每档0–299秒各取每秒第一张已保存原图，每10张形成一个代理评估周期，
再使用orchestrator真实窗口汇总和BO真实成功门槛。空采样帧表示测量证据缺失，
不推断没有成滴；周期内缺帧会使该代理周期无效。计数是候选测量数，不声称独立液滴数。
有效原候选比例也不能检测“算法把液丝认成滴”的语义错误。

每3个不重叠周期构成评估窗口，3个连续窗口通过仅记为**诊断点资格**。
它不是完整实机控制周期回放、不是实际BO寻优或MPC验证；不为BO新建议的流量
编造录像响应，也不跨采集块、补液或流量档位拼接。若固定流量观测缺少必要证据，
就保留未知，不宣称目标不可达。

报告主要输出：人工帧逐项匹配、源图SHA256、每秒候选、时序门槛原因和参数快照。
`summary.json`记录输入及相关实现文件的哈希并核对处理前后未变化。
