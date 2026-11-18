# 七档随机基础实验

本轮采用水相Q2=20 μL/min，油相Q1为30、40、50、60、70、80、90 μL/min，每个正式点观察180秒。随机种子20261116产生目标顺序50、90、60、80、70、40、30。每个补液块从60/20参考点开始，再测最多两个目标，参考点也观察180秒。

| 补液块 | 正式观察点Q1，Q2均为20 | 油量预算上界μL | 水量预算上界μL |
| --- | --- | --- | --- |
| 0 | 60参考、50、90 | 861.25 | 256.25 |
| 1 | 60参考、60、80 | 780.75 | 235.75 |
| 2 | 60参考、70、40 | 691.00 | 246.00 |
| 3 | 60参考、30 | 394.25 | 174.25 |

上表使用每次事务预留30秒、结束停机预留30秒。每块按本轮确认的真实可用液量重新预检。块内跨大档位时经过中间步进，相邻变化最多10 μL/min且最多为前档25%，中间步进完整记录停泵、写入、回读及重启，正式观察时长为0秒。补液块共11个180秒观察点，纯观察33分钟。

使用项目`.venv\Scripts\python.exe`。现场模板需要当前芯片身份、私库上下文、原图、两条内壁、流向、静态参考斑点、相机标识与成像参数、泵串口、可用液量。保留当天确认记录。模型预检会加载默认YOLO/CNN/DINO、校验权重，并在当前参考原图上实际执行一次候选检测和批量复核，随后输出调用记录。

在主软件建立本片私库，或通过已有命令建立并取得`context_key`。

```powershell
.venv\Scripts\python.exe tools/manage_model_library.py create-private --context <本片context.json>
```

以填写好的现场模板生成计划。`--output`使用新目录。

```powershell
.venv\Scripts\python.exe tools/plan_random_chip_survey.py --template <现场模板.json> --context-key <本片context_key> --seed 20261116 --targets 30 40 50 60 70 80 90 --reference 60 --online-identification --channel-width-um 50 --channel-depth-um 50 --output <本轮计划目录>
```

每块分别执行计划预检，实际运行增加`--live`。宽度和深度按当前芯片声明填写，上述50×50μm沿用已讨论的几何条件。

```powershell
.venv\Scripts\python.exe tools/run_fixed_q2_survey.py --plan <本轮计划目录/block_00.json>
.venv\Scripts\python.exe tools/run_fixed_q2_survey.py --plan <本轮计划目录/block_00.json> --live
```

预检不访问相机或泵。实机启动先取得设备锁、确认初始停泵状态、配置并回读相机参数，再验证原图存储、当前通道注册和初始泵参数。在线观察器在泵启动前接入同一采集流。转档时使上一工况的待反馈结果失效，重启回读完成后开始新工况计时。

相机原始帧经过已有20Hz PNG存储路径，在线YOLO/CNN使用完全相同的20Hz帧时隙，候选检测在有界后台队列中执行。队列替换数和硬件缺帧数进入记录，可据此评估采集与候选处理覆盖。控制周期沿用10秒完整周期预算，在第1秒结束控制采样、批量复核最多5张分布于采样窗口的图像。基础实验执行计划内流量，保存本片辨识数据。`capture_intent='online_identification'`登记数据为`pending_review`，相关工况无需预先拥有合格测量训练标签。

每块保存以下结果。

- `effective_plan.json`保存实际使用的配置，`model_preflight.json`保存启动前实际模型调用。
- `frame_manifest.ndjson`与`frames/`保存原图时间戳及20Hz原图，过渡阶段单独标记。
- `online/recognition_models.json`保存权重哈希、当前几何与条件换算。
- `online/online_candidates.ndjson`保存逐帧候选、工况及是否进入控制采样。
- `online/online_measurements.ndjson`保存实际复核的逐候选意见、端点、尺寸、离群处理、采集与完成时间。
- `online/review_source_frames/`保存每张实际复核原图，记录绑定图像文件SHA256。
- `online/online_periods.ndjson`保存实际采样窗口和完整控制周期时间边界。
- `commands.ndjson`、`session_summary.json`保存实际流量、事务结果、180秒观察完成状态、耗液与最终停泵确认。

创建输出目录下的`STOP`文件或按终端Ctrl+C会结束本轮，沿用既有停泵确认并保留部分记录。每个零时长中间步进前也检查停止和采集错误。每块完成后先核对`stop.verified`，补液后更新下一块的真实可用量并重新预检。

新芯片、移动视野或改变曝光／增益后，使用当前原图核对内壁、流向、遮挡、目标相位及完整两端。采集完成后逐档核对误检、漏检和尺寸误差，合格尺寸再用于本片模型适配和独立验证。原图、候选和未决状态均保留供复盘。
