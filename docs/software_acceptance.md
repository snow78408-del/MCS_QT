# 软件基线与验收

软件基线绑定实际源码、环境和测试结果；现场验收另行记录。源码快照允许保留尚未提交的研究工作，不能把 dirty 快照称为已发布版本，也不自动提交、打标签或上传。

## 保存和恢复基线

Windows 在项目根目录使用 `.venv`。输出路径必须在源码目录之外且尚不存在：

```powershell
.\.venv\Scripts\python.exe tools/release_baseline.py create E:/MCS_QT_Data/releases/baseline_<唯一编号>.zip
.\.venv\Scripts\python.exe tools/release_baseline.py verify E:/MCS_QT_Data/releases/baseline_<唯一编号>.zip
```

快照包含 Git 管理或未忽略的 backend、frontend、tests、tools、docs、工作流与根目录构建文件，以及 tests/fixtures 中的测试图片；记录 HEAD、脏工作区状态、逐文件 SHA256、Python 和实际安装包版本。未跟踪源码也包含，已删除文件不复活。运行数据、本地配置、视频、模型权重和厂商 SDK 不包含。生成前须检查源目录没有误放的敏感信息。并发编辑检测失败时重新生成，不覆盖既有包。

恢复时先 verify，再解压到新目录；使用其中 `source/` 创建 `.venv`，按 `requirements.lock` 安装基础环境。manifest 的 packages 用于核对实际环境差异，研究可选依赖按项目对应 extra 安装；本地驱动和实验数据需独立恢复。快照本身不是包含全部外部依赖的离线安装包。

基线旁保存完整 pytest 日志、JUnit XML、下面的现场记录和相应实验/标定编号。测试期间不要修改源码；基线生成后核对测试所用代码没有变化。发布前仍须审查 diff，将生产代码、离线研究、实验文档分批整理提交，避免把整个脏工作区直接作为正式发布。

## 离线验收

使用临时测试数据目录和模拟设备，Qt 使用 offscreen。完整命令：

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv\Scripts\python.exe -m pytest -q --junitxml=E:/MCS_QT_Data/releases/<唯一编号>/pytest.xml
```

| 场景 | 自动化证据 | 通过标准 |
|---|---|---|
| 停泵连续失败/通信异常 | `tests/test_safety_supervisor.py` | 未确认前保持锁存；继续重试；确认后仍不得自动恢复运行 |
| 双通道部分写入失败 | `tests/test_pump_parameter_write.py` | 停止两路、记录回滚、不自动恢复泵送 |
| 停止/暂停与启动、重试并发 | `tests/test_pump_interaction_flow.py` | 废止旧生命周期，迟到结果不得恢复 RUNNING |
| 相机重连与互斥 | `tests/test_camera_device_lock.py` | 失败释放锁、成功仍保持独占；不等同于真实断线闭环验收 |
| 标定窗口判定拆分 | `tests/test_calibration_time_gates.py`、`tests/test_plant_calibration_experiment.py` | 保持采集时间、样本数、稳定时长与漂移门槛 |
| 脏工作区复现与损坏检测 | `tests/test_release_baseline.py` | 恢复实际修改和未跟踪源码，拒绝篡改及路径越界 |
| 历史采集计划安全约束 | `tests/test_requested_step_campaign.py`、`tests/test_regime_start_campaign.py` | 用 `tests/campaign_fixtures.py` 在临时目录生成仿真输入；独立固定档位和预算，验证真实校验器，不读取 output 中的历史实验文件 |

任何失败都保留日志及原因，不通过缩减测试范围宣称全量通过。CI 上传 JUnit 和覆盖率文件；覆盖率总门槛不代表安全路径已充分验收。

## 当前设备现场记录（待执行模板）

此文档不授予自动操作设备的权限，也不代表已经完成以下现场验收。安排有现场人员的专门轮次，使用当前芯片及安全工况；先确认可独立停泵。每个场景分别填写：

- 基线包 SHA256、Git HEAD/dirty、时间、操作员、设备/固件、SDK、配置与标定哈希。
- 前置状态、故障注入方式、命令编号及单调时间戳、实际状态和泵回读、人工观察、日志路径。
- 停泵确认耗时、是否发生迟到写入/意外重启、通过/失败/未执行及原因。

| 场景 | 必须观察的结果 | 当前状态 |
|---|---|---|
| Q1 写入后 Q2 超时/校验失败 | 两通道停机与回滚有证据；不得自动重启 | 未执行 |
| 停泵前三次不确认 | 界面不显示已安全停止；持续重试并记录最终结果 | 未执行 |
| 相机断线、恢复 | 无效/过期结果不参与控制；按既定超时保护；恢复不绕过门控 | 未执行 |
| 启动/调流期间暂停或停止 | 旧命令结果不恢复运行；暂停解除不自动泵送 | 未执行 |
| 控制异常、窗口退出 | 安全停泵得到确认，后台退出及日志落盘完整 | 未执行 |

## 调度服务拆分边界

本轮将纯标定窗口计算移至 `backend/orchestrator/calibration_windows.py`。原私有入口保留兼容，公开接口、锁、时钟、队列和硬件事务顺序保持不变。

后续按独立变更逐步提取标定会话、控制命令事务和采集会话；每次拆分先用现有并发回归固定行为，再跑全量测试。不得为了减少文件行数，把锁保护下的状态复制到另一个无同步对象中。
