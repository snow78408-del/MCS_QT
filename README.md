# microfluidic_control_system

微流控液滴控制系统。桌面界面使用 PySide6（Qt 6），项目按职责拆成 `frontend/` 与 `backend/`，顶层 `run.py` 是统一启动入口。

桌面默认识别采用YOLO、CNN与DINO组合。训练权重保存在用户数据目录，独立于源码和安装包；
使用项目虚拟环境执行`tools/install_default_recognition.py --bundle <经过验证的bundle.json>`安装默认模型。
软件在后台按当前内壁定位运行模型，同帧孤立尺寸保留原始记录并从控制尺寸统计中单独排除。
算法、模型绑定和离群规则见[视觉模块](backend/vision/README.md)。

参数页可选择 PI/PID 或 **MPC 液滴尺寸预测控制**。MPC 使用独立验证通过的动态标定，联合约束 Q1/Q2 并滚动优化尺寸；使用方式与验证边界见 [液滴尺寸 MPC](docs/diameter_mpc.md)。

## 目录结构

```text
microfluidic_control_system/
├── run.py
├── pyproject.toml
├── requirements.txt
├── frontend/
└── backend/
    ├── vision/
    ├── pid_control/
    ├── pump_hardware/
    └── orchestrator/
```

## 启动方式

默认启动前端界面：

```bash
python run.py
```

界面采用 Qt 原生组件、信号槽、线程池和定时器；基础参数、视频源、初始化、运行监控与系统状态均通过左侧导航访问。

“相机识别与读写”页面会扫描海康、GenTL、Basler、大恒、FLIR、Allied Vision 和 OpenCV 相机后端，并对曝光、增益、帧率与分辨率执行写入回读。“泵机识别与读写”页面使用当前 TS 注射泵的 1200/8/E/1 协议，通过 RSS/RSE/RSP 确认泵机身份、读取各通道状态，并用 WSS/WSP/WSE 安全写入、回读校验和停泵。

相机参数测试会同步采集并显示测试帧，可直接在画面上拖拽框选 ROI。相机发现、打开、参数下发、回读和取帧过程写入用户数据目录的 `logs/runtime_*.log`，也可从相机页面导出日志。Windows 默认数据目录为 `E:/MCS_QT_Data`，存放配置、实验、标定、缓存和日志；可用 `MCS_DATA_DIR` 显式指定数据目录。

实时运行采用解耦流水线：相机采集、预览、采样和分析使用独立的有界队列；过期预览帧允许丢弃。系统分别报告硬件帧号缺口、采集 FPS、处理 FPS、有效控制周期和处理替换数，不预设或宣称未经台架验证的帧率。PID 的周期、超时、新鲜度与跟踪预测使用单调时钟。

也可以显式启动：

```bash
python run.py frontend
```

独立运行视觉流水线：

```bash
python run.py vision --video input.mp4
python run.py vision --camera 0
```

`vision` 后面的参数会继续传给 `backend/vision/run_vision.py`。

## 环境配置

项目运行、测试和开发脚本统一使用项目 `.venv` 中的 Python。Windows：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe run.py
```

Linux/macOS 创建环境后使用 `.venv/bin/python`；以下简写 `python` 的示例仅在已确认激活项目虚拟环境后使用。

`requirements.lock` 用于可复现安装；`requirements.txt` 保留为宽松的直接依赖说明。工业相机厂商 SDK、GenTL Producer 和驱动属于可选的设备依赖，必须按对应厂商版本安装，纯文件视觉模式不要求安装它们。

## 安全和测量前提

“基础参数”页的像素标定 JSON 可以留空，用户仍可进入视频步骤进行预览；但闭环运行必须选择带版本、日期、倍率、视野、标定图像哈希和不确定度的像素标定 JSON。未标定比例只允许预览，实验前检查和 PID 启动会拒绝闭环。泵回读被明确标记为“设备参数换算值”，不是物理流量。称重/流量传感器校准、泵物理响应延迟和目标帧率必须在具体硬件上测量后才能形成实验结论。

完整状态矩阵、标定格式、延迟采集点和故障注入验收方法见 [`docs/safety_and_measurement.md`](docs/safety_and_measurement.md)。

安装为命令行工具后也可运行：

```bash
python -m pip install -e .
microfluidic-control
```

只需核心功能时可安装 `python -m pip install -e .`；使用 GenTL/Harvester 时安装 `python -m pip install -e ".[industrial-camera]"`。版本标签会通过 `package` 工作流生成 wheel 和源码包；厂商驱动及 SDK 不会打包进项目制品。

## 子目录职责概览

- `frontend/`：前端用户交互页面与状态展示层。
- `backend/vision/`：图像识别与统计输出。
- `backend/pid_control/`：PID 反馈控制逻辑（当前仅保留平均直径反馈链路）。
- `backend/pump_hardware/`：泵硬件连接、下发与停机控制。
- `backend/orchestrator/`：后端主流程耦合与状态调度入口。

## 软件版本与验收

[软件基线与验收](docs/software_acceptance.md)提供未提交源码快照、完整性校验、离线回归及当前设备现场记录模板。软件测试通过不等同于硬件验收完成。

## 实验验证记录

- [六组Q1设计的数据冻结与初评](docs/q1_design_initial_review.md)：核验六组流量与停泵身份、5Hz固定网格候选复算、末窗响应和预声明目标带；不代替测量验收或验证轮预测冻结。

- [端点盲复核与实验信息量核查](docs/endpoint_experiment_audit.md)：固定原图匿名重复、传感器到条带轴向误差转换、补液轮次混淆与用液预算核对；人工精度验收待完成。

- [物理结构响应与可辨识性优化](docs/physics_response_lab.md)：流量比/总流量、稳定一阶或两级惯性按日期隔离评估；修正静态流量支持的仿射判断。新候选未改善历史预测，保留原模型。

- [跨领域模型离线验证](docs/foundation_research.md)：DINOv2难例与特征差异、ARX/NARX/Chronos预测对比、SAM 2提示标注与人工复核；不改变生产测量或控制授权。
- [跨日期响应、停启对照与采样相位离线审计](docs/response_transfer_audit.md)：统一原图重测、整块预测隔离与事前基线比较，不连接硬件。
- [2026-09-19 周期液滴离线复算与使用边界](docs/archive/offline_flow_review_20260919.md)：修复相位平均越界，保留速度混叠候选与异常窗口，附旧结果审计。
- [2026-09-07 泵机与相机实机读取验证](docs/archive/live_hardware_validation_20260907.md)：偶校验通信、12 秒采集、帧号缺口及待验证事项。
- [2026-09-07 背景纹理误检离线验证](docs/archive/background_texture_validation_20260907.md)。
