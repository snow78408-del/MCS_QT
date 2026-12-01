# MCS_QT 全仓模块疏导与三篇论文资产地图

> 本文用于**在不删除任何已有平台/UI/实验代码的前提下**，把 `MCS_QT` 仓库中 15 万+ 行代码按职责分层疏导，明确哪些属于长期复用的桌面平台、哪些是三篇论文共享的通用底座、哪些分别归属 `sjr1` / `sjr2` / `sjr3` 论文分支，以及哪些属于历史研究沉淀。

## 一、平台总分层

```text
MCS_QT/
├── frontend/                     # [桌面平台层] PySide6 UI 页面、实时监控、参数与私库交互（完整保留）
├── backend/
│   ├── pump_hardware/            # [通用硬件层] TS 注射泵 1200/8/E/1 协议、停启事务与 5 阶段单调时标
│   ├── vision/                   # [通用视觉层] 相机适配、管壁扶正、柱塞几何、YOLO/CNN/端点/DINO 识别、物理计量 v2
│   ├── campaign/                 # [通用实验底座·新建] 统一安全会话、基线/漂移/补液门禁、4 套标准实验模板与审计包
│   ├── orchestrator/             # [桌面编排层] 主软件线程、队列、监控状态机与在线活动封装（完整保留）
│   ├── pid_control/              # [控制算法层] PI/PID、常规 MPC、重启残差 MPC、自适应预测与模型库
│   └── disturbance_model/        # [扰动预测层] 扰动数据采集、训练与预测（保留备用）
├── tools/                        # [实验与离线工具层] 含通用标定/安装工具与历史专项脚本（不删，按需复用）
├── tests/                        # [自动化回归层] 覆盖平台、硬件 mock、视觉、控制与实验底座
└── docs/                         # [文档层] 见 docs/INDEX.md 导航
```

## 二、三篇论文与分支资产归属（均共享同一平台与通用底座）

| 分支 | 论文定位 | 优先依托的核心代码资产 | 通用底座共用部分 |
| --- | --- | --- | --- |
| **`sjr`**（主干底座） | 平台主干与三篇共用基线 | 完整桌面软件 + 通用硬件/视觉/计量/实验内核 | 全部通用模块 |
| **`sjr1`**（第一篇 · 主攻 *Nature Communications*） | 跨芯片/跨流体的测量质量感知少标定控制与可信拒识视觉 | `backend/vision/yolo_recognition.py`, `object_size_review.py`, `ablation_diagnostics.py`, `backend/pid_control/model_library/goal_calibration_design.py`, `steady_local_structure.py`, `paired_mpc.py`, `tools/benchmark_quality_calibration.py` | 物理计量 v2、`backend/campaign/`（`sealed_scan` & `paired_closed_loop`） |
| **`sjr2`**（第二篇 · *Lab on a Chip* / 控制顶刊） | 廉价停启注射泵的重启恢复残差 MPC 与 BOCPD 长时自愈 | `backend/pid_control/restart_response.py`, `restart_identification.py`, `predictive_feedback.py`, `adaptive_predictive.py`, `backend/pid_control/model_library/change_detection.py`, `tools/fit_restart_response.py` | 物理计量 v2、`backend/campaign/`（`isolated_restart` & `long_horizon_watch`） |
| **`sjr3`**（第三篇 · *Lab on a Chip* / *Anal. Chem.*） | 二维油水等直径流形、低耗油三级优先级 MPC 与功能微滴/包封 | `backend/pid_control/mpc.py`, `backend/pid_control/model_library/local_transition_goal.py`, `differentiated_dynamics.py`, `backend/vision/bead_counter.py`, `tools/benchmark_mpc_priorities.py` | 物理计量 v2、`backend/campaign/`（`sealed_scan` 2D 网格 & `paired_closed_loop`） |

## 三、开发与提取约定（防继续膨胀）

1. **只保留、不硬拆旧 UI**：`frontend/qt_app.py`、`backend/orchestrator/service.py` 与 `tools/` 历史脚本全部原样保留，保证桌面平台开箱即用。
2. **新实验统一走 `backend/campaign/`**：后续面向三篇论文的新实机脚本不再互相 `from tools.xxx import ...`，而是编写简短的协议 JSON 或控制器适配器接入 `backend/campaign/`。
3. **公共修复先落主干或同步三分支**：凡属于物理计量、视觉预处理修复、泵事务安全的改进，保持向后兼容，供 `sjr1`/`sjr2`/`sjr3` 共同受益。
