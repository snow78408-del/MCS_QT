from __future__ import annotations

import base64
from collections import deque
import json
import math
import multiprocessing as mp
import shutil
import sys
import threading
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QLockFile, QObject, QPoint, QRect, QRunnable, QSize, Qt, QThread, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QCloseEvent, QFont, QFontDatabase, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout,
    QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QInputDialog, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSpinBox,
    QSplitter, QStackedWidget, QStyle, QToolButton, QVBoxLayout, QWidget)

from backend.orchestrator import BayesianOptimizationConfig, OrchestratorService
from backend.orchestrator.models import SystemConfig, validate_control_batch
from backend.vision.calibration import CalibrationRecord, load_calibration
from backend.pid_control import PlantCalibrationExperimentConfig
from backend.pid_control.calibration import load_plant_calibration, PlantCalibrationRecord
from .config import (
    APP_TITLE,
    DEFAULT_BO_Q1_RANGE,
    DEFAULT_BO_Q2_RANGE,
    DEFAULT_CONTROL_INTERVAL_MS,
    DEFAULT_REFRESH_INTERVAL_MS,
    MAX_CONTROL_INTERVAL_MS,
    MIN_CONTROL_INTERVAL_MS,
)
from .runtime_logging import create_runtime_logger
from .settings_store import FrontendSettingsStore
from .vision_tuning import TuningWindow, _validate_tuning_configs
from .vision_tuning_store import TuningLoadStatus, VisionTuningSettingsStore
from .paths import ensure_user_subdir
from .pid_replay import PIDReplayDialog


def jsonable(value):
    if value is None:
        return None
    if is_dataclass(value):
        return {k: jsonable(v) for k, v in asdict(value).items()}
    if hasattr(value, "value"):
        return value.value
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


class WorkerSignals(QObject):
    succeeded = Signal(object)
    failed = Signal(object)
    finished = Signal()


class Worker(QRunnable):
    def __init__(self, task: Callable[[], object]):
        super().__init__()
        self.task, self.signals = task, WorkerSignals()

    @Slot()
    def run(self):
        try:
            self.signals.succeeded.emit(self.task())
        except Exception as exc:
            self.signals.failed.emit(exc)
        finally:
            self.signals.finished.emit()


def set_button_role(button: QPushButton | QToolButton, role: str) -> None:
    """Assign a semantic role consumed by the application stylesheet."""
    button.setProperty("role", role)


class CollapsibleSection(QWidget):
    def __init__(self, title: str, parent=None, *, expanded: bool = False):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.toggle = QToolButton()
        self.toggle.setCheckable(True)
        self.toggle.setChecked(expanded)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.toggle.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.toggle.setProperty("role", "section")
        self._title = title
        self.body = QWidget()
        self.body.setVisible(expanded)
        self.toggle.toggled.connect(self._set_expanded)
        layout.addWidget(self.toggle)
        layout.addWidget(self.body)
        self._update_text(expanded)

    def _set_expanded(self, expanded: bool) -> None:
        self.body.setVisible(expanded)
        self._update_text(expanded)

    def _update_text(self, expanded: bool) -> None:
        self.toggle.setText(("▾  " if expanded else "▸  ") + self._title)


class StatusModule(QWidget):
    """Compact key-metric view with opt-in full diagnostic text."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._text = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.summary = QLabel("等待数据…")
        self.summary.setObjectName("metricSummary")
        self.summary.setWordWrap(True)
        self.summary.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        layout.addWidget(self.summary, 1)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        self.details.setVisible(False)
        self.details.setMaximumHeight(170)
        layout.addWidget(self.details)
        self.toggle = QToolButton()
        self.toggle.setCheckable(True)
        self.toggle.setText("查看详情")
        self.toggle.setProperty("role", "link")
        self.toggle.toggled.connect(self._toggle_details)
        layout.addWidget(self.toggle, 0, Qt.AlignRight)

    def _toggle_details(self, checked: bool) -> None:
        self.details.setVisible(checked)
        self.toggle.setText("收起详情" if checked else "查看详情")

    def setPlainText(self, text: str) -> None:
        self._text = str(text)
        self.details.setPlainText(self._text)
        lines = [line.strip() for line in self._text.splitlines() if line.strip()]
        self.summary.setText("\n".join(lines[:6]) or "等待数据…")

    def toPlainText(self) -> str:
        return self._text


class HealthCard(QFrame):
    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("healthCard")
        self.setProperty("health", "idle")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(6)
        header = QHBoxLayout()
        title_label = QLabel(title)
        title_label.setObjectName("healthTitle")
        self.badge = QLabel("等待")
        self.badge.setObjectName("healthBadge")
        header.addWidget(title_label)
        header.addStretch()
        header.addWidget(self.badge)
        self.detail = QLabel("尚无状态数据")
        self.detail.setObjectName("healthDetail")
        self.detail.setWordWrap(True)
        layout.addLayout(header)
        layout.addWidget(self.detail)

    def set_status(self, status: str, badge: str, detail: str) -> None:
        self.setProperty("health", status)
        self.badge.setText(badge)
        self.detail.setText(detail)
        self.style().unpolish(self)
        self.style().polish(self)


class StatusPoller(QObject):
    snapshotReady = Signal(object)
    failed = Signal(object)
    finished = Signal()

    def __init__(self, fetch: Callable[[], object], interval_ms: int, blocking_fetch: bool = False):
        super().__init__(); self.fetch=fetch; self.interval_s=max(0.05,int(interval_ms)/1000.0); self.blocking_fetch=blocking_fetch; self._stop=threading.Event()

    @Slot()
    def run(self):
        try:
            while not self._stop.is_set():
                started=time.monotonic()
                try: self.snapshotReady.emit(self.fetch())
                except Exception as exc: self.failed.emit(exc)
                if self.blocking_fetch: continue
                remaining=self.interval_s-(time.monotonic()-started)
                self._stop.wait(max(0.0,remaining))
        finally: self.finished.emit()

    def stop(self): self._stop.set()


class Page(QWidget):
    def __init__(self, app: "FrontendApp"):
        super().__init__()
        self.app = app

    def on_show(self): pass
    def on_hide(self): pass

    @staticmethod
    def field(form, label, value=""):
        edit = QLineEdit(str(value)); form.addRow(label, edit); return edit

    @staticmethod
    def number_field(
        form: QFormLayout,
        label: str,
        value: float,
        minimum: float,
        maximum: float,
        *,
        decimals: int = 2,
        suffix: str = "",
        integer: bool = False,
    ) -> QDoubleSpinBox | QSpinBox:
        if integer:
            spin = QSpinBox()
            spin.setRange(int(minimum), int(maximum))
            spin.setValue(int(value))
        else:
            spin = QDoubleSpinBox()
            spin.setDecimals(decimals)
            spin.setRange(float(minimum), float(maximum))
            spin.setValue(float(value))
            spin.setSingleStep(10 ** -min(decimals, 3))
        spin.setAccelerated(True)
        spin.setKeyboardTracking(False)
        if suffix:
            spin.setSuffix(f" {suffix}")
        form.addRow(label, spin)
        return spin

    @staticmethod
    def summary_box(title: str) -> tuple[QGroupBox, QVBoxLayout]:
        box = QGroupBox(title)
        layout = QVBoxLayout(box)
        layout.setSpacing(10)
        return box, layout


class RoiImageLabel(QLabel):
    roiChanged = Signal(float, float, float, float)
    wallLinesChanged = Signal(object)

    def __init__(self):
        super().__init__("完成相机测试后，可在测试帧上拖拽选择 ROI")
        self.setAlignment(Qt.AlignCenter); self.setMinimumSize(520,300)
        self.setStyleSheet("background:#080c12;color:#94a3b8;border:1px solid #334155;border-radius:6px")
        self._source=QPixmap(); self._start=QPoint(); self._selection=QRect(); self._dragging=False; self._line_candidates=[]; self._selected_line_ids=[]; self._line_click_tolerance=24.0

    def set_image(self, data: bytes):
        image=QImage.fromData(data)
        if image.isNull(): raise ValueError("测试帧图像无法解析")
        self._source=QPixmap.fromImage(image); self._selection=QRect(); self.update()

    def set_hough_lines(self,candidates,selected=None):
        self._line_candidates=[dict(line) for line in (candidates or [])]
        selected=list(selected or []); self._selected_line_ids=[]
        for chosen in selected:
            best=None; best_score=1e9
            for line in self._line_candidates:
                direct=sum(abs(float(line.get(k,0))-float(chosen.get(k,0))) for k in ("x1","y1","x2","y2")); reverse=abs(float(line.get("x1",0))-float(chosen.get("x2",0)))+abs(float(line.get("y1",0))-float(chosen.get("y2",0)))+abs(float(line.get("x2",0))-float(chosen.get("x1",0)))+abs(float(line.get("y2",0))-float(chosen.get("y1",0))); score=min(direct,reverse)
                if score<best_score: best,best_score=line,score
            if best is not None and best_score<0.12: self._selected_line_ids.append(int(best.get("id",0)))
        self.update()

    def set_line_click_tolerance(self, pixels):
        self._line_click_tolerance=max(6.0,min(80.0,float(pixels)))

    def image_rect(self):
        if self._source.isNull(): return QRect()
        size=self._source.size(); size.scale(self.size(),Qt.KeepAspectRatio)
        return QRect((self.width()-size.width())//2,(self.height()-size.height())//2,size.width(),size.height())

    def paintEvent(self,event):
        super().paintEvent(event)
        if self._source.isNull(): return
        painter=QPainter(self); target=self.image_rect(); painter.drawPixmap(target,self._source)
        if not self._selection.isNull():
            painter.fillRect(self._selection,QColor(43,109,229,45)); painter.setPen(QPen(QColor("#38bdf8"),2)); painter.drawRect(self._selection)
        painter.setPen(QPen(QColor("#f97316"),4))
        for line in self._line_candidates:
            if int(line.get("id",0)) not in self._selected_line_ids: continue
            p1,p2=self._candidate_points(line,target); painter.drawLine(p1,p2)

    def mousePressEvent(self,event:QMouseEvent):
        target=self.image_rect()
        point=event.position().toPoint()
        # A fitted wall can lie on the first or last image row. Accept clicks
        # in the adjacent letterbox within the configured line tolerance.
        hit_target=target.adjusted(
            -int(self._line_click_tolerance),
            -int(self._line_click_tolerance),
            int(self._line_click_tolerance),
            int(self._line_click_tolerance),
        )
        if event.button()==Qt.LeftButton and hit_target.contains(point):
            self._start=self._clamp_to_image(point,target); self._selection=QRect(self._start,self._start); self._dragging=True; self.update()

    def mouseMoveEvent(self,event:QMouseEvent):
        if self._dragging:
            point=event.position().toPoint(); target=self.image_rect(); point.setX(max(target.left(),min(target.right(),point.x()))); point.setY(max(target.top(),min(target.bottom(),point.y())))
            self._selection=QRect(self._start,point).normalized(); self.update()

    def mouseReleaseEvent(self,event:QMouseEvent):
        if not self._dragging: return
        self._dragging=False; target=self.image_rect(); selected=self._selection.intersected(target)
        end=self._clamp_to_image(event.position().toPoint(),target); dx=end.x()-self._start.x(); dy=end.y()-self._start.y(); movement=(dx*dx+dy*dy)**0.5
        click_drag_limit=max(12.0,min(32.0,self._line_click_tolerance*1.25))
        if movement<=click_drag_limit and self._select_nearest_line(end): self._selection=QRect(); self.update(); return
        if selected.width()<5 or selected.height()<5: self._selection=QRect(); self.update(); return
        x0=(selected.left()-target.left())/target.width(); y0=(selected.top()-target.top())/target.height(); x1=(selected.right()-target.left()+1)/target.width(); y1=(selected.bottom()-target.top()+1)/target.height()
        self.roiChanged.emit(max(0,x0),max(0,y0),min(1,x1),min(1,y1)); self.update()

    @staticmethod
    def _candidate_points(line,target):
        width=max(1,target.width()-1); height=max(1,target.height()-1)
        return (
            QPoint(target.left()+int(round(float(line["x1"])*width)),target.top()+int(round(float(line["y1"])*height))),
            QPoint(target.left()+int(round(float(line["x2"])*width)),target.top()+int(round(float(line["y2"])*height))),
        )

    @staticmethod
    def _clamp_to_image(point,target):
        return QPoint(
            max(target.left(),min(target.right(),point.x())),
            max(target.top(),min(target.bottom(),point.y())),
        )

    def _select_nearest_line(self,point):
        target=self.image_rect()
        if not target.contains(point) or not self._line_candidates:return False
        def distance(line):
            p1,p2=self._candidate_points(line,target); ax=float(p1.x()); ay=float(p1.y()); bx=float(p2.x()); by=float(p2.y()); px=float(point.x()); py=float(point.y()); dx=bx-ax; dy=by-ay; denom=dx*dx+dy*dy
            t=0.0 if denom<=1e-9 else max(0.0,min(1.0,((px-ax)*dx+(py-ay)*dy)/denom)); return ((px-(ax+t*dx))**2+(py-(ay+t*dy))**2)**0.5
        line=min(self._line_candidates,key=distance)
        if distance(line)>self._line_click_tolerance:return False
        line_id=int(line.get("id",0))
        if line_id in self._selected_line_ids:self._selected_line_ids.remove(line_id)
        else:
            if len(self._selected_line_ids)>=2:self._selected_line_ids.pop(0)
            self._selected_line_ids.append(line_id)
        chosen=[{k:float(line[k]) for k in ("x1","y1","x2","y2")} for line in self._line_candidates if int(line.get("id",0)) in self._selected_line_ids]
        self.wallLinesChanged.emit(chosen)
        self.update()
        return True


class HoughParametersDialog(QDialog):
    parametersApplied = Signal(object)

    def __init__(self, values, validator, parent=None):
        super().__init__(parent)
        self._validator = validator
        self.setWindowTitle("霍夫直线识别参数")
        self.setModal(True)
        self.setMinimumWidth(410)
        layout = QVBoxLayout(self)
        hint = QLabel("调整完成后点击“应用并重新识别”。弹窗关闭后，再在完整测试图上选择管壁线。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        form = QFormLayout()
        self.fields = {}
        entries = (
            ("canny_low", "Canny 低阈值", values.get("canny_low", 35)),
            ("canny_high", "Canny 高阈值", values.get("canny_high", 100)),
            ("hough_threshold", "霍夫累加阈值（0=自动）", values.get("hough_threshold", 0)),
            ("min_line_length_percent", "最短线长度（图宽 %）", float(values.get("min_line_length_ratio", .55)) * 100),
            ("max_line_gap_percent", "最大间断（图宽 %）", float(values.get("max_line_gap_ratio", .16)) * 100),
            ("max_tilt_degrees", "最大倾斜角（°）", values.get("max_tilt_degrees", 33)),
            ("merge_distance_px", "相近线合并距离（px）", values.get("merge_distance_px", 4)),
            ("click_tolerance_px", "直线点击容差（px）", values.get("click_tolerance_px", 24)),
        )
        for key, label, value in entries:
            display = f"{value:g}" if isinstance(value, (int, float)) else str(value)
            edit = QLineEdit(display)
            self.fields[key] = edit
            form.addRow(label, edit)
        layout.addLayout(form)
        actions = QHBoxLayout()
        actions.addStretch()
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)
        apply_button = QPushButton("应用并重新识别")
        apply_button.clicked.connect(self._apply)
        actions.addWidget(cancel)
        actions.addWidget(apply_button)
        layout.addLayout(actions)

    def _apply(self):
        try:
            raw = {
                "canny_low": int(float(self.fields["canny_low"].text())),
                "canny_high": int(float(self.fields["canny_high"].text())),
                "hough_threshold": int(float(self.fields["hough_threshold"].text())),
                "min_line_length_ratio": float(self.fields["min_line_length_percent"].text()) / 100.0,
                "max_line_gap_ratio": float(self.fields["max_line_gap_percent"].text()) / 100.0,
                "max_tilt_degrees": float(self.fields["max_tilt_degrees"].text()),
                "merge_distance_px": float(self.fields["merge_distance_px"].text()),
                "click_tolerance_px": float(self.fields["click_tolerance_px"].text()),
                "max_lines": 32,
            }
            values = self._validator(raw)
        except (TypeError, ValueError) as exc:
            QMessageBox.warning(self, "霍夫参数错误", str(exc))
            return
        self.parametersApplied.emit(values)
        self.accept()


class ControlBatchDialog(QDialog):
    def __init__(self, app, parent=None):
        super().__init__(parent)
        self.app = app
        self.setWindowTitle("PID 采集与分析帧数")
        self.resize(520, 280)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        cfg = app.frontend_config
        self.capture_frames = QSpinBox()
        self.analysis_frames = QSpinBox()
        for widget, key in ((self.capture_frames, "control_capture_frames"), (self.analysis_frames, "control_analysis_frames")):
            widget.setRange(5, 64)
            widget.setSuffix(" 帧")
            widget.setValue(int(cfg.get(key, 5)))
        form.addRow("每周期采集帧数 N", self.capture_frames)
        form.addRow("每周期分析帧数 M", self.analysis_frames)
        layout.addLayout(form)
        hint = QLabel("采满 N 帧 → 分析末尾连续 M 帧 → 汇总本批液滴尺寸 → PID → 调泵。\n"
                      "M 不能大于 N；默认 5/5，可增加到 10/10 或更多。\n"
                      "保存后从下一批生效。有效液滴不足时保持流量；泵的最短调节间隔和响应等待仍生效。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        save = QPushButton("保存并启用批次控制")
        save.clicked.connect(self._save)
        layout.addWidget(save)

    def _save(self):
        capture, analysis = self.capture_frames.value(), self.analysis_frames.value()
        try:
            validate_control_batch(capture, analysis)
            self.app.orchestrator.configure_control_batch(capture, analysis)
        except (ValueError, RuntimeError) as exc:
            self.app.error("批次参数无效", str(exc))
            return
        self.app.save(control_batch_enabled=True, control_capture_frames=capture, control_analysis_frames=analysis)
        self.accept()


class ParameterPage(Page):
    def __init__(self, app):
        super().__init__(app); cfg = app.frontend_config
        layout = QVBoxLayout(self); layout.addWidget(app.title("基础参数", "设定控制目标与光学标定"))
        box = QGroupBox("参数设定"); form = QFormLayout(box)
        self.target = self.number_field(form, "目标液滴直径", cfg.get("target_diameter", 60), 0.01, 10000, decimals=2, suffix="μm")
        self.mag = self.number_field(form, "总放大倍率", cfg.get("magnification", 10), 0.01, 10000, decimals=3, suffix="×")
        self.pixel = self.number_field(form, "相机像元尺寸", cfg.get("camera_pixel_size_um", 6.9), 0.001, 1000, decimals=4, suffix="μm")
        self.interval = self.number_field(
            form,
            f"控制周期／批次最短间隔（最低 {MIN_CONTROL_INTERVAL_MS} ms）",
            int(cfg.get("control_interval_ms", DEFAULT_CONTROL_INTERVAL_MS)),
            MIN_CONTROL_INTERVAL_MS,
            MAX_CONTROL_INTERVAL_MS,
            suffix="ms",
            integer=True,
        )
        self.batch_button = QPushButton("PID 采集／分析帧数…")
        self.batch_button.clicked.connect(lambda: ControlBatchDialog(app, self).exec())
        form.addRow("按帧批次控制", self.batch_button)
        self.feedback_controller = QComboBox()
        self.feedback_controller.addItem("PI / PID 反馈", "PID")
        self.feedback_controller.addItem("MPC 液滴尺寸预测控制", "MPC")
        self.feedback_controller.setCurrentIndex(1 if cfg.get("feedback_controller") == "MPC" else 0)
        form.addRow("反馈控制器", self.feedback_controller)
        mpc_hint = QLabel("MPC 使用已通过独立动态验证的标定，联合规划两路流量；保存并重新初始化后生效。")
        mpc_hint.setWordWrap(True)
        mpc_hint.setObjectName("formHint")
        form.addRow("", mpc_hint)
        self.target_feedforward = QCheckBox("启用目标前馈（使用局部标定模型）")
        self.target_feedforward.setChecked(bool(cfg.get("target_feedforward_enabled", False)))
        self.disturbance_feedforward = QCheckBox("请求启用扰动前馈（需独立验证）")
        self.disturbance_feedforward.setChecked(bool(cfg.get("disturbance_feedforward_enabled", False)))
        form.addRow("前馈独立设置", self.target_feedforward)
        form.addRow("", self.disturbance_feedforward)
        def refresh_feedforward_selection():
            enabled = self.feedback_controller.currentData() == "PID"
            self.target_feedforward.setEnabled(enabled)
            self.disturbance_feedforward.setEnabled(enabled)
        self.feedback_controller.currentIndexChanged.connect(refresh_feedforward_selection)
        refresh_feedforward_selection()
        ff_hint = QLabel("保存并重新初始化后生效；与固定／自适应反馈模式独立。目标前馈仅用于标定范围内。\n"
                         "当前生成区尚无匹配输出单位的扰动前馈标定，勾选也不会绕过验证。")
        ff_hint.setWordWrap(True)
        ff_hint.setObjectName("formHint")
        form.addRow("", ff_hint)
        calibration_row=QWidget(); calibration_layout=QHBoxLayout(calibration_row); calibration_layout.setContentsMargins(0,0,0,0)
        self.calibration_path=QLineEdit(str(cfg.get("calibration_path",""))); calibration_button=QPushButton("选择…"); set_button_role(calibration_button,"secondary"); calibration_button.clicked.connect(self._browse_calibration)
        calibration_layout.addWidget(self.calibration_path,1); calibration_layout.addWidget(calibration_button); form.addRow("版本化标定 JSON（可选）",calibration_row)
        hint=QLabel("没有标定文件可留空；将使用像元尺寸÷放大倍率，仅允许预览，闭环控制前需补充标定 JSON。"); hint.setWordWrap(True); hint.setObjectName("formHint"); form.addRow("", hint)
        plant_row=QWidget(); plant_layout=QHBoxLayout(plant_row); plant_layout.setContentsMargins(0,0,0,0)
        self.plant_calibration_path=QLineEdit(str(cfg.get("plant_calibration_path",""))); plant_button=QPushButton("选择…"); set_button_role(plant_button,"secondary"); plant_button.clicked.connect(self._browse_plant_calibration)
        plant_layout.addWidget(self.plant_calibration_path,1); plant_layout.addWidget(plant_button); form.addRow("生成区 Q1/Q2 动力学标定（闭环必需）",plant_row)
        plant_hint=QLabel("未提供时可进行预览、泵测试、BO 和生成区标定，但禁止启动 PID 闭环；旧观察区标定也必须重新执行。"); plant_hint.setWordWrap(True); plant_hint.setObjectName("formHint"); form.addRow("",plant_hint)
        button = QPushButton("保存并进入相机配置"); button.clicked.connect(self.submit); form.addRow("", button)

        summary, summary_layout = self.summary_box("配置摘要")
        self.scale_summary = QLabel()
        self.scale_summary.setWordWrap(True)
        self.calibration_summary = QLabel()
        self.calibration_summary.setWordWrap(True)
        next_hint = QLabel("下一步将选择实时相机或本地视频，并完成测试取帧和 ROI 设置。")
        next_hint.setWordWrap(True)
        next_hint.setObjectName("formHint")
        summary_layout.addWidget(self.scale_summary)
        summary_layout.addWidget(self.calibration_summary)
        summary_layout.addSpacing(8)
        summary_layout.addWidget(next_hint)
        summary_layout.addStretch()
        content = QHBoxLayout()
        content.addWidget(box, 3)
        content.addWidget(summary, 2)
        layout.addLayout(content)
        layout.addStretch()
        for field in (self.target,self.mag,self.pixel,self.interval): field.valueChanged.connect(self._refresh_summary)
        self.calibration_path.textChanged.connect(self._refresh_summary)
        self.plant_calibration_path.textChanged.connect(self._refresh_summary)
        self._refresh_summary()

    def _refresh_summary(self, *_args):
        scale = self.pixel.value() / max(self.mag.value(), 0.001)
        scale_label = "预估比例"
        path = self.calibration_path.text().strip()
        cfg = self.app.frontend_config
        saved_record = cfg.get("calibration")
        optical_text = "保存时校验所选像素标定" if path else "像素标定缺失"
        if path and path == cfg.get("calibration_path") and isinstance(saved_record, dict):
            try:
                record = CalibrationRecord.from_mapping(saved_record)
            except (TypeError, ValueError):
                optical_text = "保存时重新校验像素标定"
            else:
                scale = record.pixel_to_micron
                scale_label = "标定比例"
                optical_text = "已加载像素标定"
        self.scale_summary.setText(
            f"{scale_label}\n{scale:.6f} μm/px\n\n目标直径\n{self.target.value():.2f} μm"
        )
        plant_path=self.plant_calibration_path.text().strip()
        plant_text="已选择动力学标定；初始化时校验独立验证授权" if plant_path else "动力学标定缺失，实时闭环禁止"
        self.calibration_summary.setText(f"标定状态\n{optical_text}\n{plant_text}")
        self.calibration_summary.setProperty("status","ok" if scale_label == "标定比例" else "warning")
        self.calibration_summary.style().unpolish(self.calibration_summary); self.calibration_summary.style().polish(self.calibration_summary)

    def _browse_calibration(self):
        path,_=QFileDialog.getOpenFileName(self,"选择像素标定文件",self.calibration_path.text(),"JSON 文件 (*.json)")
        if path:self.calibration_path.setText(path)

    def _browse_plant_calibration(self):
        path,_=QFileDialog.getOpenFileName(self,"选择泵-芯片动力学标定文件",self.plant_calibration_path.text(),"JSON 文件 (*.json)")
        if path:self.plant_calibration_path.setText(path)

    def submit(self):
        try:
            target, mag, pixel = self.target.value(), self.mag.value(), self.pixel.value()
            interval = self.interval.value()
            if min(target, mag, pixel) <= 0 or not MIN_CONTROL_INTERVAL_MS<=interval<=MAX_CONTROL_INTERVAL_MS: raise ValueError(f"光学参数必须大于 0，实时控制周期必须为 {MIN_CONTROL_INTERVAL_MS}–{MAX_CONTROL_INTERVAL_MS} ms")
            calibration_path=self.calibration_path.text().strip(); calibration={}
            plant_calibration_path=self.plant_calibration_path.text().strip(); plant_calibration={}
            # 标定文件是闭环控制的前置条件，但不应阻止用户先进入视频/预览步骤。
            scale=pixel/mag
            if calibration_path:
                record=load_calibration(calibration_path); calibration=record.to_dict(); scale=record.pixel_to_micron
            if plant_calibration_path:
                plant_calibration=load_plant_calibration(plant_calibration_path).to_dict()
        except (ValueError,OSError) as exc: return self.app.error("参数错误", str(exc))
        self.app.save(target_diameter=target, magnification=mag, camera_pixel_size_um=pixel,
                      pixel_to_micron=scale, control_interval_ms=interval,
                      feedback_controller=self.feedback_controller.currentData(),
                      target_feedforward_enabled=self.target_feedforward.isChecked(),
                      disturbance_feedforward_enabled=self.disturbance_feedforward.isChecked(),
                      calibration_path=calibration_path,calibration=calibration,
                      plant_calibration_path=plant_calibration_path,plant_calibration=plant_calibration)
        self._refresh_summary()
        self.app.show_page("video")


class VideoPage(Page):
    def __init__(self, app):
        super().__init__(app); cfg=app.frontend_config; params=dict(cfg.get("camera_parameters",{}) or {})
        layout=QVBoxLayout(self); layout.setSpacing(10); layout.addWidget(app.title("相机识别与读写","按顺序完成设备发现、参数测试、同步取帧和 ROI 选择"))

        source_box=QGroupBox("第 1 步 · 选择来源与设备"); source_row=QHBoxLayout(source_box)
        self.mode=QComboBox(); self.mode.addItem("实时相机","camera"); self.mode.addItem("本地视频","file"); self.mode.setCurrentIndex(1 if cfg.get("video_source_type")=="file" else 0)
        self.source=QLineEdit(str(cfg.get("video_source",""))); self.source.setPlaceholderText("扫描相机后自动填写设备 ID，或选择本地视频")
        self.browse_button=QPushButton("浏览文件"); set_button_role(self.browse_button,"secondary"); self.browse_button.clicked.connect(self.browse)
        self.scan_button=QPushButton("扫描相机"); set_button_role(self.scan_button,"secondary"); self.scan_button.clicked.connect(self.scan_cameras)
        source_row.addWidget(QLabel("来源")); source_row.addWidget(self.mode); source_row.addWidget(self.source,1); source_row.addWidget(self.browse_button); source_row.addWidget(self.scan_button); layout.addWidget(source_box)

        work=QSplitter(Qt.Horizontal)
        settings=QGroupBox("第 2 步 · 设备与参数"); form=QFormLayout(settings); form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow); self.settings_form=form
        self.devices=QComboBox(); self.devices.setMinimumContentsLength(24); self.devices.currentIndexChanged.connect(self.camera_selected); form.addRow("发现的相机",self.devices)
        self.backend=QComboBox(); self.backend.addItems(["","hikrobot","opencv","gentl","basler","daheng","flir","allied_vision"]); self.backend.setCurrentText(str(cfg.get("camera_backend",""))); form.addRow("相机后端",self.backend)
        self.exposure=self.number_field(form,"曝光时间",params.get("exposure",3000),1,10000000,decimals=1,suffix="μs"); self.gain=self.number_field(form,"增益",params.get("gain",0),0,1000,decimals=2); self.fps=self.number_field(form,"目标帧率",params.get("frame_rate",100),0.1,10000,decimals=1,suffix="FPS")
        self.frame_width=self.number_field(form,"图像宽度",params.get("width",720),16,16384,integer=True,suffix="px"); self.frame_height=self.number_field(form,"图像高度",params.get("height",540),16,16384,integer=True,suffix="px")
        roi=dict(cfg.get("recognition_roi",{}) or {}); self._roi_user_modified=bool(roi.get("user_defined",False)); self._selected_wall_lines=[dict(line) for line in list(roi.get("wall_lines",[]) or [])[:2]]; self._last_test_preview_b64=""
        self.advanced_dialog=QDialog(self); self.advanced_dialog.setWindowTitle("高级识别、管道检定与 ROI 设置"); self.advanced_dialog.setMinimumSize(780,520)
        advanced_layout=QVBoxLayout(self.advanced_dialog); advanced_layout.setContentsMargins(18,16,18,16); advanced_layout.setSpacing(12)
        advanced_title=QLabel("高级识别、管道检定与 ROI 设置"); advanced_title.setStyleSheet("font-size:20px;font-weight:700")
        advanced_intro=QLabel("按实验需要分别配置三个区域。ROI 也可以在测试帧上直接拖拽或点击两条管壁线生成。"); advanced_intro.setObjectName("formHint"); advanced_intro.setWordWrap(True)
        advanced_layout.addWidget(advanced_title); advanced_layout.addWidget(advanced_intro)
        advanced_grid=QGridLayout(); advanced_grid.setHorizontalSpacing(12); advanced_grid.setVerticalSpacing(12)

        roi_box=QGroupBox("1 · ROI 识别范围"); roi_form=QFormLayout(roi_box); roi_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.roi_on=QCheckBox("启用 ROI，仅识别框选区域"); self.roi_on.setChecked(bool(roi.get("enabled",False))); roi_form.addRow("",self.roi_on)
        values=[float(roi.get(k,d))*100 for k,d in (("x_start_ratio",0),("y_start_ratio",0),("x_end_ratio",1),("y_end_ratio",1))]; self.roi=self.field(roi_form,"左、上、右、下",",".join(f"{v:g}" for v in values)); self.roi.setPlaceholderText("例如：10, 20, 90, 80"); self.roi.textEdited.connect(self._mark_roi_modified); self.roi.editingFinished.connect(self._analyze_user_roi)
        roi_hint=QLabel("数值单位为图像百分比；必须满足左 < 右、上 < 下。测试取帧后优先直接在图像上选择。"); roi_hint.setObjectName("formHint"); roi_hint.setWordWrap(True); roi_form.addRow("",roi_hint)

        region_box=QGroupBox("2 · 自动管道区域检定"); region_form=QFormLayout(region_box); region_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.channel_region_on=QCheckBox("启动时自动检定管道区域"); self.channel_region_on.setChecked(bool(roi.get("channel_region_enabled",True))); region_form.addRow("",self.channel_region_on)
        self.channel_region_samples=self.number_field(region_form,"采样帧数",roi.get("channel_region_sample_frames",12),1,48,integer=True,suffix="帧")
        region_hint=QLabel("使用多帧估计稳定管道区域；检定失败时自动回退整帧，不会阻止预览。"); region_hint.setObjectName("formHint"); region_hint.setWordWrap(True); region_form.addRow("",region_hint)

        calibration_box=QGroupBox("3 · 已知框选高度标定"); calibration_form=QFormLayout(calibration_box); calibration_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.channel_cal_on=QCheckBox("使用通道宽度自检光学比例"); self.channel_cal_on.setChecked(bool(roi.get("channel_calibration_enabled",False))); calibration_form.addRow("",self.channel_cal_on)
        saved_channel_width=roi.get("generation_channel_width_um",roi.get("channel_width_um",50.0))
        saved_channel_height=roi.get("generation_channel_height_um",saved_channel_width)
        self.channel_width=self.number_field(calibration_form,"生成区可见内宽 W",saved_channel_width,0.01,100000,decimals=2,suffix="μm")
        self.channel_height=self.number_field(calibration_form,"芯片通道深度 H",saved_channel_height,0.01,100000,decimals=2,suffix="μm")
        calibration_hint=QLabel("W ÷ 两条框选内壁的像素间距用于计算 μm/px；H 是垂直于图像平面的芯片深度，仅参与液滴体积换算。请按芯片实测或加工参数分别填写，不能默认 H=W。"); calibration_hint.setWordWrap(True); calibration_hint.setObjectName("formHint"); calibration_form.addRow("",calibration_hint)

        advanced_grid.addWidget(roi_box,0,0,1,2); advanced_grid.addWidget(region_box,1,0); advanced_grid.addWidget(calibration_box,1,1); advanced_grid.setColumnStretch(0,1); advanced_grid.setColumnStretch(1,1)
        advanced_layout.addLayout(advanced_grid,1)
        dialog_actions=QHBoxLayout(); dialog_actions.addStretch(); close_advanced=QPushButton("完成"); close_advanced.clicked.connect(self.advanced_dialog.accept); dialog_actions.addWidget(close_advanced); advanced_layout.addLayout(dialog_actions)
        self.advanced_summary=QLabel(); self.advanced_summary.setObjectName("advancedSummary"); self.advanced_summary.setWordWrap(True)
        advanced_button=QPushButton("配置高级识别与标定…"); set_button_role(advanced_button,"secondary"); advanced_button.clicked.connect(self.advanced_dialog.open)
        advanced_entry=QVBoxLayout(); advanced_entry.setContentsMargins(0,0,0,0); advanced_entry.setSpacing(7); advanced_entry.addWidget(self.advanced_summary); advanced_entry.addWidget(advanced_button)
        advanced_entry_widget=QWidget(); advanced_entry_widget.setLayout(advanced_entry); form.addRow("高级设置",advanced_entry_widget)
        self.test_button=QPushButton("写入参数并同步测试取帧"); set_button_role(self.test_button,"secondary"); self.test_button.clicked.connect(self.test_camera); form.addRow("",self.test_button)
        save=QPushButton("保存配置并进入初始化"); save.clicked.connect(self.submit); form.addRow("",save); work.addWidget(settings)

        right=QWidget(); right_layout=QVBoxLayout(right); right_layout.setContentsMargins(0,0,0,0)
        preview_box=QGroupBox("第 3 步 · 测试帧与 ROI 划选"); preview_layout=QVBoxLayout(preview_box); self.preview=RoiImageLabel(); self.preview.roiChanged.connect(self.roi_drawn); self.preview.wallLinesChanged.connect(self.wall_lines_selected); preview_layout.addWidget(self.preview,1)
        hough=dict(cfg.get("hough_line_parameters",{}) or {})
        try:self._hough_values=self._validate_hough_parameters(hough)
        except (TypeError,ValueError):self._hough_values=self._validate_hough_parameters({})
        hough_actions=QHBoxLayout(); hough_actions.addStretch(); hough_button=QPushButton("调整霍夫参数…"); set_button_role(hough_button,"secondary"); hough_button.clicked.connect(self._open_hough_parameters); hough_actions.addWidget(hough_button); preview_layout.addLayout(hough_actions)
        self.preview.set_line_click_tolerance(self._hough_values["click_tolerance_px"])
        self.roi_status=QLabel("测试取帧后会叠加霍夫直线。单击直线附近即可选取，两条橙色线表示已选管壁；拖拽空白区域可使用普通矩形 ROI。霍夫阈值为 0 时自动取图像宽度的 10%。"); self.roi_status.setWordWrap(True); preview_layout.addWidget(self.roi_status); right_layout.addWidget(preview_box,3)
        result_box=QGroupBox("连接结果与诊断"); result_layout=QVBoxLayout(result_box); self.camera_result=QPlainTextEdit(); self.camera_result.setReadOnly(True); self.camera_result.setMaximumHeight(150); result_layout.addWidget(self.camera_result)
        result_actions=QHBoxLayout(); log_button=QPushButton("导出日志"); set_button_role(log_button,"secondary"); log_button.clicked.connect(self.export_log); result_actions.addStretch(); result_actions.addWidget(log_button); result_layout.addLayout(result_actions); right_layout.addWidget(result_box,1); work.addWidget(right)
        work.setStretchFactor(0,1); work.setStretchFactor(1,3); work.setSizes([330,760]); layout.addWidget(work,1)
        self._camera_only_fields=(self.devices,self.backend,self.exposure,self.gain,self.fps,self.frame_width,self.frame_height,self.test_button)
        for control in (self.roi_on,self.channel_region_on,self.channel_cal_on): control.toggled.connect(self._refresh_advanced_summary)
        for control in (self.channel_region_samples,self.channel_width,self.channel_height): control.valueChanged.connect(self._refresh_advanced_summary)
        self.roi.textChanged.connect(self._refresh_advanced_summary)
        for control in (self.exposure,self.gain,self.fps,self.frame_width,self.frame_height): control.valueChanged.connect(self._invalidate_camera_verification)
        self.backend.currentTextChanged.connect(self._invalidate_camera_verification)
        self.source.textChanged.connect(self._invalidate_camera_verification)
        self.mode.currentIndexChanged.connect(self._source_mode_changed)
        self._refresh_advanced_summary()
        self._source_mode_changed()

    def _refresh_advanced_summary(self, *_args):
        roi_text=self.roi.text().strip() if self.roi_on.isChecked() else "整帧"
        region="开启" if self.channel_region_on.isChecked() else "关闭"
        calibration=f"W={self.channel_width.value():g}、H={self.channel_height.value():g} μm" if self.channel_cal_on.isChecked() else "关闭"
        self.advanced_summary.setText(f"ROI：{roi_text}  ·  自动检定：{region}  ·  通道尺寸：{calibration}")

    def _invalidate_camera_verification(self, *_args):
        self.app.device_verification["camera"]=False

    def _source_mode_changed(self, *_args):
        self._invalidate_camera_verification()
        is_camera=self.mode.currentData()=="camera"
        self.scan_button.setVisible(is_camera)
        self.browse_button.setVisible(not is_camera)
        self.source.setPlaceholderText("扫描相机后自动填写设备 ID" if is_camera else "选择本地视频文件")
        for field in self._camera_only_fields:
            field.setVisible(is_camera)
            label=self.settings_form.labelForField(field)
            if label is not None: label.setVisible(is_camera)
        self.roi_status.setText("实时相机模式：请扫描设备并完成同步测试取帧。" if is_camera else "本地视频模式：相机通信参数已隐藏；ROI 将在视频准备阶段应用。")

    def export_log(self):
        source=Path(self.app.runtime_logger.path); target,_=QFileDialog.getSaveFileName(self,"保存相机运行日志",source.name,"日志文件 (*.log);;所有文件 (*)")
        if not target: return
        try:
            for handler in __import__("logging").getLogger().handlers: handler.flush()
            shutil.copy2(source,target); self.camera_result.appendPlainText(f"日志已保存: {target}")
        except Exception as exc: self.app.error("日志保存失败",str(exc))

    @staticmethod
    def _validate_hough_parameters(raw):
        defaults = {
            "canny_low": 35,
            "canny_high": 100,
            "hough_threshold": 0,
            "min_line_length_ratio": 0.55,
            "max_line_gap_ratio": 0.16,
            "max_tilt_degrees": 33.0,
            "merge_distance_px": 4.0,
            "click_tolerance_px": 24.0,
            "max_lines": 32,
        }
        defaults.update(dict(raw or {}))
        values = {
            "canny_low": int(float(defaults["canny_low"])),
            "canny_high": int(float(defaults["canny_high"])),
            "hough_threshold": int(float(defaults["hough_threshold"])),
            "min_line_length_ratio": float(defaults["min_line_length_ratio"]),
            "max_line_gap_ratio": float(defaults["max_line_gap_ratio"]),
            "max_tilt_degrees": float(defaults["max_tilt_degrees"]),
            "merge_distance_px": float(defaults["merge_distance_px"]),
            "click_tolerance_px": float(defaults["click_tolerance_px"]),
            "max_lines": max(2, min(200, int(float(defaults.get("max_lines", 32))))),
        }
        if not 0 <= values["canny_low"] < values["canny_high"] <= 255:
            raise ValueError("Canny 参数必须满足 0 ≤ 低阈值 < 高阈值 ≤ 255")
        if values["hough_threshold"] < 0:
            raise ValueError("霍夫阈值必须大于等于 0；输入 0 表示自动")
        if not 5 <= values["min_line_length_ratio"] * 100 <= 100:
            raise ValueError("最短线长度必须在 5%–100% 之间")
        if not 0 <= values["max_line_gap_ratio"] * 100 <= 100:
            raise ValueError("最大间断必须在 0%–100% 之间")
        if not 0 <= values["max_tilt_degrees"] <= 89:
            raise ValueError("最大倾角必须在 0°–89° 之间")
        if not 0 <= values["merge_distance_px"] <= 100:
            raise ValueError("合并距离必须在 0–100 px 之间")
        if not 6 <= values["click_tolerance_px"] <= 80:
            raise ValueError("点击容差必须在 6–80 px 之间")
        return values

    def _hough_parameters(self):
        values = self._validate_hough_parameters(self._hough_values)
        self.preview.set_line_click_tolerance(values["click_tolerance_px"])
        self.app.save(hough_line_parameters=values)
        return values

    def _open_hough_parameters(self):
        dialog = HoughParametersDialog(
            self._hough_values,
            self._validate_hough_parameters,
            self,
        )
        dialog.parametersApplied.connect(self._apply_hough_parameters)
        dialog.exec()

    def _apply_hough_parameters(self, values):
        self._hough_values = self._validate_hough_parameters(values)
        self.preview.set_line_click_tolerance(self._hough_values["click_tolerance_px"])
        self.app.save(hough_line_parameters=self._hough_values)
        if self._last_test_preview_b64:
            self._reanalyze_hough_lines(self._hough_values)
        else:
            self.roi_status.setText("霍夫参数已保存；完成测试取帧后将使用新参数识别直线。")

    def _reanalyze_hough_lines(self, parameters=None):
        if not self._last_test_preview_b64:
            return self.app.error("没有测试帧", "请先执行“写入参数并同步测试取帧”")
        try:
            roi = self._roi_payload()
            hough_parameters = self._validate_hough_parameters(
                parameters if parameters is not None else self._hough_values
            )
        except ValueError as exc:
            return self.app.error("霍夫参数错误", str(exc))
        self._selected_wall_lines = []
        roi["wall_lines"] = []
        self.preview.set_hough_lines(self.preview._line_candidates, [])
        self.roi_status.setText("正在使用新参数重新执行霍夫直线识别…")
        self.app.task(
            lambda: self.app.orchestrator.analyze_channel_calibration_preview(
                self._last_test_preview_b64,
                roi,
                roi["channel_width_um"],
                float(self.app.frontend_config.get("pixel_to_micron", 1.0)),
                hough_parameters,
            ),
            self._channel_analysis_done,
            lambda exc: self.roi_status.setText(f"霍夫直线识别失败：{exc}"),
        )

    def _channel_region_sample_count(self):
        sample_frames=int(self.channel_region_samples.value())
        if not 1<=sample_frames<=48: raise ValueError("自动检定采样帧数必须在 1–48 之间")
        return sample_frames

    def roi_drawn(self,x0,y0,x1,y1):
        self._roi_user_modified=True; self._selected_wall_lines=[]; self.preview.set_hough_lines(self.preview._line_candidates,[]); self.roi_on.setChecked(True); values=(x0*100,y0*100,x1*100,y1*100); self.roi.setText(",".join(f"{v:.2f}" for v in values))
        try: roi=self._roi_payload()
        except ValueError as exc: self.roi_status.setText(str(exc)); return
        self.app.save(recognition_roi=roi)
        self.roi_status.setText(f"已选择 ROI：左 {values[0]:.2f}% / 上 {values[1]:.2f}% / 右 {values[2]:.2f}% / 下 {values[3]:.2f}%。请确认两条内壁均完整可见。")
        self._analyze_user_roi()

    def _mark_roi_modified(self,*_args):
        self._roi_user_modified=True; self._selected_wall_lines=[]

    def wall_lines_selected(self,lines):
        self._selected_wall_lines=[dict(line) for line in (lines or [])]
        if len(self._selected_wall_lines)<2:
            self.roi_status.setText(f"已选择 {len(self._selected_wall_lines)}/2 条管壁线，请继续点击另一条管壁。")
            return
        self._roi_user_modified=True; self.roi_on.setChecked(True)
        xs=[float(line[k]) for line in self._selected_wall_lines for k in ("x1","x2")]; ys=[float(line[k]) for line in self._selected_wall_lines for k in ("y1","y2")]
        coords=(max(0,min(xs)-.01),max(0,min(ys)-.01),min(1,max(xs)+.01),min(1,max(ys)+.01)); self.roi.setText(",".join(f"{v*100:.2f}" for v in coords))
        try: payload=self._roi_payload()
        except ValueError as exc:self.roi_status.setText(str(exc));return
        self.app.save(recognition_roi=payload); self.roi_status.setText("已选择两条管壁，正在计算倾斜 ROI；后续监控与识别画面将自动摆正。"); self._analyze_user_roi()

    def _roi_payload(self):
        coords=[float(x.strip())/100 for x in self.roi.text().split(",")]
        if len(coords)!=4 or not (0<=coords[0]<coords[2]<=1 and 0<=coords[1]<coords[3]<=1): raise ValueError("ROI 范围无效")
        width=float(self.channel_width.value())
        height=float(self.channel_height.value())
        if width<=0 or height<=0: raise ValueError("生成区内宽 W 和芯片深度 H 必须大于 0 μm")
        sample_frames=self._channel_region_sample_count()
        existing=dict(self.app.frontend_config.get("recognition_roi",{}) or {})
        previous=existing.get("previous_channel_width_um")
        existing_current=float(existing.get("generation_channel_width_um",existing.get("channel_width_um",width)) or width)
        if not math.isclose(existing_current,width,rel_tol=0.0,abs_tol=1e-9): previous=existing_current
        payload={"enabled":self.roi_on.isChecked(),"x_start_ratio":coords[0],"y_start_ratio":coords[1],"x_end_ratio":coords[2],"y_end_ratio":coords[3],"user_defined":self._roi_user_modified,"wall_lines":[dict(line) for line in self._selected_wall_lines] if len(self._selected_wall_lines)==2 else [],"channel_region_enabled":self.channel_region_on.isChecked(),"channel_region_sample_frames":sample_frames,"channel_calibration_enabled":self.channel_cal_on.isChecked(),"channel_width_um":width,"generation_channel_height_um":height,"generation_channel_width_um":width,"generation_volume_correction":float(existing.get("generation_volume_correction",1.0) or 1.0)}
        if previous not in (None,""): payload["previous_channel_width_um"]=float(previous)
        return payload

    def _analyze_user_roi(self):
        if not self._last_test_preview_b64 or not self._roi_user_modified: return
        try: roi=self._roi_payload(); hough_parameters=self._hough_parameters()
        except ValueError as exc: self.roi_status.setText(str(exc)); return
        self.roi_status.setText("正在按用户 ROI 重新拟合管壁…")
        self.app.task(lambda:self.app.orchestrator.analyze_channel_calibration_preview(self._last_test_preview_b64,roi,roi["channel_width_um"],float(self.app.frontend_config.get("pixel_to_micron",1.0)),hough_parameters),self._channel_analysis_done,lambda exc:self.roi_status.setText(f"ROI 分析失败，保留用户设置：{exc}"))

    def _channel_analysis_done(self,analysis):
        analysis=dict(analysis or {}); overlay=analysis.get("overlay_png_base64")
        if overlay:
            try:self.preview.set_image(base64.b64decode(overlay))
            except Exception as exc:self.app.runtime_logger(f"[CAMERA][UI][CHANNEL_OVERLAY][ERROR] {exc}")
        hough_lines=analysis.get("hough_lines") or []
        self.preview.set_hough_lines(hough_lines,self._selected_wall_lines)
        applied=dict(analysis.get("roi") or {})
        if analysis.get("auto_suggested") and applied and not self._roi_user_modified:
            values=[float(applied.get(k,d))*100 for k,d in (("x_start_ratio",0),("y_start_ratio",0),("x_end_ratio",1),("y_end_ratio",1))]
            self.roi.setText(",".join(f"{v:.2f}" for v in values)); self.roi_on.setChecked(True)
            try: sample_frames=self._channel_region_sample_count()
            except ValueError as exc: self.roi_status.setText(str(exc)); return
            physical=self._roi_payload(); applied["channel_region_enabled"]=self.channel_region_on.isChecked(); applied["channel_region_sample_frames"]=sample_frames; applied["channel_calibration_enabled"]=self.channel_cal_on.isChecked(); applied["channel_width_um"]=physical["channel_width_um"]; applied["generation_channel_height_um"]=physical["generation_channel_height_um"]; applied["generation_channel_width_um"]=physical["generation_channel_width_um"]; applied["generation_volume_correction"]=physical["generation_volume_correction"]
            if "previous_channel_width_um" in physical: applied["previous_channel_width_um"]=physical["previous_channel_width_um"]
            applied["user_defined"]=False; self.app.save(recognition_roi=applied)
        if analysis.get("ok"):
            source="用户 ROI" if analysis.get("used_user_roi") else "自动 ROI"
            self.roi_status.setText(f"{source} 标定成功：框选高度 {float(analysis.get('channel_width_um')):.2f} μm / {float(analysis.get('channel_width_px')):.2f} px = {float(analysis.get('pixel_to_micron')):.6f} μm/px；共显示 {len(hough_lines)} 条候选线。单击候选线附近即可选择，橙色表示已选。")
        else:
            self.roi_status.setText(f"管壁拟合未通过：{analysis.get('reason') or '未找到可信管壁'}。当前显示 {len(hough_lines)} 条候选线；可以调低霍夫阈值/最短线长度后重新识别。已保留用户 ROI 和光学比例 {float(analysis.get('pixel_to_micron',1.0)):.6f} μm/px。")

    def scan_cameras(self):
        self.app.runtime_logger("[CAMERA][UI][DISCOVERY][BEGIN]")
        self.camera_result.setPlainText("正在扫描所有相机后端…")
        self.app.task(self.app.orchestrator.discover_cameras, self.scan_done, lambda exc:self.camera_result.setPlainText(f"扫描失败: {exc}"))

    def scan_done(self, result):
        devices=list((result or {}).get("devices") or (result or {}).get("deduplicated_devices") or [])
        self.devices.blockSignals(True); self.devices.clear()
        for device in devices:
            uid=str(device.get("unique_id") or device.get("device_id") or ""); backend=str(device.get("selected_backend") or device.get("backend_name") or "")
            label=" | ".join(filter(None,[str(device.get("manufacturer") or "未知厂商"),str(device.get("model") or "未知型号"),str(device.get("serial_number") or uid),backend]))
            self.devices.addItem(label,{"id":uid,"backend":backend,"device":device})
        self.devices.blockSignals(False)
        self.camera_result.setPlainText(f"发现 {len(devices)} 台相机\n"+json.dumps({k:v for k,v in (result or {}).items() if k not in {"devices","deduplicated_devices","raw_devices"}},ensure_ascii=False,indent=2,default=str))
        self.app.runtime_logger(f"[CAMERA][UI][DISCOVERY][END] count={len(devices)}")
        if devices: self.devices.setCurrentIndex(0); self.camera_selected()

    def camera_selected(self, _index=0):
        data=self.devices.currentData()
        if not data: return
        self.source.setText(str(data["id"])); self.backend.setCurrentText(str(data["backend"])); self.mode.setCurrentIndex(0)
        self.camera_result.setPlainText(json.dumps(data["device"],ensure_ascii=False,indent=2))

    def test_camera(self):
        data=self.devices.currentData()
        if not data: return self.app.error("未选择相机","请先扫描并选择一台相机")
        try: params={"exposure":self.exposure.value(),"gain":self.gain.value(),"frame_rate":self.fps.value(),"width":self.frame_width.value(),"height":self.frame_height.value()}; roi_request=self._roi_payload(); hough_parameters=self._hough_parameters()
        except ValueError as exc: return self.app.error("相机参数错误",str(exc))
        self.camera_result.setPlainText("正在连接相机、写入参数、采集测试帧并回读…")
        def operation():
            self.app.runtime_logger(f"[CAMERA][UI][TEST][BEGIN] id={data['id']} backend={data['backend']} requested={params}")
            selected=self.app.orchestrator.select_camera(data["id"],data["backend"] or None)
            self.app.runtime_logger(f"[CAMERA][UI][SELECT][OK] selected={selected}")
            tested=self.app.orchestrator.test_camera(params)
            preview=tested.get("preview_png_base64")
            if preview:
                try: tested["channel_calibration_analysis"]=self.app.orchestrator.analyze_channel_calibration_preview(preview,roi_request,roi_request["channel_width_um"],float(self.app.frontend_config.get("pixel_to_micron",1.0)),hough_parameters)
                except Exception as exc: tested["channel_calibration_analysis"]={"ok":False,"reason":str(exc),"pixel_to_micron":float(self.app.frontend_config.get("pixel_to_micron",1.0)),"fallback_to_configured_scale":True}
            self.app.runtime_logger(f"[CAMERA][UI][TEST][END] ok={tested.get('ok')} frames={tested.get('frames_read')} readback={tested.get('parameter_readback')} error={tested.get('error')}")
            return {"selected":selected,"test":tested}
        self.app.task(operation,self.camera_test_done,lambda exc:self.camera_result.setPlainText(f"相机读写失败: {exc}"))

    def camera_test_done(self, result):
        test=(result or {}).get("test") or {}; display=dict(result or {}); display_test=dict(test)
        if display_test.get("preview_png_base64"): display_test["preview_png_base64"]="<测试帧图像已显示在下方>"
        if isinstance(display_test.get("channel_calibration_analysis"),dict) and display_test["channel_calibration_analysis"].get("overlay_png_base64"): display_test["channel_calibration_analysis"]=dict(display_test["channel_calibration_analysis"]); display_test["channel_calibration_analysis"]["overlay_png_base64"]="<管壁与 ROI 标注图已显示在下方>"
        display["test"]=display_test; self.camera_result.setPlainText(json.dumps(display,ensure_ascii=False,indent=2,default=str))
        if test.get("ok"):
            readback=dict(test.get("parameter_readback") or test.get("applied_parameters") or {})
            self.app.save(video_source_type="camera",video_source=self.source.text(),camera_backend=self.backend.currentText(),camera_parameters=readback)
            preview=test.get("preview_png_base64")
            if preview:
                try: self._last_test_preview_b64=preview; self._channel_analysis_done(test.get("channel_calibration_analysis") or {"ok":False,"reason":"未返回管壁分析结果","pixel_to_micron":float(self.app.frontend_config.get("pixel_to_micron",1.0))})
                except Exception as exc: self.app.runtime_logger(f"[CAMERA][UI][PREVIEW][ERROR] {exc}")
            self.app.device_verification["camera"]=True
        else:
            self.app.device_verification["camera"]=False
            self.app.error("相机测试失败",str(test.get("error") or test.get("message") or "设备未返回有效数据"))

    def browse(self):
        name, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "视频 (*.mp4 *.avi *.mov *.mkv);;所有文件 (*)")
        if name: self.source.setText(name); self.mode.setCurrentIndex(1)

    def submit(self):
        try:
            mode, source = str(self.mode.currentData()), self.source.text().strip()
            if mode == "file" and not Path(source).is_file(): raise ValueError("请选择有效的视频文件")
            roi_config=self._roi_payload(); channel_width=float(roi_config["channel_width_um"])
            if self.channel_cal_on.isChecked() and not self.roi_on.isChecked(): raise ValueError("使用管道标定前必须启用并框选 ROI")
            params = {"exposure":self.exposure.value(), "gain":self.gain.value(), "frame_rate":self.fps.value(), "width":self.frame_width.value(), "height":self.frame_height.value()}; hough_parameters=self._hough_parameters()
        except ValueError as exc: return self.app.error("视频参数错误", str(exc))
        self.app.save(video_source_type=mode, video_source=source, camera_backend=self.backend.currentText(), camera_parameters=params,
                      recognition_roi=roi_config, hough_line_parameters=hough_parameters)
        self.app.show_page("init")


class PlantCalibrationExperimentDialog(QDialog):
    """Modeless pump-chip calibration console opened from the monitor page."""

    def __init__(self, app, parent=None):
        super().__init__(parent)
        self.app=app
        self.result=None
        self._running=False
        self._positioned=False
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setWindowTitle("生成区体积与 Q1/Q2 动力学标定")
        self.setMinimumWidth(720)
        self.resize(780,760)
        layout=QVBoxLayout(self)
        note=QLabel(
            "系统使用生成区等效直径，在当前流量附近独占控制泵，依次执行 Q1、Q2 和联合正负小阶跃。"
            "完成相机验证以及 Q1/Q2 写入回读后即可开始；视觉服务和安全运行环境会在后台自动准备。"
            "实验按有效过线液滴数量推进，不设置固定实验时长；连续没有有效液滴时仅由安全看门狗停机。"
            "PID、BO 和前馈不会参与。暂停会安全停泵并中止本次标定，不能从中间继续。"
        )
        note.setWordWrap(True); layout.addWidget(note)

        config_box=QGroupBox("标定参数")
        form=QFormLayout(config_box); self.metadata={}
        defaults={
            "plant_id":app.frontend_config.get("plant_id","MCS-01"),
            "chip_id":app.frontend_config.get("chip_id",""),
            "fluid_id":app.frontend_config.get("fluid_id",""),
            "pump_model":app.frontend_config.get("pump_model",""),
            "syringe_profile":app.frontend_config.get("syringe_profile",""),
        }
        labels={"plant_id":"装置编号","chip_id":"芯片编号","fluid_id":"流体体系","pump_model":"泵型号","syringe_profile":"注射器规格"}
        for key in ("plant_id","chip_id","fluid_id","pump_model","syringe_profile"):
            edit=QLineEdit(str(defaults[key])); self.metadata[key]=edit; form.addRow(labels[key],edit)

        def decimal(value,minimum,maximum,decimals=3,suffix=""):
            field=QDoubleSpinBox(); field.setRange(minimum,maximum); field.setDecimals(decimals); field.setValue(float(value)); field.setSuffix(suffix); return field
        cfg=app.frontend_config
        initial_q1=float(cfg.get("initial_q1",50.0)); initial_q2=float(cfg.get("initial_q2",20.0))
        self.q1_step=decimal(cfg.get("plant_calibration_q1_step",max(0.5,min(2.0,initial_q1*0.05))),0.01,1000.0,suffix=" μL/min")
        self.q2_step=decimal(cfg.get("plant_calibration_q2_step",max(0.2,min(1.0,initial_q2*0.05))),0.01,1000.0,suffix=" μL/min")
        self.repetitions=QSpinBox(); self.repetitions.setRange(1,5); self.repetitions.setValue(int(cfg.get("plant_calibration_repetitions",1)))
        self.validation_repetitions=QSpinBox(); self.validation_repetitions.setRange(1,3); self.validation_repetitions.setValue(int(cfg.get("plant_calibration_validation_repetitions",1)))
        self.require_mpc=QCheckBox("同时要求MPC独立动态验证")
        self.require_mpc.setChecked(bool(cfg.get("bo_identification_for_mpc",False)))
        self.require_mpc.setEnabled(not bool(cfg.get("bo_identification_for_mpc",False)))
        self.baseline_count=QSpinBox(); self.baseline_count.setRange(3,200); self.baseline_count.setValue(int(cfg.get("plant_calibration_baseline_samples",30)))
        self.stable_count=QSpinBox(); self.stable_count.setRange(3,200); self.stable_count.setValue(int(cfg.get("plant_calibration_stable_samples",5)))
        self.response_limit=QSpinBox(); self.response_limit.setRange(5,1000); self.response_limit.setValue(int(cfg.get("plant_calibration_response_observation_limit",30)))
        self.response_wait=decimal(cfg.get("plant_calibration_minimum_response_wait_s",30.0),0.1,3600.0,1," s")
        self.baseline_wait=decimal(cfg.get("plant_calibration_baseline_wait_s",cfg.get("plant_calibration_minimum_response_wait_s",30.0)),0.0,3600.0,1," s")
        self.baseline_wait.setToolTip("从基线流量事务完成起计时；0 表示只等待有效液滴数和持续稳定判定。缩短此值可能采入上一阶跃的迟到响应。")
        self.low_response_wait=decimal(cfg.get("plant_calibration_low_response_wait_s",60.0),0.1,7200.0,1," s")
        self.stability_duration=decimal(cfg.get("plant_calibration_stability_duration_s",3.0),0.1,300.0,1," s")
        self.liveness_timeout=decimal(cfg.get("plant_calibration_vision_liveness_timeout_s",120.0),15.0,3600.0,1," s")
        self.minimum_response=decimal(cfg.get("plant_calibration_minimum_response_um",0.5),0.05,100.0,3," μm")
        self.stability=decimal(cfg.get("plant_calibration_stability_tolerance_um",1.0),0.05,100.0,3," μm")
        self.continuous_phase_oil=QLineEdit(str(cfg.get("continuous_phase_oil","fluorinated oil")))
        self.surfactant_name=QLineEdit(str(cfg.get("surfactant_name","")))
        self.surfactant_concentration=decimal(cfg.get("surfactant_concentration_percent",2.0),0.0,100.0,3," %")
        self.surfactant_basis=QComboBox()
        for label,value in (("质量分数 w/w","w/w"),("体积分数 v/v","v/v"),("质量/体积 w/v","w/v"),("未注明","unspecified")):
            self.surfactant_basis.addItem(label,value)
        saved_basis=str(cfg.get("surfactant_concentration_basis","unspecified"))
        basis_index=self.surfactant_basis.findData(saved_basis)
        self.surfactant_basis.setCurrentIndex(max(0,basis_index))
        self.aqueous_phase=QLineEdit(str(cfg.get("aqueous_phase","water")))
        self.temperature=decimal(cfg.get("calibration_temperature_c",25.0),-20.0,100.0,2," °C")
        roi_cfg=dict(cfg.get("recognition_roi",{}) or {})
        saved_channel_size=roi_cfg.get("channel_width_um",50.0)
        self.channel_height=decimal(roi_cfg.get("generation_channel_height_um",saved_channel_size),0.01,100000.0,2," μm")
        self.channel_width=decimal(roi_cfg.get("generation_channel_width_um",saved_channel_size),0.01,100000.0,2," μm")
        self.volume_correction=decimal(roi_cfg.get("generation_volume_correction",1.0),0.1,10.0,4,"")
        form.addRow("生成区通道高度 H",self.channel_height); form.addRow("生成区通道宽度 W",self.channel_width); form.addRow("体积修正系数 κV",self.volume_correction)
        form.addRow("连续相氟化油型号",self.continuous_phase_oil); form.addRow("表面活性剂名称",self.surfactant_name)
        form.addRow("表面活性剂浓度",self.surfactant_concentration); form.addRow("浓度计量方式",self.surfactant_basis)
        form.addRow("水相组成",self.aqueous_phase); form.addRow("标定温度",self.temperature)
        form.addRow("Q1 阶跃幅值",self.q1_step); form.addRow("Q2 阶跃幅值",self.q2_step)
        form.addRow("建模正负阶跃重复数",self.repetitions); form.addRow("独立验证正负阶跃重复数",self.validation_repetitions); form.addRow(self.require_mpc); form.addRow("基线有效液滴数",self.baseline_count); form.addRow("响应稳定有效液滴数",self.stable_count); form.addRow("单回合最少观察液滴数",self.response_limit)
        form.addRow("基线等待时间",self.baseline_wait)
        form.addRow("未确认响应时最短等待",self.response_wait)
        form.addRow("低响应判定前观察等待",self.low_response_wait)
        form.addRow("稳定窗口最短持续时间",self.stability_duration)
        completion_hint=QLabel("按设定次数采集一轮，再拟合 Q1/Q2 二次响应及动态参数。正反方向或弱响应不提前结束采集。PID 使用验证通过的工作点局部参数；全部原始数据保留用于 MPC 建模，不自动追加轮次。")
        completion_hint.setWordWrap(True); form.addRow("成功条件",completion_hint)
        self.single_pass_button=QPushButton("一次建模（8 组）")
        self.single_pass_button.setToolTip("建模正反方向各一次，保留两组独立验证；不改变等待、样本数或稳定阈值。正式重复性实验需另行增加重复数。")
        self.single_pass_button.clicked.connect(lambda: (self.repetitions.setValue(1),self.validation_repetitions.setValue(1)))
        form.addRow("减少重复试验",self.single_pass_button)
        form.addRow("无有效液滴安全停机",self.liveness_timeout); form.addRow("最小可信直径响应",self.minimum_response); form.addRow("稳定阈值下限（自动修正）",self.stability)
        self.stability.setToolTip("实际判定阈值还会根据像素分辨率和基线实测噪声自动提高")
        self.config_scroll=QScrollArea()
        self.config_scroll.setWidgetResizable(True)
        self.config_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.config_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.config_scroll.setWidget(config_box)
        self.config_scroll.setMinimumHeight(240)
        layout.addWidget(self.config_scroll,1)
        self._config_widgets=[*self.metadata.values(),self.continuous_phase_oil,self.surfactant_name,self.surfactant_concentration,self.surfactant_basis,self.aqueous_phase,self.temperature,self.channel_height,self.channel_width,self.volume_correction,self.q1_step,self.q2_step,self.repetitions,self.validation_repetitions,self.baseline_count,self.stable_count,self.response_limit,self.liveness_timeout,self.minimum_response,self.stability]
        self._config_widgets.extend([self.baseline_wait,self.response_wait,self.low_response_wait,self.stability_duration,self.single_pass_button,self.require_mpc])

        status_box=QGroupBox("标定运行状态"); status_layout=QVBoxLayout(status_box)
        self.baseline_label=QLabel("当前基准流量：等待读取已验证的 Q1/Q2")
        self.status_label=QLabel("尚未运行"); self.status_label.setWordWrap(True)
        self.progress=QProgressBar(); self.progress.setRange(0,1); self.progress.setValue(0); self.progress.setFormat("0 / 0")
        status_layout.addWidget(self.baseline_label); status_layout.addWidget(self.status_label); status_layout.addWidget(self.progress)
        layout.addWidget(status_box)

        buttons=QHBoxLayout()
        self.start_button=QPushButton("运行标定"); set_button_role(self.start_button,"warning"); self.start_button.clicked.connect(self._start)
        self.start_button.setToolTip("开始自动执行 Q1、Q2 和联合阶跃标定")
        self.pause_button=QPushButton("暂停并中止"); set_button_role(self.pause_button,"secondary"); self.pause_button.clicked.connect(self._pause)
        self.stop_button=QPushButton("停止标定"); set_button_role(self.stop_button,"danger"); self.stop_button.clicked.connect(self._stop)
        self.stop_button.setToolTip("终止本次标定并执行安全停泵")
        self.save_button=QPushButton("保存标定结果"); set_button_role(self.save_button,"secondary"); self.save_button.clicked.connect(self._save)
        self.close_button=QPushButton("关闭窗口"); set_button_role(self.close_button,"secondary"); self.close_button.clicked.connect(self.close)
        self.close_button.setToolTip("关闭自动标定窗口；标定运行时请先停止")
        buttons.addWidget(self.start_button); buttons.addWidget(self.pause_button); buttons.addWidget(self.stop_button); buttons.addWidget(self.save_button); buttons.addStretch(); buttons.addWidget(self.close_button); layout.addLayout(buttons)

        self.timer=QTimer(self); self.timer.setInterval(500); self.timer.timeout.connect(self.refresh_status)
        self.refresh_status()

    def show_for_current_state(self):
        self._refresh_identity_defaults()
        self.refresh_status()
        self.timer.start()
        self.show()
        if not self._positioned and self.parentWidget() is not None:
            host=self.parentWidget().window(); origin=host.mapToGlobal(QPoint(0,0))
            self.move(origin.x()+max(10,host.width()-self.width()-18),origin.y()+54); self._positioned=True
        self.raise_(); self.activateWindow()

    def _refresh_identity_defaults(self):
        try:
            snapshot=self.app.orchestrator.get_snapshot()
            active=dict(getattr(snapshot,"plant_calibration",None) or {})
            config=getattr(snapshot,"config",None)
            pump=getattr(snapshot,"pump_state",None)
            q1=float(getattr(pump,"q1_actual",None) or getattr(config,"initial_q1",self.app.frontend_config.get("initial_q1",50.0)))
            q2=float(getattr(pump,"q2_actual",None) or getattr(config,"initial_q2",self.app.frontend_config.get("initial_q2",20.0)))
            total_trials=6*int(self.repetitions.value())+2*int(self.validation_repetitions.value())
            self.baseline_label.setText(f"当前基准流量：Q1={q1:.3f}、Q2={q2:.3f} μL/min；总试验数 {total_trials}，其中末尾为独立验证。")
            for key,edit in self.metadata.items():
                if not edit.text().strip() and active.get(key):edit.setText(str(active[key]))
        except Exception as exc:
            self.baseline_label.setText(f"当前基准流量读取失败：{exc}")

    def _config(self):
        return PlantCalibrationExperimentConfig(
            maximum_attempts=1,
            plant_id=self.metadata["plant_id"].text().strip(),chip_id=self.metadata["chip_id"].text().strip(),
            fluid_id=self.metadata["fluid_id"].text().strip(),pump_model=self.metadata["pump_model"].text().strip(),
            syringe_profile=self.metadata["syringe_profile"].text().strip(),q1_step=float(self.q1_step.value()),q2_step=float(self.q2_step.value()),
            repetitions=int(self.repetitions.value()),baseline_sample_count=int(self.baseline_count.value()),stable_sample_count=int(self.stable_count.value()),response_observation_limit=int(self.response_limit.value()),
            maximum_step_duration_s=0.0,vision_liveness_timeout_s=float(self.liveness_timeout.value()),minimum_response_um=float(self.minimum_response.value()),
            stability_tolerance_um=float(self.stability.value()),
            minimum_response_wait_s=float(self.response_wait.value()),
            baseline_wait_s=float(self.baseline_wait.value()),
            low_response_wait_s=float(self.low_response_wait.value()),
            stability_duration_s=float(self.stability_duration.value()),
            channel_height_um=float(self.channel_height.value()),
            channel_width_um=float(self.channel_width.value()),
            volume_correction_factor=float(self.volume_correction.value()),
            continuous_phase_oil=self.continuous_phase_oil.text().strip(),
            surfactant_name=self.surfactant_name.text().strip(),
            surfactant_concentration_percent=float(self.surfactant_concentration.value()),
            surfactant_concentration_basis=str(self.surfactant_basis.currentData()),
            aqueous_phase=self.aqueous_phase.text().strip(),
            temperature_c=float(self.temperature.value()),
            validation_repetitions=int(self.validation_repetitions.value()),
            require_mpc_validation=bool(self.require_mpc.isChecked() or self.app.frontend_config.get("bo_identification_for_mpc",False)),
        )

    def _start(self):
        try:
            snapshot=self.app.orchestrator.get_snapshot()
            state=str(getattr(getattr(snapshot,"system_state",None),"value",getattr(snapshot,"system_state",""))).upper()
            verification=dict(getattr(self.app,"device_verification",{}) or {})
            if not verification.get("camera",False):
                raise RuntimeError("请先在相机页面完成本次测试取帧和像素/管道标定配置")
            if not verification.get("pump_write",False):
                raise RuntimeError("请先在泵页面执行“写入 Q1/Q2 并回读校验”")
            if state not in {"IDLE","CONFIGURED","VIDEO_READY","INITIALIZED","STOPPED","ERROR"}:
                raise RuntimeError(f"当前状态 {state or '未知'} 不能开始标定；请先暂停并停止正在运行的任务")
            config=self._config()
        except Exception as exc:
            self.app.error("无法开始自动标定",str(exc)); return
        answer=QMessageBox.warning(
            self,"确认自动阶跃标定",
            f"将执行 {6*config.repetitions+2*config.validation_repetitions} 次有界阶跃，其中最后 {2*config.validation_repetitions} 次仅用于独立验证。\n"
            f"基线等待 {config.effective_baseline_wait_s:g} 秒；阶跃检测到可信响应后可提前结束，需满足有效液滴数量及持续稳定 {config.stability_duration_s:g} 秒。未检测到响应则观察至 {config.low_response_wait_s:g} 秒，稳定窗口并行累计，不设固定总实验时长。\n"
            "请确认芯片、管路和收集容器安全，且操作人员保持在设备旁。是否开始？",
            QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No,
        )
        if answer!=QMessageBox.StandardButton.Yes:return
        recognition_roi=dict(self.app.frontend_config.get("recognition_roi",{}) or {})
        recognition_roi.update({
            "channel_width_um":config.channel_width_um,
            "generation_channel_height_um":config.channel_height_um,
            "generation_channel_width_um":config.channel_width_um,
            "generation_volume_correction":config.volume_correction_factor,
            "flow_direction":recognition_roi.get("flow_direction","negative"),
        })
        self.app.save(
            **{key:edit.text().strip() for key,edit in self.metadata.items()},
            plant_calibration_q1_step=config.q1_step,plant_calibration_q2_step=config.q2_step,
            plant_calibration_maximum_attempts=config.maximum_attempts,plant_calibration_repetitions=config.repetitions,plant_calibration_baseline_samples=config.baseline_sample_count,
            plant_calibration_validation_repetitions=config.validation_repetitions,
            plant_calibration_stable_samples=config.stable_sample_count,plant_calibration_response_observation_limit=config.response_observation_limit,plant_calibration_vision_liveness_timeout_s=config.vision_liveness_timeout_s,
            plant_calibration_minimum_response_um=config.minimum_response_um,plant_calibration_stability_tolerance_um=config.stability_tolerance_um,
            plant_calibration_minimum_response_wait_s=config.minimum_response_wait_s,
            plant_calibration_baseline_wait_s=config.baseline_wait_s,
            plant_calibration_low_response_wait_s=config.low_response_wait_s,
            plant_calibration_stability_duration_s=config.stability_duration_s,
            continuous_phase_oil=config.continuous_phase_oil,surfactant_name=config.surfactant_name,
            surfactant_concentration_percent=config.surfactant_concentration_percent,surfactant_concentration_basis=config.surfactant_concentration_basis,
            aqueous_phase=config.aqueous_phase,calibration_temperature_c=config.temperature_c,
            recognition_roi=recognition_roi,
        )
        self.result=None; self._running=True; self.refresh_status()
        self.app.task(
            lambda:self._prepare_and_run(config),
            self._completed,self._failed,
        )

    def _prepare_and_run(self,config):
        """Prepare vision and safety services without requiring the initialization page."""
        snapshot=self.app.orchestrator.get_snapshot()
        state=str(getattr(getattr(snapshot,"system_state",None),"value",getattr(snapshot,"system_state",""))).upper()
        if state!="INITIALIZED":
            self.app.configure_prepare_initialize()
        configure_generation=getattr(self.app.orchestrator,"configure_generation_measurement",None)
        if callable(configure_generation) and hasattr(config,"channel_height_um"):
            configure_generation(
                channel_height_um=config.channel_height_um,
                channel_width_um=config.channel_width_um,
                volume_correction_factor=config.volume_correction_factor,
            )
        return self.app.orchestrator.run_plant_calibration_experiment(config)

    def _completed(self,result):
        result.require_accepted()
        self.result=result; self._running=False; self.refresh_status()
        diagnostics=result.diagnostics
        validation_details="\n".join(
            f"{item['trial_id']}：预测 {item['predicted_change_um']:+.3f} μm / 实测 {item['observed_change_um']:+.3f} μm，MAE {item['mae_um']:.3f} μm"
            for item in diagnostics["trials"] if "predicted_change_um" in item
        )
        repeatability="；".join(
            f"{name.upper()}：{item['detected_count']}/{item['trial_count']} 次确认响应，跨轮基线跨度 {item['baseline_span_um']:.3f} μm"
            for name,item in diagnostics["channels"].items() if name in {"q1","q2"} and item["trial_count"]
        )
        channel_status=(
            f"Q1 {'已辨识候选方向' if result.record.q1_output_gain > 0.0 else '本次未辨识出有效响应，暂不分配控制量'}；"
            f"Q2 {'已辨识候选方向' if result.record.q2_output_gain > 0.0 else '本次未辨识出有效响应，暂不分配控制量'}"
        )
        QMessageBox.information(
            self,"自动标定成功：独立验证已通过",
            f"已完成 {len(result.measurements)} 次阶跃，泵已安全停止。\n"
            f"响应延迟：{result.record.response_delay_median_ms:.1f} ± {result.record.response_delay_uncertainty_ms:.1f} ms\n"
            f"Q1/Q2 对数直径灵敏度：{result.record.q1_log_diameter_sensitivity:.6f} / {result.record.q2_log_diameter_sensitivity:.6f}\n"
            f"FOPDT：τ={result.record.response_time_constant_ms:.1f} ms，拟合 MAE={result.record.model_fit_mae_um:.3f} μm，NRMSE={result.record.model_fit_nrmse:.3f}\n"
            f"独立验证：MAE={result.record.validation_mae_um:.3f} μm，NRMSE={result.record.validation_nrmse:.3f}；PI {'已授权' if result.record.validated_for_pi else '未授权'}，MPC 当前模型 {'验证通过' if result.record.validated_for_mpc else '尚未通过；原始数据仍可建模'}\n"
            f"验证标准：MAE ≤ {result.config.validation_mae_limit_um:g} μm，NRMSE ≤ {result.config.validation_nrmse_limit:g}；观测数 {result.record.validation_sample_count}\n"
            f"{validation_details}\n{repeatability}\n"
            "稳定但未检测到响应不等于故障或零增益；验证未通过表示预测误差或证据不足，不能由此判断有空气。\n"
            f"PI：Kp={result.record.controller_kp:.6f}，Ki={result.record.controller_ki:.6f}，Kd=0\n"
            f"通道结论：{channel_status}\n"
            f"局部有效流量：Q1 {result.record.q1_min:.3f}–{result.record.q1_max:.3f}，Q2 {result.record.q2_min:.3f}–{result.record.q2_max:.3f} μL/min",
        )
        self._save()

    def _failed(self,exc):
        self._running=False; self.refresh_status()
        try:
            snapshot=self.app.orchestrator.get_snapshot()
            state=str(getattr(snapshot.system_state,"value","")).upper()
            status=str((snapshot.plant_calibration_experiment or {}).get("status",""))
        except Exception: state=""; status=""
        if "cancelled by a lifecycle transition" in str(exc) and state in {"PAUSED","STOPPED"}:
            QMessageBox.information(self,"标定已中止","自动标定已由暂停或停止操作中止，泵已进入安全状态。")
        elif status=="insufficient_response" and state=="STOPPED":
            QMessageBox.information(self,"采集已结束：当前工作点尚不能整定 PID",str(exc))
        elif status=="validation_failed" and state=="STOPPED":
            QMessageBox.information(self,"标定未成功：独立验证未通过",str(exc))
        else:self.app.error("自动标定失败",str(exc))

    def _pause(self):
        answer=QMessageBox.question(self,"暂停并中止标定","暂停会立即安全停泵并使本次标定结果作废，不能从当前阶跃继续。是否暂停？")
        if answer==QMessageBox.StandardButton.Yes:
            self.pause_button.setEnabled(False); self.app.task(self.app.orchestrator.pause)

    def _stop(self):
        answer=QMessageBox.question(self,"停止标定","确定终止本次标定并执行安全停泵吗？")
        if answer==QMessageBox.StandardButton.Yes:
            self.stop_button.setEnabled(False); self.app.task(self.app.orchestrator.stop)

    def _save(self):
        if self.result is None:return
        default_dir=Path(str(self.app.frontend_config.get("plant_calibration_dir",ensure_user_subdir("calibrations"))))
        default_name=f"plant_calibration_{time.strftime('%Y%m%d_%H%M%S')}.json"
        selected,_=QFileDialog.getSaveFileName(self,"选择泵-芯片动力学标定保存位置",str(default_dir/default_name),"JSON 文件 (*.json)")
        if not selected:return
        path=Path(selected)
        if not path.suffix:path=path.with_suffix(".json")
        self.save_button.setEnabled(False)
        self.app.task(lambda:self.app.orchestrator.save_plant_calibration_experiment(self.result,str(path)),self._saved)

    def _saved(self,saved):
        from .private_chip_dialog import calibration_archive_note

        use_mpc=False
        if self.app.frontend_config.get("bo_identification_for_mpc",False):
            record=PlantCalibrationRecord.from_mapping(dict(saved["record"]))
            use_mpc=record.authorized_for_mpc
        self.app.save(
            plant_calibration_dir=str(Path(saved["path"]).parent),plant_calibration_path=str(saved["path"]),plant_calibration=dict(saved["record"]),
            **({"feedback_controller":"MPC","bo_identification_for_mpc":False} if use_mpc else {}),
        )
        parameter_page=self.app.pages.get("parameter") if hasattr(self.app,"pages") else None
        if parameter_page is not None and hasattr(parameter_page,"plant_calibration_path"):parameter_page.plant_calibration_path.setText(str(saved["path"]))
        if use_mpc and parameter_page is not None and hasattr(parameter_page,"feedback_controller"):
            parameter_page.feedback_controller.setCurrentIndex(parameter_page.feedback_controller.findData("MPC"))
        self.result=None; self.refresh_status()
        QMessageBox.information(
            self,"标定文件已保存",
            f"可加载标定：\n{saved['path']}\n\n原始阶跃测量：\n{saved['measurements_path']}\n\n"
            f"MPC 训练数据：\n{saved.get('mpc_training_path') or '本次未导出'}\n\n"
            "已自动选入标定参数。请点击“初始化”加载，通过设备检查后可开始闭环。参数页可选择 PI/PID 或 MPC；MPC 要求正式标定通过独立动态验证，训练数据包不能直接启用。"
            +calibration_archive_note(saved),
        )

    def refresh_status(self):
        try:
            snapshot=self.app.orchestrator.get_snapshot()
            state=str(getattr(getattr(snapshot,"system_state",None),"value",getattr(snapshot,"system_state",""))).upper()
            experiment=dict(getattr(snapshot,"plant_calibration_experiment",None) or {})
        except Exception as exc:
            self.status_label.setText(f"状态读取失败：{exc}"); return
        completed=int(experiment.get("completed_trials",0) or 0); total=int(experiment.get("total_trials",0) or 0)
        self.progress.setRange(0,max(1,total)); self.progress.setValue(min(completed,max(1,total))); self.progress.setFormat(f"{completed} / {total}")
        phase=str(experiment.get("phase","") or "未运行"); reason=str(experiment.get("reason","") or "")
        verification=dict(getattr(self.app,"device_verification",{}) or {})
        camera_verified=bool(verification.get("camera",False))
        pump_write_verified=bool(verification.get("pump_write",False))
        preparable=state in {"IDLE","CONFIGURED","VIDEO_READY","INITIALIZED","STOPPED","ERROR"}
        if not camera_verified:readiness="尚缺：本次相机测试取帧和像素/管道标定配置"
        elif not pump_write_verified:readiness="尚缺：写入 Q1/Q2 并回读校验"
        elif state=="INITIALIZED":readiness="启动条件已满足"
        elif preparable:readiness="启动条件已满足；开始后将自动准备视觉服务和安全运行环境"
        else:readiness="当前任务尚未停止，不能开始新的标定"
        sample_detail=""
        if experiment.get("sample_mode")=="valid_droplet_count":
            baseline_valid=int(experiment.get("baseline_valid_droplets",0) or 0); baseline_required=int(experiment.get("baseline_required_droplets",0) or 0)
            response_valid=int(experiment.get("response_valid_droplets",0) or 0); response_required=int(experiment.get("response_required_droplets",0) or 0)
            response_limit=int(experiment.get("response_observation_limit",0) or 0)
            baseline_drift=experiment.get("baseline_median_drift_um"); baseline_tolerance=experiment.get("baseline_effective_tolerance_um")
            response_drift=experiment.get("response_median_drift_um"); response_tolerance=experiment.get("response_effective_tolerance_um")
            response_scale=experiment.get("response_pixel_to_micron"); response_threshold=experiment.get("response_detection_threshold_um")
            response_scale_source=str(experiment.get("response_scale_source","") or "--")
            fmt=lambda value:"--" if value is None else f"{float(value):.3f}"
            classification=str(experiment.get("response_classification","") or "")
            response_state="低响应已记录" if classification=="below_detection_threshold" else ("已检测" if experiment.get("response_detected") else "尚未检测")
            sample_detail=(
                f"\n有效液滴：基线 {baseline_valid}/{baseline_required}；响应 {response_valid}（稳定窗 {response_required}，最少观察 {response_limit or '--'}）"
                f"\n基线漂移/有效阈值：{fmt(baseline_drift)} / {fmt(baseline_tolerance)} μm"
                f"\n阶跃响应：{response_state}；响应漂移/有效阈值：{fmt(response_drift)} / {fmt(response_tolerance)} μm"
                f"\n实时比例/响应阈值：{fmt(response_scale)} μm/px（{response_scale_source}）/ {fmt(response_threshold)} μm"
            )
        for key,label in (("baseline_wait_remaining_s","基线等待剩余"),("response_wait_remaining_s","响应等待剩余"),("low_response_wait_remaining_s","低响应观察等待剩余")):
            if key in experiment:sample_detail+=f"\n{label}：{float(experiment[key]):.1f} s"
        self.status_label.setText(f"准备状态：{readiness}\n系统状态：{state}\n实验状态：{experiment.get('status','idle')}\n当前步骤：{phase}"+sample_detail+(f"\n说明：{reason}" if reason else ""))
        calibrating=state=="CALIBRATING"
        self._running=calibrating or self._running
        self.start_button.setEnabled(camera_verified and pump_write_verified and preparable and not self._running and self.result is None)
        self.pause_button.setEnabled(calibrating)
        self.stop_button.setEnabled(state in {"CALIBRATING","PAUSED"} and (calibrating or experiment.get("status") in {"running","cancelled"}))
        self.save_button.setEnabled(self.result is not None and not calibrating)
        for widget in self._config_widgets:widget.setEnabled(not calibrating and self.result is None)
        parent=self.parent()
        if parent is not None and hasattr(parent,"refresh_calibration_status"):parent.refresh_calibration_status(snapshot)

    def closeEvent(self,event:QCloseEvent):
        try: state=str(getattr(self.app.orchestrator.get_snapshot().system_state,"value","")).upper()
        except Exception: state=""
        if self._running or state=="CALIBRATING":
            QMessageBox.warning(self,"标定仍在运行","请先使用“暂停并中止”或“停止标定”，确认安全停泵后再关闭窗口。")
            event.ignore(); return
        self.timer.stop(); super().closeEvent(event)


class PumpPage(Page):
    def __init__(self, app):
        super().__init__(app); cfg=app.frontend_config
        layout=QVBoxLayout(self); layout.addWidget(app.title("泵机识别与读写","扫描串口、验证泵协议、读取通道并安全写入回读"))
        box=QGroupBox("泵机通信"); form=QFormLayout(box)
        self.ports=QComboBox(); form.addRow("发现的串口",self.ports)
        scan=QPushButton("扫描串口设备"); set_button_role(scan,"secondary"); scan.clicked.connect(self.scan_ports); form.addRow("",scan)
        self.address=self.number_field(form,"泵地址",cfg.get("pump_address",1),1,31,integer=True); self.baud=self.number_field(form,"波特率",cfg.get("pump_baudrate",1200),1,2000000,integer=True,suffix="baud")
        self.parity=QComboBox(); self.parity.addItems(["E","N"]); self.parity.setCurrentText(str(cfg.get("pump_parity","E"))); form.addRow("校验位",self.parity)
        self.q1=self.number_field(form,"写入 Q1",cfg.get("initial_q1",50),DEFAULT_BO_Q1_RANGE[0],DEFAULT_BO_Q1_RANGE[1],decimals=2,suffix="μL/min"); self.q2=self.number_field(form,"写入 Q2",cfg.get("initial_q2",20),DEFAULT_BO_Q2_RANGE[0],DEFAULT_BO_Q2_RANGE[1],decimals=2,suffix="μL/min")
        actions=QWidget(); row=QHBoxLayout(actions); row.setContentsMargins(0,0,0,0)
        read=QPushButton("连接并读取全部数据"); set_button_role(read,"secondary"); read.clicked.connect(self.read_pump); write=QPushButton("写入 Q1/Q2 并回读校验"); set_button_role(write,"warning"); write.clicked.connect(self.write_pump); row.addWidget(read); row.addWidget(write); form.addRow("",actions)
        self.result=QPlainTextEdit(); self.result.setReadOnly(True); form.addRow("识别与读写结果",self.result)
        layout.addWidget(box)
        calibration_note=QLabel("Q1/Q2 写入回读成功后，请前往“运行监控”页面启动泵动力学标定，并同步观察实时视频。")
        calibration_note.setWordWrap(True); calibration_note.setObjectName("formHint"); layout.addWidget(calibration_note)
        layout.addStretch()
        self.ports.currentIndexChanged.connect(self._invalidate_pump_verification)
        self.address.valueChanged.connect(self._invalidate_pump_verification)
        self.baud.valueChanged.connect(self._invalidate_pump_verification)
        self.parity.currentTextChanged.connect(self._invalidate_pump_verification)
        self.q1.valueChanged.connect(self._invalidate_pump_verification)
        self.q2.valueChanged.connect(self._invalidate_pump_verification)

    def _invalidate_pump_verification(self, *_args):
        self.app.device_verification["pump"]=False
        self.app.device_verification["pump_write"]=False

    def on_show(self):
        if self.ports.count()==0: self.scan_ports()

    def scan_ports(self):
        self._invalidate_pump_verification()
        self.result.setPlainText("正在枚举串口设备…")
        def operation():
            from serial.tools import list_ports
            return [{"device":p.device,"description":p.description,"manufacturer":p.manufacturer,"product":p.product,"serial_number":p.serial_number,"vid":p.vid,"pid":p.pid,"hwid":p.hwid} for p in list_ports.comports()]
        self.app.task(operation,self.ports_done,lambda exc:self.result.setPlainText(f"串口扫描失败: {exc}"))

    def ports_done(self, ports):
        configured=str(self.app.frontend_config.get("pump_port","")).upper(); self.ports.clear()
        ranked=sorted(ports,key=lambda p:(0 if any(x in str(p).lower() for x in ("usb","serial","ch340","cp210","ftdi")) else 1,str(p.get("device"))))
        for port in ranked:
            label=f"{port['device']} | {port.get('description') or '串口设备'}"; self.ports.addItem(label,port)
            if str(port["device"]).upper()==configured: self.ports.setCurrentIndex(self.ports.count()-1)
        self.result.setPlainText(f"发现 {len(ranked)} 个串口候选。识别泵机需要继续执行协议读取。\n"+json.dumps(ranked,ensure_ascii=False,indent=2,default=str))

    def values(self):
        data=self.ports.currentData()
        if not data: raise ValueError("未发现或未选择串口设备")
        address=self.address.value(); baud=self.baud.value(); q1=self.q1.value(); q2=self.q2.value()
        if not 1<=address<=31: raise ValueError("泵地址必须为 1–31")
        if not DEFAULT_BO_Q1_RANGE[0]<=q1<=DEFAULT_BO_Q1_RANGE[1] or not DEFAULT_BO_Q2_RANGE[0]<=q2<=DEFAULT_BO_Q2_RANGE[1]:
            raise ValueError("流量必须满足 Q1=20–200、Q2=5–25 μL/min")
        if q1 < q2 + 0.2: raise ValueError("油相 Q1 必须至少比水相 Q2 大 0.2 uL/min")
        return {"port":str(data["device"]),"address":address,"baudrate":baud,"parity":self.parity.currentText(),"q1":q1,"q2":q2}

    def read_pump(self):
        try: values=self.values()
        except ValueError as exc: return self.app.error("泵机参数错误",str(exc))
        self.result.setPlainText("正在打开串口并用 RSS/RSE/RSP 协议识别泵机…")
        def operation():
            return self.app.orchestrator.read_pump_configuration(
                port=values["port"], address=values["address"],
                baudrate=values["baudrate"], parity=values["parity"],
            )
        self.app.task(operation,lambda result:self.pump_done("读取",values,result),lambda exc:self.result.setPlainText(f"泵机读取失败: {exc}"))

    def write_pump(self):
        try: values=self.values()
        except ValueError as exc: return self.app.error("泵机参数错误",str(exc))
        answer=QMessageBox.question(self,"确认写入","将写入 Q1/Q2，执行回读校验，并短暂启动后立即安全停止。是否继续？")
        if answer!=QMessageBox.StandardButton.Yes: return
        self.result.setPlainText("正在写入泵参数并回读校验…")
        self.app.task(lambda:self.app.orchestrator.run_pump_interaction_test(**values),lambda result:self.pump_done("写入",values,result),lambda exc:self.result.setPlainText(f"泵机写入失败: {exc}"))

    def pump_done(self, action, values, result):
        recognized=bool((result or {}).get("recognized_as_pump",(result or {}).get("ok",False)))
        self.app.device_verification["pump"]=recognized
        if action=="写入":self.app.device_verification["pump_write"]=bool(recognized and (result or {}).get("ok",False))
        elif not recognized:self.app.device_verification["pump_write"]=False
        self.result.setPlainText(f"{action}完成；泵机协议识别: {'成功' if recognized else '失败'}\n"+json.dumps(result,ensure_ascii=False,indent=2,default=str))
        if recognized: self.app.save(pump_port=values["port"],pump_address=values["address"],pump_baudrate=values["baudrate"],pump_parity=str((result or {}).get("connected_parity") or values["parity"]),initial_q1=values["q1"],initial_q2=values["q2"])
        else: self.app.error("未识别到泵机","串口可以打开，但设备没有返回有效泵协议数据。请检查地址、波特率和线缆。")


class InitPage(Page):
    def __init__(self, app):
        super().__init__(app)
        layout=QVBoxLayout(self)
        layout.addWidget(app.title("系统初始化","确认已验证配置并启动视频、泵通信和控制服务"))
        self.readiness=QLabel("正在检查配置…"); self.readiness.setObjectName("statusAlert"); self.readiness.setWordWrap(True); layout.addWidget(self.readiness)
        cards=QGridLayout(); cards.setSpacing(12)
        self.source_card=HealthCard("视频与相机")
        self.roi_card=HealthCard("ROI 与标定")
        self.pump_card=HealthCard("泵机通信")
        self.flow_card=HealthCard("初始流量")
        cards.addWidget(self.source_card,0,0); cards.addWidget(self.roi_card,0,1); cards.addWidget(self.pump_card,1,0); cards.addWidget(self.flow_card,1,1)
        cards.setColumnStretch(0,1); cards.setColumnStretch(1,1); layout.addLayout(cards)
        actions=QHBoxLayout()
        self.status=QLabel("未初始化"); self.status.setObjectName("runtimeStateBadge"); actions.addWidget(self.status); actions.addStretch()
        self.back_button=QPushButton("返回泵机配置"); set_button_role(self.back_button,"secondary"); self.back_button.clicked.connect(self._go_back); actions.addWidget(self.back_button)
        self.button=QPushButton("确认配置并初始化系统"); self.button.clicked.connect(self.initialize); actions.addWidget(self.button)
        layout.addLayout(actions); layout.addStretch()
        self._back_target="pump"

    def on_show(self):
        cfg=self.app.frontend_config
        verification=dict(getattr(self.app,"device_verification",{}) or {})
        source_type=str(cfg.get("video_source_type","") or "")
        source_value=str(cfg.get("video_source","") or "")
        is_file=source_type=="file"
        self._back_target="video" if is_file else "pump"
        self.back_button.setText("返回相机与 ROI 配置" if is_file else "返回泵机配置")
        file_available=is_file and bool(source_value) and Path(source_value).is_file()
        camera_verified=bool(verification.get("camera",False))
        if is_file and file_available:self.source_card.set_status("ok","文件可用",f"本地视频 · {Path(source_value).name}")
        elif is_file and source_value:self.source_card.set_status("error","文件不可用",f"已保存路径不存在 · {source_value}")
        elif not is_file and source_value and camera_verified:self.source_card.set_status("ok","本次已验证",f"实时相机 · 设备 {source_value} · 后端 {cfg.get('camera_backend','--') or '--'}")
        elif not is_file and source_value:self.source_card.set_status("warning","仅保存配置",f"设备 {source_value} 尚未在本次启动中测试取帧")
        else:self.source_card.set_status("error","缺失","尚未选择视频来源")
        roi=dict(cfg.get("recognition_roi",{}) or {})
        roi_state="已启用" if roi.get("enabled") else "整帧识别"
        calibration=dict(cfg.get("calibration",{}) or {})
        channel_cal=bool(roi.get("channel_calibration_enabled",False))
        if calibration:self.roi_card.set_status("ok","配置可用",f"{roi_state} · 已保存版本化像素标定")
        elif channel_cal:self.roi_card.set_status("warning","待初始化检定",f"{roi_state} · 配置的生成区管宽 {float(roi.get('channel_width_um',50.0)):g} μm 尚未实际检定")
        else:self.roi_card.set_status("warning","仅保存配置",f"{roi_state} · 闭环前需要版本化标定")
        port=str(cfg.get("pump_port","") or "").strip().upper()
        pump_verified=bool(verification.get("pump",False))
        if port and pump_verified:self.pump_card.set_status("ok","本次已验证",f"{port} · 地址 {int(cfg.get('pump_address',1))} · {int(cfg.get('pump_baudrate',1200))} baud · {cfg.get('pump_parity','E')}")
        elif port:self.pump_card.set_status("warning","仅保存配置",f"{port} 尚未在本次启动中完成泵协议读取与回读校验")
        elif is_file:self.pump_card.set_status("idle","本地模式","本地视频预览允许不连接泵机")
        else:self.pump_card.set_status("error","未验证","请返回泵机页面完成协议识别与回读校验")
        q1=float(cfg.get("initial_q1",50)); q2=float(cfg.get("initial_q2",20))
        flow_ok=DEFAULT_BO_Q1_RANGE[0]<=q1<=DEFAULT_BO_Q1_RANGE[1] and DEFAULT_BO_Q2_RANGE[0]<=q2<=DEFAULT_BO_Q2_RANGE[1] and q1>=q2+0.2
        self.flow_card.set_status("idle" if flow_ok else "error","已保存" if flow_ok else "无效",f"Q1 {q1:g} / Q2 {q2:g} μL/min · 初始化时才会写入泵机")
        source_ready=file_available if is_file else (bool(source_value) and camera_verified)
        pump_ready=is_file or (bool(port) and pump_verified)
        ready=source_ready and pump_ready and flow_ok
        missing=[]
        if not source_ready:missing.append("本次相机测试取帧" if not is_file else "有效的本地视频文件")
        if not pump_ready:missing.append("本次泵协议读取与回读校验")
        calibration_note="；当前缺少版本化标定，只能完成预览初始化，实验前检查会禁止闭环" if not calibration and not channel_cal else ""
        readiness_text="本次会话的设备验证已完成，可以初始化" if ready else "不能初始化，尚缺："+"、".join(missing or ["有效配置"])
        self.readiness.setProperty("status","ok" if ready else "error"); self.readiness.setText(readiness_text+calibration_note); self.readiness.style().unpolish(self.readiness); self.readiness.style().polish(self.readiness)
        self.button.setEnabled(ready)

    def _go_back(self):self.app.show_page(self._back_target)

    def initialize(self):
        cfg=self.app.frontend_config
        try:
            q1,q2=float(cfg.get("initial_q1",50)),float(cfg.get("initial_q2",20)); address,baud=int(cfg.get("pump_address",1)),int(cfg.get("pump_baudrate",1200)); port=str(cfg.get("pump_port","") or "").strip().upper()
            if baud<=0 or not 1<=address<=31: raise ValueError("泵地址必须为 1–31，波特率必须为正数")
            if not DEFAULT_BO_Q1_RANGE[0]<=q1<=DEFAULT_BO_Q1_RANGE[1] or not DEFAULT_BO_Q2_RANGE[0]<=q2<=DEFAULT_BO_Q2_RANGE[1]:
                raise ValueError("流量必须满足 Q1=20–200、Q2=5–25 μL/min")
            if q1<q2+0.2: raise ValueError("油相 Q1 必须至少比水相 Q2 大 0.2 μL/min")
            verification=dict(getattr(self.app,"device_verification",{}) or {})
            if cfg.get("video_source_type")=="file":
                if not Path(str(cfg.get("video_source","") or "")).is_file(): raise ValueError("本地视频文件不存在")
            elif not verification.get("camera",False): raise ValueError("相机尚未在本次启动中成功测试取帧")
            if cfg.get("video_source_type")!="file" and (not port or not verification.get("pump",False)): raise ValueError("泵机尚未在本次启动中完成协议识别与回读校验")
        except ValueError as exc: return self.app.error("初始化参数错误",str(exc))
        self.app.save(initial_q1=q1,initial_q2=q2,pump_port=port,pump_address=address,pump_baudrate=baud,pump_parity=str(cfg.get("pump_parity","E")))
        self.status.setText("初始化中…"); self.app.task(self.app.configure_prepare_initialize,self.done,self.failed,self.button)

    def done(self,_=None): self.status.setText("初始化完成"); self.app.show_page("monitor")
    def failed(self,exc): self.status.setText("初始化失败"); self.app.error("初始化失败",str(exc))


class DropletGalleryDialog(QDialog):
    """Closable, non-modal full-frame evidence view for one completed period."""

    def __init__(self, gallery, parent=None):
        super().__init__(parent)
        self.setWindowTitle("上一控制周期完整识别帧")
        self.resize(1180, 760)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        layout = QVBoxLayout(self)
        period_id = int(gallery.get("period_id", 0) or 0)
        frames = list(gallery.get("frames", []) or [])
        unique_droplet_count = int(gallery.get("droplet_count", 0) or 0)
        reason = str(gallery.get("reason", "") or "")
        summary = QLabel(
            f"控制周期：{period_id or '--'}    采样识别帧：{len(frames)}    "
            f"不同有效液滴轨迹：{unique_droplet_count}\n"
            "绿色矩形表示生成区内已配对的完整塞状液滴，橙色矩形表示该帧同时穿过计数线，"
            "蓝色细线为计数线；帧号、轨迹 ID 和直径信息统一显示在图像下方。"
            + (f"\n说明：{reason}" if reason and reason != "ok" else "")
        )
        summary.setWordWrap(True)
        layout.addWidget(summary)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        content = QWidget(scroll)
        grid = QGridLayout(content)
        grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        if not frames:
            empty = QLabel("该周期没有可显示的完整采样识别帧。")
            empty.setAlignment(Qt.AlignCenter)
            grid.addWidget(empty, 0, 0)
        for index, item in enumerate(frames):
            frame_id = int(item.get("frame_id", 0) or 0)
            valid_count = int(item.get("valid_droplet_count", 0) or 0)
            crossed_count = int(item.get("crossed_droplet_count", 0) or 0)
            card = QGroupBox(f"采样帧 #{frame_id}")
            card_layout = QVBoxLayout(card)
            image_label = QLabel("图像不可用")
            image_label.setAlignment(Qt.AlignCenter)
            image_label.setMinimumSize(500, 280)
            image_label.setStyleSheet("background:#080c12;color:#94a3b8")
            try:
                image = QImage.fromData(base64.b64decode(item.get("image_jpeg_base64", "")))
                if not image.isNull():
                    image_label.setPixmap(
                        QPixmap.fromImage(image).scaled(
                            520, 360, Qt.KeepAspectRatio, Qt.SmoothTransformation
                        )
                    )
            except Exception:
                pass
            average = item.get("average_diameter_um")
            average_text = "--" if average is None else f"{float(average):.2f} μm"
            track_ids = ", ".join(str(value) for value in item.get("valid_track_ids", []) or []) or "无"
            timestamp = float(item.get("timestamp", 0.0) or 0.0)
            image_width = int(item.get("width", 0) or 0)
            image_height = int(item.get("height", 0) or 0)
            droplet_details = []
            for droplet in item.get("valid_droplets", []) or []:
                track_id = int(droplet.get("track_id", 0) or 0)
                diameter_um = float(droplet.get("diameter_um", 0.0) or 0.0)
                state = "穿线" if track_id in set(item.get("crossed_track_ids", []) or []) else "识别"
                plug_length = droplet.get("plug_length_um")
                length_text = (
                    f"，塞长 {float(plug_length):.2f} μm"
                    if plug_length is not None
                    else ""
                )
                droplet_details.append(
                    f"ID {track_id}：等效直径 {diameter_um:.2f} μm{length_text}（{state}）"
                )
            droplet_text = "；".join(droplet_details) or "无"
            detail = QLabel(
                f"帧号：{frame_id}    时间戳：{timestamp:.3f} s    "
                f"图像：{image_width}×{image_height} px\n"
                f"有效液滴：{valid_count}    本帧穿线：{crossed_count}    "
                f"平均直径：{average_text}    有效轨迹 ID：{track_ids}\n"
                f"液滴明细：{droplet_text}"
            )
            detail.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            detail.setWordWrap(True)
            card_layout.addWidget(image_label)
            card_layout.addWidget(detail)
            grid.addWidget(card, index // 2, index % 2)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)
        close_button = QPushButton("关闭")
        close_button.clicked.connect(self.close)
        close_row = QHBoxLayout()
        close_row.addStretch()
        close_row.addWidget(close_button)
        layout.addLayout(close_row)


class MonitorPage(Page):
    def __init__(self, app):
        super().__init__(app)
        self.last_frame = -1
        self._display_times = deque(maxlen=120)
        self._status_thread = None
        self._status_poller = None
        self._last_control_status_ts = 0.0
        self._gallery_dialog = None
        self._replay_dialog = None
        self._calibration_dialog = None
        layout = QVBoxLayout(self)
        layout.addWidget(app.title("运行监控", "视频、识别、泵机与 PID 状态分别刷新"))
        control_bar=QFrame(); control_bar.setObjectName("controlBar"); control_layout=QVBoxLayout(control_bar); control_layout.setContentsMargins(10,8,10,8); control_layout.setSpacing(7)
        lifecycle=QHBoxLayout(); lifecycle.setSpacing(7)
        self.state_badge=QLabel("等待状态"); self.state_badge.setObjectName("runtimeStateBadge"); lifecycle.addWidget(self.state_badge)
        self.action_buttons={}
        initialize_button=QPushButton("初始化"); set_button_role(initialize_button,"secondary"); initialize_button.clicked.connect(lambda:app.task(app.configure_prepare_initialize)); lifecycle.addWidget(initialize_button); self.action_buttons["初始化"]=initialize_button
        start_button=QPushButton("开始"); start_button.clicked.connect(lambda:app.task(app.orchestrator.start)); lifecycle.addWidget(start_button); self.action_buttons["开始"]=start_button
        self.pause_button=QPushButton("暂停"); set_button_role(self.pause_button,"secondary"); self.pause_button.clicked.connect(self._pause_or_resume); lifecycle.addWidget(self.pause_button); self.action_buttons["暂停/继续"]=self.pause_button
        self.stop_button=QPushButton("停止"); set_button_role(self.stop_button,"danger"); self.stop_button.clicked.connect(self._stop_pid); lifecycle.addWidget(self.stop_button)
        safety_button=QPushButton("复位安全锁"); set_button_role(safety_button,"warning"); safety_button.clicked.connect(lambda:app.task(app.orchestrator.reset_safety_latch)); lifecycle.addWidget(safety_button); self.action_buttons["复位安全锁"]=safety_button
        lifecycle.addStretch()
        self.fps_label=QLabel("视频显示：0.0 / 30 FPS"); self.fps_label.setObjectName("fpsLabel"); lifecycle.addWidget(self.fps_label)
        calibration_tools=QHBoxLayout(); calibration_tools.setSpacing(7); calibration_tools.addWidget(QLabel("泵动力学标定"))
        self.plant_calibration_button=QPushButton("打开标定窗口"); set_button_role(self.plant_calibration_button,"warning"); self.plant_calibration_button.clicked.connect(self._open_plant_calibration); calibration_tools.addWidget(self.plant_calibration_button)
        self.bo_identification_button=QPushButton("BO后辨识与MPC准备"); set_button_role(self.bo_identification_button,"secondary"); self.bo_identification_button.clicked.connect(self._prepare_bo_identification); calibration_tools.addWidget(self.bo_identification_button)
        self.plant_calibration_button.setToolTip("打开非模态标定窗口；运行监控视频会继续实时刷新")
        self.private_chip_button=QPushButton("新芯片／共库适配")
        set_button_role(self.private_chip_button,"secondary")
        self.private_chip_button.clicked.connect(self._open_private_chip)
        calibration_tools.addWidget(self.private_chip_button)
        self.plant_calibration_summary=QLabel("Q1/Q2 写入回读后可启动；视频将在左侧持续显示"); self.plant_calibration_summary.setObjectName("mutedText"); self.plant_calibration_summary.setWordWrap(True); calibration_tools.addWidget(self.plant_calibration_summary,1)
        tools=QHBoxLayout(); tools.setSpacing(7); tools.addWidget(QLabel("实验工具"))
        self.preflight_button=QPushButton("实验前检查"); set_button_role(self.preflight_button,"secondary"); self.preflight_button.clicked.connect(self._run_preflight); tools.addWidget(self.preflight_button)
        self.bo_button=QPushButton("BO 寻优"); set_button_role(self.bo_button,"warning"); self.bo_button.clicked.connect(self._start_bo); tools.addWidget(self.bo_button)
        self.accept_bo_button=QPushButton("接受未确认安全点"); set_button_role(self.accept_bo_button,"secondary"); self.accept_bo_button.clicked.connect(lambda:app.task(app.orchestrator.accept_unconfirmed_optimization_best,disable=self.accept_bo_button)); tools.addWidget(self.accept_bo_button)
        self.target_button=QPushButton("更改目标"); set_button_role(self.target_button,"secondary"); self.target_button.clicked.connect(self._change_target_diameter); tools.addWidget(self.target_button)
        self.disturbance_context_button=QPushButton("标记扰动阶段"); set_button_role(self.disturbance_context_button,"secondary"); self.disturbance_context_button.clicked.connect(self._set_disturbance_context); tools.addWidget(self.disturbance_context_button)
        self.promote_model_button=QPushButton("晋级候选模型"); set_button_role(self.promote_model_button,"warning"); self.promote_model_button.clicked.connect(self._promote_disturbance_candidate); tools.addWidget(self.promote_model_button)
        self.discard_model_button=QPushButton("丢弃候选模型"); set_button_role(self.discard_model_button,"secondary"); self.discard_model_button.clicked.connect(self._discard_disturbance_candidate); tools.addWidget(self.discard_model_button)
        tools.addSpacing(12); tools.addWidget(QLabel("数据"))
        self.save_data_button=QPushButton("保存数据"); set_button_role(self.save_data_button,"secondary"); self.save_data_button.clicked.connect(self._save_pid_data); tools.addWidget(self.save_data_button)
        self.import_data_button=QPushButton("导入数据"); set_button_role(self.import_data_button,"secondary"); self.import_data_button.clicked.connect(self._import_pid_data); tools.addWidget(self.import_data_button)
        self.gallery_button = QPushButton("上一周期识别帧")
        set_button_role(self.gallery_button,"secondary")
        self.gallery_button.clicked.connect(self._show_last_period_droplets)
        tools.addWidget(self.gallery_button); tools.addStretch()
        self.batch_button = QPushButton("PID 采集／分析帧数…")
        self.batch_button.clicked.connect(lambda: ControlBatchDialog(app, self).exec())
        calibration_tools.addWidget(self.batch_button)
        control_layout.addLayout(lifecycle); control_layout.addLayout(calibration_tools); control_layout.addLayout(tools); layout.addWidget(control_bar)

        row=QSplitter(Qt.Horizontal)
        self.video=QLabel("等待视频帧")
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setMinimumSize(480,320)
        self.video.setStyleSheet("background:#080c12;color:#8b98aa;border-radius:8px")
        row.addWidget(self.video)

        modules = QWidget(self)
        module_grid = QGridLayout(modules)
        module_grid.setContentsMargins(0, 0, 0, 0)
        self.system_panel = self._make_status_module(module_grid, "系统状态", 0, 0)
        self.vision_panel = self._make_status_module(module_grid, "液滴识别", 0, 1)
        self.pump_panel = self._make_status_module(module_grid, "泵状态", 1, 0)
        self.pid_panel = self._make_status_module(module_grid, "PID 控制", 1, 1)
        module_grid.setRowStretch(0, 1)
        module_grid.setRowStretch(1, 1)
        module_grid.setColumnStretch(0, 1)
        module_grid.setColumnStretch(1, 1)
        row.addWidget(modules)
        row.setStretchFactor(0,6); row.setStretchFactor(1,5); row.setSizes([620,480])
        layout.addWidget(row,1)

        self.video_timer=QTimer(self)
        self.video_timer.setTimerType(Qt.PreciseTimer)
        self.video_timer.setInterval(33)
        self.video_timer.timeout.connect(self.refresh_video)
        self.system_timer = QTimer(self)
        self.system_timer.setInterval(1000)
        self.system_timer.timeout.connect(self.refresh_system_panel)
        self.vision_timer = QTimer(self)
        self.vision_timer.setInterval(400)
        self.vision_timer.timeout.connect(self.refresh_vision_panel)
        self.pump_timer = QTimer(self)
        self.pump_timer.setInterval(700)
        self.pump_timer.timeout.connect(self.refresh_pump_panel)
        self._frame_error=""

    @staticmethod
    def _make_status_module(grid, title, row, column):
        box = QGroupBox(title)
        box_layout = QVBoxLayout(box)
        panel = StatusModule()
        panel.setMinimumSize(190, 150)
        box_layout.addWidget(panel)
        grid.addWidget(box, row, column)
        return panel

    def _pause_or_resume(self):
        try: snapshot=self.app.orchestrator.get_snapshot()
        except Exception as exc: return self.app.error("状态读取失败",str(exc))
        state=str(getattr(getattr(snapshot,"system_state",None),"value",getattr(snapshot,"system_state",""))).upper()
        operation=self.app.orchestrator.resume if state=="PAUSED" else self.app.orchestrator.pause
        self.app.task(operation,disable=self.pause_button)

    def _prepare_bo_identification(self):
        try:
            plan=self.app.orchestrator.get_target_workflow_status()
            if plan.get("stage")!="identification_required":
                QMessageBox.information(self,"目标定位流程",plan.get("reason", "请先完成当前目标的BO确认"))
                return
        except Exception as exc:
            self.app.error("无法准备工作点辨识",str(exc)); return
        def stopped(verified_plan):
            self.app.save(initial_q1=verified_plan["baseline_q1"],initial_q2=verified_plan["baseline_q2"],
                          target_diameter=verified_plan["target_diameter_um"],feedback_controller="PID",
                          bo_identification_for_mpc=True)
            self._open_plant_calibration()
        self.app.task(self.app.orchestrator.prepare_bo_identification,stopped,disable=self.bo_identification_button)

    def _open_plant_calibration(self):
        if self._calibration_dialog is None:
            self._calibration_dialog=PlantCalibrationExperimentDialog(self.app,self)
        self._calibration_dialog.show_for_current_state()

    def refresh_calibration_status(self,snapshot=None):
        try:
            snapshot=snapshot or self.app.orchestrator.get_snapshot()
            state=str(getattr(getattr(snapshot,"system_state",None),"value",getattr(snapshot,"system_state",""))).upper()
            experiment=dict(getattr(snapshot,"plant_calibration_experiment",None) or {})
            completed=int(experiment.get("completed_trials",0) or 0); total=int(experiment.get("total_trials",0) or 0)
            if state=="CALIBRATING":self.plant_calibration_button.setText(f"查看标定 {completed}/{total}")
            else:self.plant_calibration_button.setText("打开标定窗口")
            reason=str(experiment.get("reason","") or "")
            phase=str(experiment.get("phase","") or "")
            if state=="CALIBRATING":
                baseline_valid=int(experiment.get("baseline_valid_droplets",0) or 0); baseline_required=int(experiment.get("baseline_required_droplets",0) or 0)
                response_valid=int(experiment.get("response_valid_droplets",0) or 0); response_required=int(experiment.get("response_required_droplets",0) or 0)
                summary=f"{completed}/{total} · {phase or '等待'} · 基线液滴 {baseline_valid}/{baseline_required} · 响应液滴 {response_valid}/{response_required}"
            elif experiment.get("status") in {"completed","saved","failed","cancelled"}:
                summary=f"{experiment.get('status')} · {reason or phase or '无说明'}"
            else:summary="Q1/Q2 写入回读后可启动；视频将在左侧持续显示"
            self.plant_calibration_summary.setText(summary)
            self.plant_calibration_button.setToolTip(reason or "打开非模态标定窗口；运行监控视频会继续实时刷新")
        except Exception as exc:
            self.plant_calibration_button.setToolTip(f"标定状态读取失败：{exc}")

    def on_show(self):
        self.video_timer.start()
        self.system_timer.start()
        self.vision_timer.start()
        self.pump_timer.start()
        self.refresh()
        self._start_status_thread()

    def on_hide(self):
        self.video_timer.stop()
        self.system_timer.stop()
        self.vision_timer.stop()
        self.pump_timer.stop()
        self._stop_status_thread()

    def _show_last_period_droplets(self):
        self.app.task(
            self.app.orchestrator.get_last_control_period_droplets,
            self._open_droplet_gallery,
            disable=self.gallery_button,
        )

    def _run_preflight(self):
        self.app.task(self.app.orchestrator.run_preflight_check,self._show_preflight,disable=self.preflight_button)

    def _promote_disturbance_candidate(self):
        answer=QMessageBox.question(
            self,
            "晋级扰动候选模型",
            "候选模型已通过离线验证和成对影子对比。是否将其设为活动模型？\n"
            "此操作不会自动打开前馈授权。",
            QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer!=QMessageBox.StandardButton.Yes:return
        self.app.task(
            self.app.orchestrator.promote_disturbance_candidate_model,
            lambda result:QMessageBox.information(self,"模型已晋级",f"活动模型：{result.get('model_version','--')}\n前馈授权保持不变。"),
            disable=self.promote_model_button,
        )

    def _discard_disturbance_candidate(self):
        answer=QMessageBox.question(
            self,
            "丢弃候选模型",
            "确定丢弃当前尚未晋级的候选模型及其影子评分吗？",
            QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer==QMessageBox.StandardButton.Yes:
            self.app.task(
                self.app.orchestrator.discard_disturbance_candidate_model,
                disable=self.discard_model_button,
            )

    def _set_disturbance_context(self):
        cfg=self.app.frontend_config
        dialog=QDialog(self); dialog.setWindowTitle("标记扰动训练阶段")
        layout=QVBoxLayout(dialog)
        note=QLabel("阶段标签只影响扰动模型的数据分组和训练，不直接修改泵。正常运行请标记 baseline；实际施加扰动时切换 disturbed；扰动撤除后切换 recovery。")
        note.setWordWrap(True); layout.addWidget(note)
        form=QFormLayout(); name=QLineEdit(str(cfg.get("disturbance_name","scheduled-disturbance")))
        stage=QComboBox(); stage.addItem("基线 baseline","baseline"); stage.addItem("扰动 disturbed","disturbed"); stage.addItem("恢复 recovery","recovery")
        stage.setCurrentIndex(max(0,stage.findData(str(cfg.get("disturbance_stage","baseline")))))
        amplitude=QDoubleSpinBox(); amplitude.setRange(-1000000.0,1000000.0); amplitude.setDecimals(4); amplitude.setValue(float(cfg.get("disturbance_amplitude",0.0)))
        leading=QCheckBox("存在可提前观测信号"); leading.setChecked(False)
        lead_time=QDoubleSpinBox(); lead_time.setRange(0.0,10000000.0); lead_time.setDecimals(1); lead_time.setSuffix(" ms")
        signal_name=QLineEdit(str(cfg.get("leading_signal_name","")))
        form.addRow("扰动名称",name); form.addRow("阶段",stage); form.addRow("扰动幅度",amplitude); form.addRow("",leading); form.addRow("信号提前量",lead_time); form.addRow("提前信号名称",signal_name)
        layout.addLayout(form)
        buttons=QHBoxLayout(); cancel=QPushButton("取消"); apply_button=QPushButton("应用标签"); cancel.clicked.connect(dialog.reject); apply_button.clicked.connect(dialog.accept); buttons.addStretch(); buttons.addWidget(cancel); buttons.addWidget(apply_button); layout.addLayout(buttons)
        if dialog.exec()!=QDialog.DialogCode.Accepted:return
        stage_value=str(stage.currentData()); amplitude_value=0.0 if stage_value=="baseline" else float(amplitude.value())
        try:
            self.app.orchestrator.set_disturbance_context(
                disturbance_name=name.text().strip() or "scheduled-disturbance",
                disturbance_stage=stage_value,
                disturbance_amplitude=amplitude_value,
                leading_signal_available=leading.isChecked(),
                signal_lead_time_ms=float(lead_time.value()),
                leading_signal_name=signal_name.text().strip(),
            )
            self.app.save(disturbance_name=name.text().strip(),disturbance_stage=stage_value,disturbance_amplitude=amplitude_value,leading_signal_name=signal_name.text().strip())
            QMessageBox.information(self,"扰动标签已更新",f"当前阶段：{stage_value}\n幅度：{amplitude_value:g}")
        except Exception as exc:
            self.app.error("扰动标签设置失败",str(exc))

    def _show_preflight(self,result):
        issues=list((result or {}).get("issues",[]) or [])
        if not issues:
            QMessageBox.information(self,"实验前检查","检查通过：状态、停泵确认、像素标定和泵通信满足启动条件。")
            return
        QMessageBox.warning(self,"实验前检查未通过","\n".join(f"• {item}" for item in issues))

    def _start_bo(self):
        try:
            snapshot=self.app.orchestrator.get_snapshot()
            config=getattr(snapshot,"config",None)
            if config is None:
                raise RuntimeError("请先完成参数配置和系统初始化")
            target=float(config.target_diameter)
            plant_calibration=dict(getattr(snapshot,"plant_calibration",None) or {})
        except Exception as exc:
            QMessageBox.warning(self,"无法启动 BO",str(exc)); return

        dialog=QDialog(self); dialog.setWindowTitle("安全 BO 工作点寻优")
        layout=QVBoxLayout(dialog)
        note=QLabel("仅填写实际实验测得的泵到液滴响应延迟；串口应答时间不能作为响应延迟。BO 期间 PID 与前馈不写泵。")
        note.setWordWrap(True); layout.addWidget(note)
        form=QFormLayout(); fields={}
        calibrated_delay=plant_calibration.get("response_delay_median_ms","")
        calibrated_uncertainty=plant_calibration.get("response_delay_uncertainty_ms","")
        conservative_delay=(float(calibrated_delay)+float(calibrated_uncertainty)) if calibrated_delay not in (None,"") else ""
        defaults={
            "q1_min":DEFAULT_BO_Q1_RANGE[0], "q1_max":DEFAULT_BO_Q1_RANGE[1],
            "q2_min":DEFAULT_BO_Q2_RANGE[0], "q2_max":DEFAULT_BO_Q2_RANGE[1],
            "delay":calibrated_delay, "uncertainty":calibrated_uncertainty,
            "settling":conservative_delay,
            "source":plant_calibration.get("measurement_source","阶跃实验"), "periods":3,
            "tolerance_um":1.0, "max_cv":5.0, "min_valid_percent":90.0, "confirmations":3,
            "uncertainty_um":0.0, "confidence":95.0,
        }
        note.setText(note.text()+f" 当前目标 {target:g} μm；成功需同时满足尺寸误差、波动及有效测量比例，并连续重复确认。")
        for key,label in (("tolerance_um","允许尺寸误差 ± (μm)"),("max_cv","尺寸 CV 上限 (%)"),("min_valid_percent","有效测量比例下限 (%)"),("confirmations","同一工作点连续确认次数")):
            edit=QLineEdit(str(defaults[key])); fields[key]=edit; form.addRow(label,edit)
        for key,label in (("uncertainty_um","已知测量误差界 (μm；0表示未计系统误差)"),("confidence","周期均值置信水平 (%)")):
            edit=QLineEdit(str(defaults[key])); fields[key]=edit; form.addRow(label,edit)
        for key,label in (("q1_min","Q1 下限 (uL/min)"),("q1_max","Q1 上限 (uL/min)"),("q2_min","Q2 下限 (uL/min)"),("q2_max","Q2 上限 (uL/min)"),("delay","实测响应延迟 (ms)"),("uncertainty","延迟不确定度/安全余量 (ms)"),("settling","候选点稳定时间 (ms)"),("periods","每个候选点评估周期数"),("source","延迟测量来源")):
            edit=QLineEdit(str(defaults[key])); fields[key]=edit; form.addRow(label,edit)
        layout.addLayout(form)
        prepare_mpc=QCheckBox("BO确认后保持工作点，准备独立辨识与MPC")
        prepare_mpc.setChecked(True); layout.addWidget(prepare_mpc)
        buttons=QHBoxLayout(); cancel=QPushButton("取消"); start=QPushButton("开始寻优")
        cancel.clicked.connect(dialog.reject); start.clicked.connect(dialog.accept)
        buttons.addStretch(); buttons.addWidget(cancel); buttons.addWidget(start); layout.addLayout(buttons)
        if dialog.exec()!=QDialog.DialogCode.Accepted: return
        try:
            delay=float(fields["delay"].text())
            bo_config=BayesianOptimizationConfig(
                target_diameter_um=target,
                q1_min=float(fields["q1_min"].text()), q1_max=float(fields["q1_max"].text()),
                q2_min=float(fields["q2_min"].text()), q2_max=float(fields["q2_max"].text()),
                measured_response_delay_ms=delay,
                response_delay_uncertainty_ms=float(fields["uncertainty"].text()),
                settling_time_ms=float(fields["settling"].text()),
                evaluation_window_periods=int(fields["periods"].text()),
                response_delay_source=fields["source"].text().strip(),
                diameter_absolute_tolerance_um=float(fields["tolerance_um"].text()),
                maximum_diameter_cv_percent=float(fields["max_cv"].text()),
                maximum_invalid_fraction=1.0-float(fields["min_valid_percent"].text())/100.0,
                confirmation_count=int(fields["confirmations"].text()),
                measurement_uncertainty_um=float(fields["uncertainty_um"].text()),
                confirmation_confidence=float(fields["confidence"].text())/100.0,
                handoff_to_identification=prepare_mpc.isChecked(),
            )
        except Exception as exc:
            QMessageBox.warning(self,"BO 参数无效",str(exc)); return
        self.app.task(lambda:self.app.orchestrator.start_optimization(bo_config),disable=self.bo_button)

    def _open_droplet_gallery(self, gallery):
        if self._gallery_dialog is not None:
            self._gallery_dialog.close()
        self._gallery_dialog = DropletGalleryDialog(dict(gallery or {}), self)
        self._gallery_dialog.destroyed.connect(
            lambda _object=None: setattr(self, "_gallery_dialog", None)
        )
        self._gallery_dialog.show()
        self._gallery_dialog.raise_()
        self._gallery_dialog.activateWindow()

    def _stop_pid(self):
        try:
            state=str(getattr(self.app.orchestrator.get_snapshot().system_state,"value","")).upper()
        except Exception:
            state=""
        callback=(lambda _result=None:None) if state=="CALIBRATING" else self._after_pid_stopped
        self.app.task(self.app.orchestrator.stop, callback, disable=self.stop_button)

    def _change_target_diameter(self):
        try:
            snapshot=self.app.orchestrator.get_snapshot()
            config=getattr(snapshot,"config",None)
            current=float(getattr(config,"target_diameter",self.app.frontend_config.get("target_diameter",60.0)))
        except Exception as exc:
            QMessageBox.warning(self,"无法读取目标",str(exc))
            return
        dialog=QInputDialog(self)
        dialog.setWindowTitle("更改目标液滴直径")
        dialog.setLabelText("新的目标液滴平均直径（μm）：")
        dialog.setInputMode(QInputDialog.InputMode.DoubleInput)
        dialog.setDoubleRange(0.001,1_000_000.0)
        dialog.setDoubleDecimals(3)
        dialog.setDoubleValue(current)
        dialog.setOkButtonText("确定")
        dialog.setCancelButtonText("取消")
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        target=dialog.doubleValue()
        self.app.task(
            lambda:self.app.orchestrator.update_target_diameter(float(target)),
            self._target_diameter_updated,
            disable=self.target_button,
        )

    def _target_diameter_updated(self,result):
        target=float(result.get("target_diameter_um"))
        previous=float(result.get("previous_target_diameter_um"))
        self.app.save(target_diameter=target)
        self.refresh_system_panel()
        self.show_status(self.app.orchestrator.get_snapshot())
        self.app.runtime_logger(
            f"[PID][TARGET][UI] {previous:.3f}um -> {target:.3f}um; "
            "effective from next control period"
        )

    def _after_pid_stopped(self, _result=None):
        status=self.app.orchestrator.get_pid_session_data_status(); count=int(status.get("record_count",0) or 0); summary=self._experiment_summary(count)
        if count <= 0 or not bool(status.get("has_unsaved_data",False)):
            QMessageBox.information(self,"实验结束摘要",summary+"\n本次运行没有尚未保存的 PID 数据。")
            return
        answer=QMessageBox.question(
            self,
            "保存本次 PID 数据",
            summary+"\n是否保存到 SQLite 数据库？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer == QMessageBox.StandardButton.No:
            self.app.orchestrator.discard_pid_session_data()
            return
        self._choose_and_save_pid_data()

    def _save_pid_data(self):
        status=self.app.orchestrator.get_pid_session_data_status()
        if bool(status.get("active",False)):
            QMessageBox.warning(self,"无法保存","PID 仍在运行，请先停止实验再保存数据。")
            return
        if int(status.get("record_count",0) or 0) <= 0:
            QMessageBox.information(self,"没有数据","当前没有可保存的 PID 控制周期数据。")
            return
        if not bool(status.get("has_unsaved_data",False)):
            QMessageBox.information(self,"无需保存","当前 PID 数据已经保存。")
            return
        self._choose_and_save_pid_data()

    def _choose_and_save_pid_data(self):
        default_dir=Path(str(self.app.frontend_config.get("pid_database_dir",ensure_user_subdir("experiments"))))
        default_name=f"pid_data_{time.strftime('%Y%m%d_%H%M%S')}.sqlite"
        selected,_=QFileDialog.getSaveFileName(
            self,
            "选择 PID 数据库保存位置",
            str(default_dir/default_name),
            "SQLite 数据库 (*.sqlite *.db)",
        )
        if not selected:
            QMessageBox.information(self,"尚未保存","本次数据仍保留在内存中；再次点击“停止”可以重新选择保存位置。")
            return
        database_path=Path(selected)
        if not database_path.suffix:
            database_path=database_path.with_suffix(".sqlite")
        self.app.save(pid_database_dir=str(database_path.parent))
        self.app.task(
            lambda:self.app.orchestrator.save_pid_session_data(str(database_path)),
            self._pid_data_saved,
            disable=self.save_data_button,
        )

    def _import_pid_data(self):
        default_dir=Path(str(self.app.frontend_config.get("pid_database_dir",ensure_user_subdir("experiments"))))
        selected,_=QFileDialog.getOpenFileName(
            self,
            "选择已保存的 PID 数据",
            str(default_dir),
            "SQLite 数据库 (*.sqlite *.db);;所有文件 (*)",
        )
        if not selected:
            return
        database_path=Path(selected)
        self.app.save(pid_database_dir=str(database_path.parent))
        self.app.task(
            lambda:self.app.orchestrator.load_pid_replay(str(database_path)),
            self._open_pid_replay,
            disable=self.import_data_button,
        )

    def _open_pid_replay(self,replay):
        if self._replay_dialog is not None:
            self._replay_dialog.close()
        self._replay_dialog=PIDReplayDialog(replay,self)
        self._replay_dialog.destroyed.connect(
            lambda _object=None:setattr(self,"_replay_dialog",None)
        )
        self._replay_dialog.show()
        self._replay_dialog.raise_()
        self._replay_dialog.activateWindow()

    def _experiment_summary(self,count):
        try:snapshot=self.app.orchestrator.get_snapshot()
        except Exception:return f"PID 已停止，本次共记录 {count} 个控制周期。"
        recognition=getattr(snapshot,"recognition",None); pump=getattr(snapshot,"pump_state",None)
        total=int(getattr(recognition,"total_droplet_count",0) or 0); cv=getattr(recognition,"raw_frame_diameter_cv",None)
        cv_text="--" if cv is None else f"{float(cv):.2f}%"
        physical="是" if bool(getattr(pump,"physical_flow_measured",False)) else "否（设备回读仅为参数换算值）"
        return f"PID 已停止，本次记录 {count} 个控制周期；累计液滴 {total}；末周期原始 CV {cv_text}；物理流量测量：{physical}。"

    def _pid_data_saved(self, result):
        QMessageBox.information(
            self,
            "保存完成",
            f"已保存 {int(result.get('record_count',0))} 条 PID 数据：\n{result.get('path','')}",
        )

    def _start_status_thread(self):
        self._stop_status_thread(); interval=int(self.app.frontend_config.get("control_interval_ms",500) or 500)
        self._status_thread=QThread(self); self._status_thread.setObjectName("monitor-status-control-period")
        waiter=getattr(self.app.orchestrator,"wait_for_control_snapshot",None)
        fetch=self._fetch_control_status if callable(waiter) else self.app.orchestrator.get_snapshot
        self._status_poller=StatusPoller(fetch,interval,blocking_fetch=callable(waiter)); self._status_poller.moveToThread(self._status_thread)
        self._status_thread.started.connect(self._status_poller.run); self._status_poller.snapshotReady.connect(self.show_status); self._status_poller.failed.connect(lambda exc:self._set_panel(self.pid_panel,f"控制状态读取失败：{exc}")); self._status_poller.finished.connect(self._status_thread.quit); self._status_thread.start()

    def _stop_status_thread(self):
        if self._status_poller is not None: self._status_poller.stop()
        if self._status_thread is not None and self._status_thread.isRunning(): self._status_thread.quit(); self._status_thread.wait(1500)
        self._status_poller=None; self._status_thread=None

    def _fetch_control_status(self):
        interval=float(self.app.frontend_config.get("control_interval_ms",500) or 500)/1000.0
        snap=self.app.orchestrator.wait_for_control_snapshot(self._last_control_status_ts,timeout=min(0.5,max(0.1,interval*1.5)))
        control=getattr(snap,"control",None); self._last_control_status_ts=float(getattr(control,"timestamp",self._last_control_status_ts) or self._last_control_status_ts)
        return snap

    @Slot(object)
    def show_status(self,snap):
        """The blocking control-period feed updates only the PID module."""
        self._set_panel(self.pid_panel, self._pid_text(snap))

    def refresh(self):
        """Compatibility hook; each module still owns its normal refresh timer."""
        self.refresh_system_panel()
        self.refresh_vision_panel()
        self.refresh_pump_panel()
        try:
            self.show_status(self.app.orchestrator.get_snapshot())
        except Exception as exc:
            self._set_panel(self.pid_panel, f"控制状态读取失败：{exc}")
        self.refresh_video()

    @staticmethod
    def _set_panel(panel, text):
        if panel.toPlainText() != text:
            panel.setPlainText(text)

    def refresh_system_panel(self):
        try:
            snapshot=self.app.orchestrator.get_snapshot()
            self._set_panel(self.system_panel, self._system_text(snapshot))
            self._update_operation_matrix(snapshot)
        except Exception as exc:
            self._set_panel(self.system_panel, f"系统状态读取失败：{exc}")

    def _update_operation_matrix(self, snapshot):
        state=str(getattr(getattr(snapshot,"system_state",None),"value",getattr(snapshot,"system_state",""))).upper()
        allowed={
            "初始化":{"IDLE","CONFIGURED","VIDEO_READY","STOPPED","ERROR"},
            "开始":{"INITIALIZED","PAUSED","STOPPED"},
            "暂停/继续":{"CALIBRATING","OPTIMIZING","STABILIZING","RUNNING","PAUSED"},
            "复位安全锁":{"ERROR"},
        }
        for name,button in self.action_buttons.items():
            button.setEnabled(state in allowed[name])
        state_cn, _yes, _number=self._display_helpers(snapshot)
        self.state_badge.setText(state_cn)
        self.state_badge.setProperty("state","error" if state=="ERROR" else ("active" if state in {"CALIBRATING","OPTIMIZING","STABILIZING","RUNNING"} else "idle"))
        self.state_badge.style().unpolish(self.state_badge); self.state_badge.style().polish(self.state_badge)
        self.pause_button.setText("继续" if state=="PAUSED" else "暂停")
        config=getattr(snapshot,"config",None)
        source_type=str(getattr(config,"video_source_type","") or "").strip().lower()
        realtime=source_type not in {"file","local","local_video","video"}
        self.plant_calibration_button.setEnabled(realtime and state not in {"INITIALIZING","OPTIMIZING","STABILIZING","RUNNING","STOPPING"})
        self.refresh_calibration_status(snapshot)
        self.bo_button.setEnabled(realtime and state in {"INITIALIZED","PAUSED","STOPPED"})
        optimization=dict(getattr(snapshot,"optimization",None) or {})
        self.accept_bo_button.setEnabled(
            state=="STABILIZING"
            and bool(optimization.get("failed"))
            and optimization.get("failure_kind")=="target_not_found"
        )
        pump_running = bool(getattr(getattr(snapshot, "pump_state", None), "running", False))
        self.stop_button.setEnabled(
            pump_running or state in {"CALIBRATING", "OPTIMIZING", "STABILIZING", "RUNNING", "PAUSED", "INITIALIZING", "ERROR"}
        )
        self.target_button.setEnabled(state in {"CONFIGURED","VIDEO_READY","INITIALIZED","RUNNING","PAUSED","STOPPED"})
        self.disturbance_context_button.setEnabled(state in {"INITIALIZED","OPTIMIZING","STABILIZING","RUNNING","PAUSED","STOPPED"})
        disturbance=dict(getattr(snapshot,"disturbance_model",None) or {})
        safe_model_states={"CONFIGURED","VIDEO_READY","INITIALIZED","PAUSED","STOPPED"}
        self.promote_model_button.setEnabled(
            state in safe_model_states
            and bool(disturbance.get("candidate_promotion_ready"))
        )
        self.discard_model_button.setEnabled(bool(disturbance.get("candidate_ready")))
        self.app.refresh_navigation(snapshot)

    def refresh_vision_panel(self):
        try:
            self._set_panel(self.vision_panel, self._vision_text(self.app.orchestrator.get_snapshot()))
        except Exception as exc:
            self._set_panel(self.vision_panel, f"识别状态读取失败：{exc}")

    def refresh_pump_panel(self):
        try:
            self._set_panel(self.pump_panel, self._pump_text(self.app.orchestrator.get_snapshot()))
        except Exception as exc:
            self._set_panel(self.pump_panel, f"泵机状态读取失败：{exc}")

    def refresh_video(self):
        try: frame=self.app.orchestrator.get_video_frame_snapshot()
        except Exception as exc:
            frame=None; self._show_frame_error(f"实时帧读取失败：{exc}")
        if frame is None: return self._show_frame_error("等待后端发布视频帧…")
        fid=int(getattr(frame,"frame_id",0) or getattr(frame,"preview_frame_id",0) or 0)
        if fid==self.last_frame: return
        try:
            binary=getattr(frame,"frame_jpeg",None) or getattr(frame,"frame_pgm",None); payload=getattr(frame,"frame_png_base64",None)
            if binary: data=bytes(binary)
            elif payload: data=base64.b64decode(payload)
            else: return self._show_frame_error(str(getattr(frame,"reason","") or "视频服务尚未返回图像数据"))
            image=QImage.fromData(data)
            if image.isNull(): raise ValueError(f"Qt 无法解码帧数据（{len(data)} 字节）")
            pix=QPixmap.fromImage(image).scaled(self.video.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation); self.video.setPixmap(pix); self.last_frame=fid; self._frame_error=""; self.video.setToolTip(f"实时帧 #{fid} · {image.width()}×{image.height()}")
            now=time.monotonic(); self._display_times.append(now)
            while self._display_times and self._display_times[0]<now-1.0: self._display_times.popleft()
            fps=(len(self._display_times)-1)/max(0.001,self._display_times[-1]-self._display_times[0]) if len(self._display_times)>1 else 0.0; self.fps_label.setText(f"视频显示：{fps:.1f} / 30 FPS")
        except Exception as exc: self._show_frame_error(f"视频帧解码失败：{exc}")

    def _show_frame_error(self,message):
        if message==self._frame_error: return
        self._frame_error=message; self.video.setText(message); self.app.runtime_logger(f"[MONITOR][FRAME] {message}")

    @staticmethod
    def _display_helpers(snap):
        state_map={"idle":"空闲","configured":"参数已配置","video_ready":"视频已就绪","initializing":"正在初始化","initialized":"初始化完成","calibrating":"泵-芯片标定中","optimizing":"BO 寻优中","stabilizing":"最优点稳定保持中","running":"运行中","paused":"已暂停","stopping":"正在停止","stopped":"已停止","error":"错误"}
        state=getattr(getattr(snap,"system_state",None),"value",getattr(snap,"system_state","--")); state_cn=state_map.get(str(state).lower(),str(state))
        yes=lambda value:"是" if value else "否"
        number=lambda value,digits=2:"--" if value is None else f"{float(value):.{digits}f}"
        return state_cn, yes, number

    @staticmethod
    def _system_text(snap):
        state_cn, _yes, _number = MonitorPage._display_helpers(snap)
        optimization=dict(getattr(snap,"optimization",None) or {})
        drift=dict(getattr(snap,"drift_supervisor",None) or {})
        disturbance=dict(getattr(snap,"disturbance_model",None) or {})
        disturbance_context=dict(getattr(snap,"disturbance_context",None) or {})
        plant_experiment=dict(getattr(snap,"plant_calibration_experiment",None) or {})
        bo_text="未启动"
        if optimization:
            phase=optimization.get('phase','--')
            phase={"INITIAL_SAMPLING":"初始采样","BAYESIAN_SEARCH":"贝叶斯搜索","CONFIRMING":"重复确认","COMPLETED":"目标点已确认","FAILED":"寻优未完成"}.get(phase,phase)
            reason=optimization.get('reason','') or '无说明'
            for original,translated in {
                "search continues: ":"继续搜索：", "target met; confirming":"目标达标，重复确认中",
                "uncertainty interval outside target tolerance":"估计区间超出尺寸容差",
                "measurement uncertainty unavailable":"缺少测量不确定性证据",
                "diameter outside target tolerance":"尺寸超出容差",
                "diameter CV missing or above limit":"尺寸CV缺失或超限",
                "invalid measurement fraction above limit":"无效测量比例超限",
                "target confirmed in independent settled windows":"同一工作点已通过独立稳定窗口确认",
            }.items():reason=reason.replace(original,translated)
            bo_text=(f"{phase}，有效观测 {optimization.get('observation_count',0)}，"
                     f"确认 {optimization.get('confirmation_count',0)}；{reason}")
            last=dict(optimization.get("last_observation") or {})
            point=dict(optimization.get("confirmed_operating_point") or optimization.get("best_operating_point") or {})
            interval=optimization.get("confirmation_interval_um")
            interval_text=(f"{_number(interval[0])}–{_number(interval[1])} μm" if interval else "证据不足")
            failure={"target_not_found":"预算内未找到","measurement_quality":"测量质量不足"}.get(optimization.get('failure_kind'),optimization.get('failure_kind') or '无')
            bo_text += (f"\n目标 {_number(optimization.get('target_diameter_um'))} ± {_number(optimization.get('diameter_tolerance_um'))} μm；"
                        f"最近评估窗口 {_number(last.get('diameter_um'))} μm，CV {_number(last.get('diameter_cv_percent'))}%；"
                        f"估计区间 {interval_text}"
                        f"\n{'已确认工作点' if optimization.get('confirmed_operating_point') else '最佳已观测点（未确认）'}："
                        f"Q1={_number(point.get('q1'))}，Q2={_number(point.get('q2'))}；失败类型 {failure}")
        candidate_text=(
            f"{disturbance.get('candidate_model_version','--')}，"
            f"影子对比 {disturbance.get('candidate_comparisons',0)}；"
            f"{disturbance.get('candidate_promotion_reason','') or '等待候选模型'}"
            if disturbance.get("candidate_ready")
            else "无"
        )
        return "\n".join([
            f"运行状态：{state_cn}",
            f"BO 状态：{bo_text}",
            f"活动扰动模型：{disturbance.get('model_version','') or '无'}",
            f"候选扰动模型：{candidate_text}",
            f"泵-芯片标定实验：{plant_experiment.get('status','idle')}，{plant_experiment.get('completed_trials',0)}/{plant_experiment.get('total_trials',0)}；{plant_experiment.get('phase','') or plant_experiment.get('reason','') or '未运行'}",
            f"扰动训练标签：{disturbance_context.get('disturbance_stage','baseline')} / {disturbance_context.get('disturbance_name','') or '未命名'}",
            f"漂移监督：{'建议重新 BO' if drift.get('reoptimization_recommended') else '正常'}；{drift.get('reason','') or '无'}",
            f"提示信息：{getattr(snap,'message','') or '无'}",
            f"错误信息：{getattr(snap,'error','') or '无'}",
        ])

    @staticmethod
    def _vision_text(snap):
        rec = getattr(snap, "recognition", None)
        _state, yes, number = MonitorPage._display_helpers(snap)
        if rec is None:
            return "等待识别数据…"
        calibration_map={"disabled":"未启用","collecting":"标定中","calibrated":"已完成","user_config":"采用用户设置","failed":"失败","diagnostic_only":"仅宽度自检"}
        calibration_status=calibration_map.get(str(getattr(rec,'channel_calibration_status','disabled')),str(getattr(rec,'channel_calibration_status','--')))
        diameter_label = ("去拖影等效球径" if getattr(rec,'diameter_metrology_mode',None) == 'deblurred_tier1_sphere'
                          else "表观静态等效径" if getattr(rec,'generation_measurement',None) else "平均直径")
        return "\n".join([
            f"控制周期：{getattr(rec,'control_period_id',0)}",
            f"当前帧编号：{getattr(rec,'frame_id',0)}",
            f"当前画面确认液滴：{getattr(rec,'current_frame_droplet_count',0)}",
            f"尺寸跟踪窗口通过数：{getattr(rec,'window_passage_count',0)}",
            f"窗口尺寸样本数（每滴一份）：{getattr(rec,'valid_size_sample_count',0)}",
            f"PID 帧批次：{getattr(rec,'control_batch_id',0) or '--'} · 采集 {getattr(rec,'batch_capture_frames',0)} / 分析 {getattr(rec,'batch_analysis_frames',0)} 帧",
            f"采集／分析进度：{getattr(rec,'vision_performance_status','') or '--'}",
            f"尺寸跟踪累计通过数：{getattr(rec,'total_droplet_count',0)}",
            f"连续计数窗口通过数：{getattr(rec,'frequency_passage_count',0) if getattr(rec,'frequency_valid',False) else '无有效数据'}",
            f"尺寸质量：{getattr(rec,'measurement_quality_reason','无有效数据')}",
            f"{diameter_label}：{number(getattr(rec,'avg_diameter',None))} μm",
            f"液滴速度：{number(getattr(rec,'average_droplet_speed_um_s',None))} μm/s",
            f"速度样本数：{getattr(rec,'speed_sample_count',0)}",
            f"累计液滴级单珠率：{number(getattr(rec,'single_cell_rate',None))}%",
            f"本周期液滴级单珠率：{number(getattr(rec,'frame_single_cell_rate',None))}%",
            f"尺寸 CV：{number(getattr(rec,'frame_diameter_cv',None))}%",
            f"筛选规则：{getattr(rec,'filtering_rule','none')}",
            f"可用于控制：{yes(getattr(rec,'valid_for_control',False))}",
            f"管道标定：{calibration_status}",
            f"管道内宽：{number(getattr(rec,'channel_width_px',None))} px",
            f"比例：{number(getattr(rec,'pixel_to_micron',None),6)} μm/px",
            f"比例来源/标定 ID：{getattr(rec,'scale_source','--')} / {getattr(rec,'calibration_id','') or '--'}",
            f"硬件帧号：{getattr(rec,'hardware_frame_id',0) or '--'}",
            f"采集/处理：{number(getattr(rec,'capture_fps',0),1)} / {number(getattr(rec,'processing_fps',0),1)} FPS",
            f"主机取帧后识别延迟：{number(getattr(rec,'recognition_latency_ms',0),1)} ms",
            f"说明：{getattr(rec,'reason','') or '无'}",
        ])

    @staticmethod
    def _pump_text(snap):
        pump = getattr(snap, "pump_state", None)
        _state, yes, number = MonitorPage._display_helpers(snap)
        if pump is None:
            return "等待泵机数据…"
        channels = dict(getattr(pump, "channels", {}) or {})
        q1_channel = channels.get("Q1") or channels.get("q1")
        q2_channel = channels.get("Q2") or channels.get("q2")
        def channel_status(channel):
            if channel is None:
                return "等待状态"
            normal = (
                bool(getattr(channel, "enabled", False))
                and bool(getattr(channel, "running", False))
                and bool(getattr(channel, "communication_ok", False))
            )
            return "正常运行" if normal else "未正常运行"
        pump_normal = (
            bool(getattr(pump, "connected", False))
            and bool(getattr(pump, "comm_established", False))
            and bool(getattr(pump, "fully_ready", False))
            and bool(getattr(pump, "running", False))
        )
        return "\n".join([
            f"泵机：{'正常运行' if pump_normal else '未正常运行'}",
            f"Q1：{channel_status(q1_channel)}",
            f"Q2：{channel_status(q2_channel)}",
            f"设定值 Q1/Q2：{number(getattr(pump,'q1',None))} / {number(getattr(pump,'q2',None))} μL/min",
            f"设备参数换算值 Q1/Q2：{number(getattr(pump,'q1_actual',None))} / {number(getattr(pump,'q2_actual',None))} μL/min",
            f"物理流量已测量：{yes(getattr(pump,'physical_flow_measured',False))}",
            f"泵物理响应延迟：{number(getattr(pump,'pump_response_delay_ms',None),1)} ms（{getattr(pump,'pump_response_measurement_status','unmeasured')}）",

        ])

    @staticmethod
    def _pid_text(snap):
        ctrl = getattr(snap, "control", None)
        config = getattr(snap, "config", None)
        _state, yes, number = MonitorPage._display_helpers(snap)
        if ctrl is None:
            return "等待控制数据…"
        adaptive_status = "已接入"
        if bool(getattr(ctrl, "adaptive_active", False)):
            adaptive_status += "，本周期已调参"
        elif bool(getattr(ctrl, "adaptive_enabled", False)):
            adaptive_status += "，正在预热/等待有效样本"
        else:
            adaptive_status = "未启用"
        return "\n".join([
            f"当前设定目标：{number(getattr(config,'target_diameter',None),3)} μm",
            f"本周期采用目标：{number(getattr(ctrl,'target_diameter_um',None),3)} μm",
            f"直径误差：{number(getattr(ctrl,'diameter_error',None))} μm",
            f"Q1/Q2 指令：{number(getattr(ctrl,'q1_command',None))} / {number(getattr(ctrl,'q2_command',None))} μL/min",
            f"PID / 前馈 / 最终输出：{number(getattr(ctrl,'pid_output',None),4)} / {number(getattr(ctrl,'feedforward_output',None),4)} / {number(getattr(ctrl,'final_output',None),4)}",
            f"执行器饱和：{yes(getattr(ctrl,'actuator_saturated',False))}",
            f"控制权所有者：{getattr(ctrl,'control_owner','--')}",
            f"控制模式：{getattr(ctrl,'control_mode','--')}",
            f"MPC 预测时域：{number(getattr(ctrl,'mpc_horizon_s',0),1)} s；末端尺寸："
            f"{number((getattr(ctrl,'mpc_prediction_um',()) or [None])[-1],2)} μm；"
            f"模型偏差估计：{number(getattr(ctrl,'mpc_offset_um',0),2)} μm",
            f"MPC 测量更新权重：{number(getattr(ctrl,'mpc_observer_gain',0),3)}；"
            f"模型残差：{number(getattr(ctrl,'mpc_model_residual_um',0),3)} μm；"
            f"线性化误差：{number(getattr(ctrl,'mpc_linearization_error_um',0),3)} μm；"
            f"优化迭代：{getattr(ctrl,'mpc_solver_iterations',0)}",
            f"自适应状态：{adaptive_status}",
            f"自适应说明：{getattr(ctrl,'adaptive_reason','') or '无'}",
            f"Kp / Ki / Kd：{number(getattr(ctrl,'kp',None),6)} / {number(getattr(ctrl,'ki',None),6)} / {number(getattr(ctrl,'kd',None),6)}",
            f"Q1/Q2 当前灵敏度分配系数：{number(getattr(ctrl,'q1_output_gain',None),2)} / {number(getattr(ctrl,'q2_output_gain',None),2)}",
            f"请求/实际分配输出：{number(getattr(ctrl,'requested_output',None),4)} / {number(getattr(ctrl,'realized_output',None),4)}",
            f"BO/PID 工作点 Q1/Q2：{number(getattr(ctrl,'operating_point_q1',None))} / {number(getattr(ctrl,'operating_point_q2',None))} μL/min",
            f"前馈状态：{yes(getattr(ctrl,'feedforward_active',False))}；{getattr(ctrl,'feedforward_reason','') or '无'}",
            f"目标前馈：设置 {yes(getattr(config,'target_feedforward_enabled',False))} / 本周期生效 {yes(getattr(ctrl,'target_feedforward_active',False) and not getattr(ctrl,'freeze_feedback',False))} · 输出 {number(getattr(ctrl,'target_feedforward_output',0),4)}；{getattr(ctrl,'target_feedforward_reason','') or '等待有效控制周期'}",
            f"扰动前馈：设置 {yes(getattr(config,'disturbance_feedforward_enabled',False))} / 本周期生效 {yes(getattr(ctrl,'disturbance_feedforward_active',False) and not getattr(ctrl,'freeze_feedback',False))} · 输出 {number(getattr(ctrl,'disturbance_feedforward_output',0),4)}；{getattr(ctrl,'disturbance_feedforward_reason','') or '等待有效控制周期'}",
            f"反馈冻结：{yes(getattr(ctrl,'freeze_feedback',False))}",
            f"控制说明：{getattr(ctrl,'reason','') or '无'}",
        ])

    @staticmethod
    def chinese_status(snap):
        """Backward-compatible combined rendering used by older callers."""
        return "\n\n".join([
            "【系统状态】\n" + MonitorPage._system_text(snap),
            "【液滴识别】\n" + MonitorPage._vision_text(snap),
            "【泵机状态】\n" + MonitorPage._pump_text(snap),
            "【PID 控制】\n" + MonitorPage._pid_text(snap),
        ])


    def _open_private_chip(self):
        from .private_chip_dialog import PrivateChipDialog

        dialog=getattr(self,"_private_chip_dialog",None)
        if dialog is None:
            dialog=PrivateChipDialog(self.app,self)
            self._private_chip_dialog=dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        dialog.reload()


class StatusPage(Page):
    def __init__(self, app):
        super().__init__(app)
        layout=QVBoxLayout(self)
        layout.addWidget(app.title("系统状态","先查看关键健康状态，需要时再展开完整 SystemSnapshot"))
        self.cards={}
        card_grid=QGridLayout(); card_grid.setSpacing(10)
        for index,(key,title) in enumerate((("system","系统"),("vision","液滴识别"),("camera","视频源"),("pump","泵机"),("pid","PID 控制"))):
            card=HealthCard(title); self.cards[key]=card; card_grid.addWidget(card,index//3,index%3)
        for column in range(3): card_grid.setColumnStretch(column,1)
        layout.addLayout(card_grid)
        self.alert=QLabel("等待系统快照…"); self.alert.setObjectName("statusAlert"); self.alert.setWordWrap(True); layout.addWidget(self.alert)
        actions=QHBoxLayout()
        self.updated=QLabel("最后更新：--"); self.updated.setObjectName("mutedText"); actions.addWidget(self.updated); actions.addStretch()
        self.raw_toggle=QPushButton("展开原始 JSON"); set_button_role(self.raw_toggle,"secondary"); self.raw_toggle.setCheckable(True); self.raw_toggle.toggled.connect(self._toggle_raw); actions.addWidget(self.raw_toggle)
        copy_button=QPushButton("复制 JSON"); set_button_role(copy_button,"secondary"); copy_button.clicked.connect(self._copy_json); actions.addWidget(copy_button)
        export_button=QPushButton("导出 JSON"); set_button_role(export_button,"secondary"); export_button.clicked.connect(self._export_json); actions.addWidget(export_button)
        layout.addLayout(actions)
        self.text=QPlainTextEdit(); self.text.setReadOnly(True); self.text.setVisible(False); layout.addWidget(self.text,1)
        layout.addStretch(1)
        self.timer=QTimer(self); self.timer.setInterval(app.refresh_interval_ms); self.timer.timeout.connect(self.refresh)
    def on_show(self): self.timer.start(); self.refresh()
    def on_hide(self): self.timer.stop()

    def _toggle_raw(self, expanded):
        self.text.setVisible(expanded)
        self.raw_toggle.setText("收起原始 JSON" if expanded else "展开原始 JSON")

    def _copy_json(self):
        QApplication.clipboard().setText(self.text.toPlainText())
        self.alert.setText("完整 SystemSnapshot JSON 已复制到剪贴板。")

    def _export_json(self):
        target,_=QFileDialog.getSaveFileName(self,"导出系统状态","system_snapshot.json","JSON 文件 (*.json)")
        if not target:return
        try: Path(target).write_text(self.text.toPlainText(),encoding="utf-8")
        except OSError as exc:return self.app.error("导出失败",str(exc))
        self.alert.setText(f"系统状态已导出：{target}")

    @staticmethod
    def _overview(snapshot):
        state=str(getattr(getattr(snapshot,"system_state",None),"value",getattr(snapshot,"system_state","--"))).upper()
        error=str(getattr(snapshot,"error","") or "")
        message=str(getattr(snapshot,"message","") or "")
        state_cn,yes,number=MonitorPage._display_helpers(snapshot)
        system_status="error" if error or state=="ERROR" else ("ok" if state in {"INITIALIZED","RUNNING","PAUSED","STOPPED"} else ("active" if state in {"INITIALIZING","OPTIMIZING","STABILIZING","STOPPING"} else "idle"))
        system_badge="异常" if system_status=="error" else ("进行中" if system_status=="active" else ("正常" if system_status=="ok" else "等待"))
        recognition=getattr(snapshot,"recognition",None)
        if recognition is None: vision=("idle","等待","尚无识别数据")
        elif bool(getattr(recognition,"valid_for_control",False)): vision=("ok","有效",f"平均直径 {number(getattr(recognition,'avg_diameter',None))} μm · 本周期 {getattr(recognition,'frame_droplet_count',0)} 个")
        else: vision=("warning","暂不可控",str(getattr(recognition,"reason","") or "识别数据尚未达到控制条件"))
        frame=getattr(snapshot,"frame",None)
        if frame is None: camera=("idle","等待","尚无视频帧")
        elif bool(getattr(frame,"valid",False)): camera=("ok","在线",f"帧 #{getattr(frame,'frame_id',0)} · {getattr(frame,'width',0)}×{getattr(frame,'height',0)}")
        else: camera=("warning","无效帧",str(getattr(frame,"reason","") or "视频帧不可用"))
        pump_state=getattr(snapshot,"pump_state",None)
        if pump_state is None: pump=("idle","等待","尚无泵机状态")
        elif str(getattr(pump_state,"last_error","") or ""): pump=("error","异常",str(getattr(pump_state,"last_error","")))
        elif bool(getattr(pump_state,"connected",False)) and bool(getattr(pump_state,"comm_established",False)): pump=("ok","已连接",f"Q1/Q2 {number(getattr(pump_state,'q1',None))} / {number(getattr(pump_state,'q2',None))} μL/min")
        else: pump=("warning","未就绪",str(getattr(pump_state,"last_update_reason","") or "泵机尚未建立完整通信"))
        control=getattr(snapshot,"control",None)
        if control is None: pid=("idle","等待","尚无控制周期数据")
        elif bool(getattr(control,"suggested_stop",False)): pid=("error","建议停止",str(getattr(control,"reason","") or "控制器建议安全停止"))
        elif bool(getattr(control,"freeze_feedback",False)): pid=("warning","反馈冻结",str(getattr(control,"reason","") or "当前周期未更新反馈"))
        else: pid=("ok","运行正常",f"误差 {number(getattr(control,'diameter_error',None))} μm · 输出 {number(getattr(control,'final_output',None),4)}")
        alert=error or message or "系统没有报告异常。"
        return {"system":(system_status,system_badge,f"{state_cn} · {message or '无附加信息'}"),"vision":vision,"camera":camera,"pump":pump,"pid":pid,"alert":alert}

    def refresh(self):
        try:
            snapshot=self.app.orchestrator.get_snapshot(); overview=self._overview(snapshot)
            self.text.setPlainText(json.dumps(jsonable(snapshot),ensure_ascii=False,indent=2))
            for key,card in self.cards.items(): card.set_status(*overview[key])
            has_error=overview["system"][0]=="error"
            self.alert.setProperty("status","error" if has_error else "ok"); self.alert.setText(("需要处理：" if has_error else "当前提示：")+overview["alert"]); self.alert.style().unpolish(self.alert); self.alert.style().polish(self.alert)
            timestamp=float(getattr(snapshot,"timestamp",0) or 0); stamp=time.strftime("%Y-%m-%d %H:%M:%S",time.localtime(timestamp)) if timestamp>1_000_000_000 else time.strftime("%Y-%m-%d %H:%M:%S")
            self.updated.setText(f"最后更新：{stamp}")
            self.app.refresh_navigation(snapshot)
        except Exception as exc:
            self.text.setPlainText(str(exc)); self.alert.setProperty("status","error"); self.alert.setText(f"状态读取失败：{exc}")


class TuningPage(Page):
    """Detector-only workbench embedded directly in the main page."""

    def __init__(self, app):
        super().__init__(app)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.addWidget(app.title(
            "生成区液滴识别算法调参",
            "用生成区样本调节中心采样带、弯月面阈值与塞状液滴配对；保存后立即应用，不修改泵机或 PID",
        ))
        tuning_sample = str(app.frontend_config.get("tuning_sample", ""))
        if not tuning_sample:
            video = str(app.frontend_config.get("video_source", ""))
            tuning_sample = video if app.frontend_config.get("video_source_type") == "file" else ""
        self.workbench = TuningWindow(
            tuning_sample,
            self,
            app.save_tuning_sample,
            settings_store=app.vision_tuning_settings_store,
            on_parameters_saved=app.apply_vision_tuning,
            pixel_to_micron=float(app.frontend_config.get("pixel_to_micron", 1.0) or 1.0),
        )
        layout.addWidget(self.workbench, 1)

    def on_show(self):
        self.workbench.set_pixel_to_micron(
            float(self.app.frontend_config.get("pixel_to_micron", 1.0) or 1.0)
        )
        roi = dict(self.app.frontend_config.get("recognition_roi", {}) or {})
        saved_channel_size = float(roi.get("channel_width_um", 50.0) or 50.0)
        self.workbench.set_generation_geometry(
            channel_height_um=float(
                roi.get("generation_channel_height_um", saved_channel_size)
                or saved_channel_size
            ),
            channel_width_um=float(
                roi.get("generation_channel_width_um", saved_channel_size)
                or saved_channel_size
            ),
            volume_correction=float(roi.get("generation_volume_correction", 1.0) or 1.0),
        )


class FrontendApp(QMainWindow):
    def __init__(self, orchestrator=None, settings_store=None):
        super().__init__(); self.setWindowTitle(APP_TITLE); self.resize(1360,860); self.setMinimumSize(QSize(1180,700))
        self.runtime_logger=create_runtime_logger(); self.orchestrator=orchestrator or OrchestratorService(logger=self.runtime_logger); self.settings_store=settings_store or FrontendSettingsStore(); self.vision_tuning_settings_store=VisionTuningSettingsStore(); self.frontend_config=self.settings_store.load(); self.device_verification={"camera":False,"pump":False,"pump_write":False}; self.refresh_interval_ms=DEFAULT_REFRESH_INTERVAL_MS
        self._apply_stored_vision_tuning()
        self.pool=QThreadPool.globalInstance(); self.workers=set(); self.current=None; self._build(); self.show_page("parameter")

    def _build(self):
        root=QWidget(); self.setCentralWidget(root); outer=QHBoxLayout(root); outer.setContentsMargins(0,0,0,0); outer.setSpacing(0)
        self.nav_panel=QFrame(); self.nav_panel.setObjectName("navPanel"); self.nav_panel.setFixedWidth(238)
        nav_layout=QVBoxLayout(self.nav_panel); nav_layout.setContentsMargins(12,14,12,14); nav_layout.setSpacing(10)
        self.nav_toggle=QPushButton("收起导航"); self.nav_toggle.setObjectName("navToggle"); self.nav_toggle.setToolTip("收起左侧导航栏"); self.nav_toggle.clicked.connect(self._toggle_nav)
        nav_layout.addWidget(self.nav_toggle)
        self.nav=QListWidget(); self.nav.setObjectName("nav"); self.nav.setSpacing(2); nav_layout.addWidget(self.nav,1)
        self.stack=QStackedWidget(); outer.addWidget(self.nav_panel); outer.addWidget(self.stack,1)
        self._nav_collapsed=False
        self._nav_entries=(("parameter","基础参数",1),("video","相机识别与读写",2),("pump","泵机识别与读写",3),("init","系统初始化",4),("monitor","运行监控",5),("status","系统状态",None),("tuning","液滴算法调参",None))
        self.pages={"parameter":ParameterPage(self),"video":VideoPage(self),"pump":PumpPage(self),"init":InitPage(self),"monitor":MonitorPage(self),"status":StatusPage(self),"tuning":TuningPage(self)}
        self._nav_items={}; self._nav_headers=[]
        icon_map={"parameter":QStyle.SP_FileDialogDetailedView,"video":QStyle.SP_ComputerIcon,"pump":QStyle.SP_DriveNetIcon,"init":QStyle.SP_BrowserReload,"monitor":QStyle.SP_MediaPlay,"status":QStyle.SP_MessageBoxInformation,"tuning":QStyle.SP_FileDialogContentsView}
        for group,keys in (("实验流程",("parameter","video","pump","init","monitor")),("工具与诊断",("status","tuning"))):
            header=QListWidgetItem(group); header.setFlags(Qt.ItemIsEnabled); header.setData(Qt.UserRole,"__header__"); header.setSizeHint(QSize(210,30)); font=header.font(); font.setBold(True); header.setFont(font); header.setForeground(QColor("#8fa4bf")); self.nav.addItem(header); self._nav_headers.append(header)
            for key,label,step in self._nav_entries:
                if key not in keys: continue
                item=QListWidgetItem(self.style().standardIcon(icon_map[key]),label); item.setData(Qt.UserRole,key); item.setData(Qt.UserRole+1,label); item.setData(Qt.UserRole+2,step); item.setToolTip(label); item.setSizeHint(QSize(210,46)); self.nav.addItem(item); self._nav_items[key]=item; self.stack.addWidget(self.pages[key])
        self.nav.currentItemChanged.connect(lambda current,_: current and self.show_page(str(current.data(Qt.UserRole))))
        self.setStyleSheet("""
            QMainWindow,QWidget{background:#f4f7fb;color:#172033;font-size:14px}
            #navPanel{background:#152238}
            #navToggle{background:#223554;color:#dbe7f7;border:1px solid #3b5275;border-radius:8px;padding:9px 12px;text-align:left}
            #navToggle:hover{background:#2b6de5;color:white}
            #nav{background:transparent;color:#dbe7f7;border:0;padding:2px 0;outline:0}
            #nav::item{border-radius:8px;padding:8px 10px;margin:1px 0}
            #nav::item:hover{background:#203554}
            #nav::item:selected{background:#2b6de5;color:white}
            #nav::item:disabled{color:#71839a}
            QGroupBox{background:white;border:1px solid #dce3ed;border-radius:10px;margin-top:14px;padding:18px;font-weight:600}
            QGroupBox::title{subcontrol-origin:margin;left:14px;padding:0 6px}
            QLineEdit,QComboBox,QPlainTextEdit,QDoubleSpinBox,QSpinBox{background:white;border:1px solid #cbd5e1;border-radius:6px;padding:7px;selection-background-color:#2b6de5}
            QLineEdit:focus,QComboBox:focus,QPlainTextEdit:focus,QDoubleSpinBox:focus,QSpinBox:focus{border:2px solid #2b6de5;padding:6px}
            QLineEdit:read-only,QPlainTextEdit:read-only{background:#f8fafc}
            QPushButton,QToolButton{background:#2b6de5;color:white;border:1px solid #2b6de5;border-radius:6px;padding:8px 14px}
            QPushButton:hover,QToolButton:hover{background:#1f5fcf;border-color:#1f5fcf}
            QPushButton:pressed,QToolButton:pressed{background:#194fae}
            QPushButton:focus,QToolButton:focus{border:2px solid #0f3f99;padding:7px 13px}
            QPushButton:disabled,QToolButton:disabled{background:#e2e8f0;color:#94a3b8;border-color:#e2e8f0}
            QPushButton[role="secondary"]{background:white;color:#2457a7;border:1px solid #9bb7e6}
            QPushButton[role="secondary"]:hover{background:#eef4ff;border-color:#2b6de5}
            QPushButton[role="danger"]{background:#c93838;color:white;border-color:#c93838}
            QPushButton[role="danger"]:hover{background:#a92626;border-color:#a92626}
            QPushButton[role="warning"]{background:#fff7e8;color:#8a4b08;border:1px solid #e8b35d}
            QPushButton[role="warning"]:hover{background:#ffedc7;border-color:#d89224}
            QToolButton[role="section"]{background:#eef4ff;color:#2457a7;border:1px solid #c7d8f3;text-align:left;padding:9px 12px}
            QToolButton[role="link"]{background:transparent;color:#2b6de5;border:0;padding:3px 6px}
            #controlBar{background:white;border:1px solid #dce3ed;border-radius:10px}
            #runtimeStateBadge{background:#edf2f7;color:#526071;border-radius:10px;padding:5px 10px;font-weight:700}
            #runtimeStateBadge[state="active"]{background:#e7f0ff;color:#1f5fcf}
            #runtimeStateBadge[state="error"]{background:#fde8e8;color:#a92626}
            #fpsLabel,#mutedText,#formHint{color:#64748b}
            #advancedSummary{background:#f8fafc;color:#42526a;border:1px solid #dce3ed;border-radius:7px;padding:8px}
            #metricSummary{background:#f8fafc;border:1px solid #e2e8f0;border-radius:7px;padding:9px;line-height:1.3}
            #healthCard{background:white;border:1px solid #dce3ed;border-left:4px solid #94a3b8;border-radius:9px}
            #healthCard[health="ok"]{border-left-color:#24935a}
            #healthCard[health="active"]{border-left-color:#2b6de5}
            #healthCard[health="warning"]{border-left-color:#d89224}
            #healthCard[health="error"]{border-left-color:#c93838}
            #healthTitle{font-weight:700}
            #healthBadge{background:#edf2f7;border-radius:9px;padding:3px 8px;font-weight:700}
            #healthDetail{color:#526071}
            #statusAlert{background:#edf7f1;color:#226943;border:1px solid #b9dfc9;border-radius:7px;padding:10px}
            #statusAlert[status="error"]{background:#fdecec;color:#9e2929;border-color:#efb6b6}
            QLabel[status="warning"]{color:#9a5a0a}
            QLabel[status="ok"]{color:#247548}
        """)
        self.refresh_navigation()

    def _toggle_nav(self):
        self._nav_collapsed=not self._nav_collapsed
        width=68 if self._nav_collapsed else 238
        self.nav_panel.setFixedWidth(width)
        self.nav_toggle.setText("展开" if self._nav_collapsed else "收起导航")
        self.nav_toggle.setToolTip("展开左侧导航栏" if self._nav_collapsed else "收起左侧导航栏")
        for header in self._nav_headers: header.setHidden(self._nav_collapsed)
        for key,item in self._nav_items.items():
            label=str(item.data(Qt.UserRole+1)); step=item.data(Qt.UserRole+2)
            item.setText("" if self._nav_collapsed else self._navigation_label(key,label,step))
            item.setSizeHint(QSize(42 if self._nav_collapsed else 210,46))
        self.nav.repaint()

    def title(self,heading,subtitle):
        widget=QFrame(); layout=QVBoxLayout(widget); layout.setContentsMargins(0,2,0,2); layout.setSpacing(2); label=QLabel(heading); label.setStyleSheet("font-size:24px;font-weight:700"); detail=QLabel(subtitle); detail.setStyleSheet("color:#64748b"); layout.addWidget(label); layout.addWidget(detail); return widget

    def _navigation_label(self,key,label,step):
        item=self._nav_items.get(key); status=str(item.data(Qt.UserRole+3) or "") if item else ""
        prefix=f"{step}  " if step else ""
        suffix={"complete":"  ✓","active":"  ●","error":"  !","locked":"  ·"}.get(status,"")
        return prefix+label+suffix

    def refresh_navigation(self,snapshot=None):
        cfg=self.frontend_config
        state=""
        if snapshot is not None: state=str(getattr(getattr(snapshot,"system_state",None),"value",getattr(snapshot,"system_state",""))).upper()
        base=all(cfg.get(key) not in (None,"") for key in ("target_diameter","pixel_to_micron","control_interval_ms"))
        video=bool(cfg.get("video_source_type") and cfg.get("video_source"))
        pump=bool(cfg.get("pump_port")) or cfg.get("video_source_type")=="file"
        initialized=state in {"INITIALIZED","CALIBRATING","OPTIMIZING","STABILIZING","RUNNING","PAUSED","STOPPING","STOPPED"}
        verification=dict(getattr(self,"device_verification",{}) or {})
        calibration_ready=bool(verification.get("camera",False) and verification.get("pump_write",False))
        running=state in {"CALIBRATING","OPTIMIZING","STABILIZING","RUNNING","PAUSED"}
        status_map={"parameter":"complete" if base else "active","video":"complete" if video else ("active" if base else "locked"),"pump":"complete" if pump else ("active" if video else "locked"),"init":"error" if state=="ERROR" else ("complete" if initialized else ("active" if video and pump else "locked")),"monitor":"error" if state=="ERROR" else ("active" if running or calibration_ready else ("complete" if state=="STOPPED" else "")),"status":"error" if state=="ERROR" else "","tuning":""}
        enabled={"parameter":True,"video":base,"pump":video,"init":video and pump,"monitor":True,"status":True,"tuning":True}
        for key,item in self._nav_items.items():
            item.setData(Qt.UserRole+3,status_map[key])
            item.setFlags((Qt.ItemIsSelectable|Qt.ItemIsEnabled) if enabled[key] else Qt.NoItemFlags)
            item.setText("" if self._nav_collapsed else self._navigation_label(key,str(item.data(Qt.UserRole+1)),item.data(Qt.UserRole+2)))
    def show_page(self,key):
        if key not in self.pages:return
        if self.current: self.current.on_hide()
        page=self.pages[key]; self.stack.setCurrentWidget(page); self.current=page; page.on_show()
        item=self._nav_items.get(key)
        if item is not None:
            self.nav.blockSignals(True); self.nav.setCurrentItem(item); self.nav.blockSignals(False)
    def save_tuning_sample(self, path: str):
        self.save(tuning_sample=path)

    def apply_vision_tuning(self, detector_config, channel_region_config):
        _validate_tuning_configs(detector_config, channel_region_config)
        apply_tuning = getattr(self.orchestrator, "apply_vision_tuning", None)
        if not callable(apply_tuning):
            raise RuntimeError("当前流程编排器不支持应用液滴识别调参参数")
        return apply_tuning(detector_config, channel_region_config)

    def _apply_stored_vision_tuning(self):
        try:
            loaded = self.vision_tuning_settings_store.load_or_create()
            if loaded.status is TuningLoadStatus.INVALID:
                self.runtime_logger(
                    f"[VISION][TUNING][LOAD_SKIPPED] invalid saved parameters: {loaded.error}"
                )
                return
            _validate_tuning_configs(loaded.detector, loaded.channel_region)
            apply_tuning = getattr(self.orchestrator, "apply_vision_tuning", None)
            if callable(apply_tuning):
                apply_tuning(loaded.detector, loaded.channel_region)
                self.runtime_logger(
                    f"[VISION][TUNING][LOADED] source={loaded.status.value} "
                    f"path={self.vision_tuning_settings_store.path}"
                )
        except Exception as exc:
            self.runtime_logger(f"[VISION][TUNING][LOAD_ERROR] {exc}")

    def save(self,**values):
        self.frontend_config.update(values)
        try: self.settings_store.save(self.frontend_config)
        except Exception as exc: self.runtime_logger(f"[APP][SETTINGS][ERROR] {exc}")
        if hasattr(self,"_nav_items"): self.refresh_navigation()
    def build_system_config(self):
        cfg=self.frontend_config; required=("target_diameter","pixel_to_micron","video_source_type","video_source","initial_q1","initial_q2","control_interval_ms"); missing=[k for k in required if k not in cfg]
        if missing: raise ValueError(f"缺少配置字段: {', '.join(missing)}")
        return SystemConfig(feedback_controller=str(cfg.get("feedback_controller","PID")),target_diameter=float(cfg["target_diameter"]),pixel_to_micron=float(cfg["pixel_to_micron"]),video_source_type=str(cfg["video_source_type"]),video_source=str(cfg["video_source"]),initial_q1=float(cfg["initial_q1"]),initial_q2=float(cfg["initial_q2"]),control_interval_ms=int(cfg["control_interval_ms"]),target_feedforward_enabled=bool(cfg.get("target_feedforward_enabled",False)),disturbance_feedforward_enabled=bool(cfg.get("disturbance_feedforward_enabled",False)),control_batch_enabled=bool(cfg.get("control_batch_enabled",False)),control_capture_frames=int(cfg.get("control_capture_frames",5)),control_analysis_frames=int(cfg.get("control_analysis_frames",5)),pump_port=str(cfg.get("pump_port","")),pump_address=int(cfg.get("pump_address",1)),pump_baudrate=int(cfg.get("pump_baudrate",1200)),pump_parity=str(cfg.get("pump_parity","E")),mvs_sdk_path=str(cfg.get("mvs_sdk_path","")),camera_backend=str(cfg.get("camera_backend","")),camera_parameters=dict(cfg.get("camera_parameters",{}) or {}),recognition_roi=dict(cfg.get("recognition_roi",{}) or {}),calibration=dict(cfg.get("calibration",{}) or {}),plant_calibration=dict(cfg.get("plant_calibration",{}) or {}))
    def configure_prepare_initialize(self):
        cfg=self.build_system_config(); self.orchestrator.configure(cfg); self.orchestrator.prepare_video(); self.orchestrator.initialize_system()
    def task(self,task,on_success=None,on_error=None,disable=None):
        worker=Worker(task); self.workers.add(worker)
        if disable: disable.setEnabled(False)
        worker.signals.succeeded.connect(on_success or (lambda _:None)); worker.signals.failed.connect(on_error or (lambda exc:self.error("操作失败",str(exc))))
        def cleanup():
            if disable: disable.setEnabled(True)
            self.workers.discard(worker)
        worker.signals.finished.connect(cleanup); self.pool.start(worker)
    def error(self,title,message): QMessageBox.critical(self,title,message)
    def closeEvent(self,event:QCloseEvent):
        tuning_page = self.pages.get("tuning")
        if isinstance(tuning_page, TuningPage) and tuning_page.workbench is not None:
            tuning_page.workbench.close()
        try:
            self.orchestrator.stop()
            shutdown = self.orchestrator.get_shutdown_status()
        except Exception as exc:
            self.runtime_logger(f"[APP][SHUTDOWN][ERROR] {exc}")
            QMessageBox.warning(self, "停止失败", f"停止流程发生错误，请核对设备状态后重试。\n{exc}")
            event.ignore()
            return
        if not shutdown["ready"] or self.workers:
            reasons = list(shutdown["reasons"])
            if self.workers:
                reasons.append("后台任务正在完成，请稍后再次关闭窗口")
            QMessageBox.warning(self, "正在安全停止", "\n".join(reasons))
            event.ignore()
            return
        if self.orchestrator.has_unsaved_pid_session_data():
            status=self.orchestrator.get_pid_session_data_status(); count=int(status.get("record_count",0) or 0)
            answer=QMessageBox.question(
                self,
                "保存 PID 数据",
                f"还有 {count} 条本次 PID 数据尚未保存。\n退出前是否保存？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if answer == QMessageBox.StandardButton.Yes:
                default_dir=Path(str(self.frontend_config.get("pid_database_dir",ensure_user_subdir("experiments"))))
                default_name=f"pid_data_{time.strftime('%Y%m%d_%H%M%S')}.sqlite"
                selected,_=QFileDialog.getSaveFileName(self,"选择 PID 数据库保存位置",str(default_dir/default_name),"SQLite 数据库 (*.sqlite *.db)")
                if not selected:
                    event.ignore()
                    return
                database_path=Path(selected)
                if not database_path.suffix: database_path=database_path.with_suffix(".sqlite")
                try:
                    result=self.orchestrator.save_pid_session_data(str(database_path)); self.save(pid_database_dir=str(database_path.parent))
                    QMessageBox.information(self,"保存完成",f"已保存 {int(result.get('record_count',0))} 条 PID 数据：\n{result.get('path','')}")
                except Exception as exc:
                    self.error("PID 数据保存失败",str(exc)); event.ignore(); return
            else:
                self.orchestrator.discard_pid_session_data()
        if self.current is not None: self.current.on_hide()
        try:self.orchestrator.close_background_services()
        except Exception as exc:self.runtime_logger(f"[APP][SHUTDOWN][WARN] {exc}")
        event.accept()


def _configure_application_font(application: QApplication) -> None:
    """Use an installed UI font instead of Qt's unresolved generic alias."""
    installed = set(QFontDatabase.families())
    for family in (".AppleSystemUIFont", "Segoe UI", "Noto Sans CJK SC", "Arial"):
        if family in installed:
            application.setFont(QFont(family, 14))
            return


def main():
    mp.freeze_support(); application=QApplication.instance() or QApplication(sys.argv); _configure_application_font(application); application.setApplicationName(APP_TITLE)
    instance_lock=QLockFile(str(ensure_user_subdir("runtime") / "application.lock")); instance_lock.setStaleLockTime(0)
    if not instance_lock.tryLock(100):
        QMessageBox.critical(None,"程序已在运行","检测到另一个程序实例；为避免串口和数据文件冲突，本次启动已取消。")
        raise SystemExit(2)
    window=FrontendApp(); window.show(); raise SystemExit(application.exec())

if __name__ == "__main__": main()
