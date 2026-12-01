"""Worker-backed private-chip measurement panel; devices stay in orchestrator."""
from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QPlainTextEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)


class ChipSurveyDialog(QDialog):
    def __init__(self, app, parent=None):
        super().__init__(parent)
        self.app, self.prepared, self._running = app, None, False
        self.setWindowTitle("芯片节点测量与续测")
        self.resize(820, 790)
        layout = QVBoxLayout(self)
        hint = QLabel("填写实际已知可产滴参考点和安全范围。每节点至少180秒，末60秒均值稳定才登记为稳态。"
                      "本轮液量不足时完整测完当前节点后停机；续测会先复测参考点。CV只记录，不作为通过门槛。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        form = QFormLayout(content)
        self.fields = {}
        specs = [
            ("qc", "参考 Qc／CH1 油相（μL/min）", 0., 5000.),
            ("qd", "参考 Qd／CH2 水相（μL/min）", 0., 5000.),
            ("qc_min", "Qc 已知安全下限", 0., 5000.), ("qc_max", "Qc 已知安全上限", 0., 5000.),
            ("qd_min", "Qd 已知安全下限", 0., 5000.), ("qd_max", "Qd 已知安全上限", 0., 5000.),
            ("kc", "Qc 相邻对数节点倍率", 1.04, 1.25), ("kd", "Qd 相邻对数节点倍率", 1.04, 1.25),
            ("steady_fraction", "稳态窗均值极差／漂移容差（%）", 10., 10.),
            ("usable_oil_ul", "本轮实际剩余可用油量（μL，扣除管路／死体积）", 0., 100000.),
            ("usable_water_ul", "本轮实际剩余可用水量（μL，扣除管路／死体积）", 0., 100000.),
            ("max_nodes", "本轮最多计划节点（续测参考点另计）", 3, 17),
            ("max_node_seconds", "单节点最长等待（秒）", 300., 600.),
            ("max_session_seconds", "本轮最长时间（秒，含停机余量）", 1800., 14400.),
            ("random_seed", "随机顺序种子（续测沿用；新一轮可更换）", 20261113, 2**32-1),
        ]
        for key, label, value, maximum in specs:
            field = QDoubleSpinBox()
            field.setDecimals(0 if key in {"max_nodes","random_seed"} else 3)
            field.setRange(0., maximum)
            if key == "steady_fraction":
                field.setRange(.5, 10.)
            field.setValue(value)
            field.valueChanged.connect(self._invalidate)
            self.fields[key] = field
            form.addRow(label, field)
        self.restart_reference = QCheckBox("增加同流量停泵重启参考点 C0r（额外至少3分钟）")
        self.randomize = QCheckBox('随机安排两路适配节点，保留参考复测与最后的留出检查')
        self.randomize.setChecked(True)
        self.channels = QCheckBox("已确认 CH1=连续油相 Qc，CH2=分散水相 Qd")
        self.pump_source = QCheckBox("当前为换泵后的可用泵；私库编号确实对应本片芯片")
        for field in (self.randomize,self.restart_reference, self.channels, self.pump_source):
            field.toggled.connect(self._invalidate)
            form.addRow(field)
        self.resume_path = QLineEdit()
        self.resume_path.setReadOnly(True)
        row = QHBoxLayout()
        row.addWidget(self.resume_path, 1)
        choose = QPushButton("选续测结果")
        choose.clicked.connect(self._choose_resume)
        row.addWidget(choose)
        clear = QPushButton("新轮次")
        clear.clicked.connect(lambda: (self.resume_path.clear(), self._invalidate()))
        row.addWidget(clear)
        form.addRow("续测（可选）", row)
        scroll.setWidget(content)
        layout.addWidget(scroll, 2)
        actions = QHBoxLayout()
        self.preview_button = QPushButton("预览节点与预算")
        self.preview_button.clicked.connect(self._preview)
        self.run_button = QPushButton("按预览开始实机测量")
        self.run_button.setEnabled(False)
        self.run_button.clicked.connect(self._run)
        self.stop_button = QPushButton("停止测量并停泵")
        self.stop_button.clicked.connect(self._stop)
        for button in (self.preview_button, self.run_button, self.stop_button):
            actions.addWidget(button)
        layout.addLayout(actions)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        layout.addWidget(self.output, 2)
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self._poll)

    def _invalidate(self, *_):
        self.prepared = None
        self.run_button.setEnabled(False)

    def _config(self):
        values = {key: field.value() for key, field in self.fields.items()}
        values["max_nodes"] = int(values["max_nodes"])
        values['random_seed'] = int(values['random_seed'])
        values["steady_fraction"] /= 100.
        return dict(values, randomize=self.randomize.isChecked(),restart_reference=self.restart_reference.isChecked(),
                    channels_confirmed=self.channels.isChecked(),
                    post_replacement_pump_confirmed=self.pump_source.isChecked())

    def _choose_resume(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择同片芯片上一轮 result.json", "", "测量结果 (*.json)")
        if path:
            self.resume_path.setText(path)
            self._invalidate()

    def _preview(self):
        config, path = self._config(), self.resume_path.text()
        self.app.task(lambda: self.app.orchestrator.preview_private_chip_survey(config, path),
                      lambda payload: self._show_plan(payload, config, path), disable=self.preview_button)

    def _show_plan(self, payload, config, path):
        # Capture the exact UI values reviewed, not widgets read from a worker.
        if config != self._config() or path != self.resume_path.text():
            self._invalidate()
            return
        self.prepared = (payload, config, path)
        plan = payload["plan"]
        done = len((payload.get("history") or {}).get("records", []))
        budget = payload["block_budget"]
        lines = [f"芯片：{payload['context']['chip_id']}；已完成 {done}/{len(plan['nodes'])} 个节点",
                 f"节点顺序：{'随机' if config['randomize'] else '固定'}；种子 {config['random_seed']}。",
                 f"稳态窗均值极差／漂移容差 {config['steady_fraction']:.0%}，目标直径验收范围 ±5%。",
                 f"全计划纯观察至少 {plan['minimum_minutes']:.0f} 分钟；油 {plan['minimum_oil_ul']:.0f} μL，水 {plan['minimum_water_ul']:.0f} μL。",
                 f"本轮逐节点按最长{config['max_node_seconds']:g}秒预留预算，另计事务、续测参考和停机余量。",
                 f"本轮按最长等待可容纳至少 {budget['guaranteed_plan_nodes']} 个计划节点，另有 {budget['additional_reference_nodes']} 个续测参考。",
                 f"按观察{plan['config']['node_seconds']:g}秒且预留末点延长，本轮可安排 {budget['normal_plan_nodes']} 个计划节点。",
                 f"所选{budget['selected_plan_nodes']}个节点及续测参考的油预算 {budget['selected_normal_oil_ul']:.0f}–{budget['selected_maximum_oil_ul']:.0f} μL，水 {budget['selected_normal_water_ul']:.0f}–{budget['selected_maximum_water_ul']:.0f} μL。",
                 f"若有1000 μL可用油，按本轮水量／时长限制，常规可安排 {budget['oil_1000_normal_nodes']} 个计划节点，全部延长时 {budget['oil_1000_maximum_nodes']} 个。",
                 f"推进至少1个计划节点需要油 {budget['minimum_block_oil_ul']:.0f} μL、水 {budget['minimum_block_water_ul']:.0f} μL、时长 {budget['minimum_block_seconds']:.0f} 秒。",
                 "不够下一个完整节点的预算时停泵，保存结果文件供续测。", "节点      Qc       Qd       比值       总流量      用途"]
        for node in plan["nodes"]:
            role = {"reference": "参考", "adaptation": "适配", "validation": "独立检验"}[node["role"]]
            oil = node['qc']*plan['config']['node_seconds']/60.
            lines.append(f"{node['label']:12} {node['qc']:.3f}  {node['qd']:.3f}  {node['ratio']:.3f}  {node['total_flow']:.3f}  {role}  观察用油{oil:.0f}μL")
        lines.append("V1前冻结局部预测；未通过、无滴或未测区间不会登记为连续可达范围。测量结果需图像审核，再做MPC目标跟踪实测。")
        self.output.setPlainText("\n".join(lines))
        self.run_button.setEnabled(budget["guaranteed_plan_nodes"] > 0)

    def _run(self):
        if self.prepared is None:
            return
        payload, config, path = self.prepared
        if config != self._config() or path != self.resume_path.text():
            self._invalidate()
            return
        self._running = True
        self.preview_button.setEnabled(False)
        self.run_button.setEnabled(False)
        self.timer.start()
        self.app.task(lambda: self.app.orchestrator.run_private_chip_survey(config, path, payload["plan"]["campaign_id"]),
                      self._finished, on_error=self._failed)

    def _poll(self):
        status = self.app.orchestrator.get_private_chip_survey_status()
        if status.get("status") == "running":
            self.output.setPlainText(f"节点 {status.get('phase')}：{status.get('node_elapsed_s', 0):.0f} 秒\n"
                                     f"有效样本 {status.get('valid_samples', 0)}；本轮保守耗液 {status.get('delivery_upper_ul')} μL\n"
                                     "完整保存瞬态；未到稳态时有界延长。可随时停止测量并停泵。")

    def _finished(self, payload):
        self._running = False
        self.timer.stop()
        self.preview_button.setEnabled(True)
        self._invalidate()
        text = {"partial": "本轮结束，可补液后续测", "complete": "计划节点已测完", "failed": "本轮未完成"}.get(payload["status"], payload["status"])
        checkpoint = payload.get("checkpoint") or {}
        summary = checkpoint.get("summary", {})
        observed = summary.get("private_library_measured_range_um")
        if observed is None:
            # Earlier saved checkpoints already carry the measured node values.
            values = summary.get("observed_stable_diameters_um", [])
            observed = [min(values), max(values)] if values else None
        if observed is not None:
            outline = (f"本片私库实测范围（稳定节点均值）：{observed[0]:.2f}–{observed[1]:.2f} μm\n"
                       "建议从区段内部选择档间目标并独立验证。接近边界，尤其是上限时，液滴尺寸可能不稳定。\n")
        else:
            outline = "本片私库实测范围：暂无可报告的稳定节点。\n"
        directions = {"increase": "上升", "decrease": "下降", "mixed": "方向随档位变化",
                      "flat": "在这些点无变化", "unobserved": "暂无同另一相流量的可比节点"}
        for trend in summary.get("measured_trend", {}).get("axes", []):
            name = {"q1": "油相", "q2": "水相"}[trend["channel"]]
            outline += f"{name}独立增加时的尺寸趋势：{directions[trend['direction']]}。\n"
        for node in summary.get("observed_diameter_nodes", []):
            flow = f"{node['q1']:g}/{node['q2']:g} μL/min"
            if node["steady"] and node["mean_um"] is not None:
                outline += f"{flow}：末段平均 {node['mean_um']:.2f} μm"
                if node["median_um"] is not None:
                    outline += f"，中位数 {node['median_um']:.2f} μm"
                outline += "\n"
            elif node["measurement_valid"]:
                outline += f"{flow}（液滴尺寸变化不稳定，不推荐调入）\n"
            else:
                outline += f"{flow}（尺寸稳定性未确认，不推荐调入）\n"
        self.output.setPlainText(f"{outline}{text}\n停泵确认：{'是' if payload['pump_stop_verified'] else '否'}\n"
                                 f"{payload.get('reason', '')}\n结果：{payload['result_path']}\n"
                                 f"{payload.get('archive_error', '')}\n原始记录仍需图像审核；不会自动作为正式MPC标定。")
        if payload["pump_stop_verified"] and payload.get("checkpoint") and payload["status"] != "complete":
            self.resume_path.setText(payload["result_path"])

    def _failed(self, error):
        self._running = False
        self.timer.stop()
        self.preview_button.setEnabled(True)
        self._invalidate()
        self.app.error("芯片测量", str(error))

    def _stop(self):
        self.app.task(self.app.orchestrator.stop, lambda _: None)

    def closeEvent(self, event):
        if self._running:
            event.ignore()
            self.app.error("测量仍在运行", "请先点击“停止测量并停泵”，等待结果保存后关闭窗口。")
            return
        self.timer.stop()
        super().closeEvent(event)
