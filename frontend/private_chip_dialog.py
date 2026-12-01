"""Shared/private chip workflow UI; all persistence goes through orchestrator workers."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QVBoxLayout,
)

from .paths import ensure_user_subdir


STAGES = {
    'no_private_chip':'尚未选择芯片', 'collect_adaptation':'等待适配实验',
    'assessment_required':'等待匹配检查', 'insufficient_data':'有效独立实验不足',
    'ambiguous':'候选模型暂不能区分', 'unmatched':'没有适配的共库模型',
    'independent_validation_required':'等待独立验证',
    'measurement_geometry_required':'等待当前测量比例、宽度与深度',
    'model_ready_for_experimental_preflight':'模型已通过私库检查，等待实机预检',
    'experimental_preparation_exported':'实机准备包已导出',
}


def calibration_archive_note(saved: dict) -> str:
    if saved.get('private_library_archive_error'):
        return '\n\n标定文件已保存，但私库归档失败：'+str(saved['private_library_archive_error'])
    if saved.get('private_library_archive'):
        return '\n\n标定文件已关联当前芯片私库；原始响应的训练资格仍需单独审核。'
    return ''


class PrivateChipDialog(QDialog):
    def __init__(self, app, parent=None):
        super().__init__(parent)
        self.app=app
        self.setWindowTitle('新芯片与共库适配')
        self.resize(760,650)
        layout=QVBoxLayout(self)
        hint=QLabel('用共库框架和本片数据建立专属模型。恒定扫点可建立稳态模型并进行离线调节；动态模型独立验证后可导出实机准备包。')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        row=QHBoxLayout()
        self.contexts=QComboBox()
        row.addWidget(self.contexts,1)
        self.select_button=QPushButton('选择私库')
        self.select_button.clicked.connect(self._select)
        row.addWidget(self.select_button)
        self.reload_button=QPushButton('刷新')
        self.reload_button.clicked.connect(self.reload)
        row.addWidget(self.reload_button)
        layout.addLayout(row)
        form=QFormLayout()
        self.chip=QLineEdit()
        self.chip.setPlaceholderText('填写实际芯片编号；换片时建立新私库')
        form.addRow('新芯片编号',self.chip)
        self.profiles=QComboBox()
        self.profiles.addItem('新测量条件',None)
        self.profiles.currentIndexChanged.connect(self._profile_changed)
        form.addRow('共库条件',self.profiles)
        self.conditions=QLabel()
        self.conditions.setWordWrap(True)
        form.addRow('条件说明',self.conditions)
        self.domain=QLineEdit()
        self.domain.setPlaceholderText('与当前测量方式一致的定义标识')
        form.addRow('测量定义',self.domain)
        self.fluid=QLineEdit()
        form.addRow('流体配方标识',self.fluid)
        self.geometry_id=QLineEdit()
        form.addRow('芯片结构标识',self.geometry_id)
        self.same_conditions=QCheckBox('当前流体、装置与所选共库条件一致')
        form.addRow('',self.same_conditions)
        self.scale_input=self._number(6)
        self.width_input=self._number(3)
        self.depth_input=self._number(3)
        form.addRow('轴向比例（μm/px）',self.scale_input)
        form.addRow('通道宽度（μm）',self.width_input)
        form.addRow('通道深度（μm）',self.depth_input)
        layout.addLayout(form)
        self.create_button=QPushButton('建立新芯片私库')
        self.create_button.clicked.connect(self._create)
        layout.addWidget(self.create_button)
        start_form=QFormLayout()
        self.start_q1=self._number(3)
        self.start_q2=self._number(3)
        self.start_q1.setRange(0,5000)
        self.start_q2.setRange(0,5000)
        start_form.addRow('实验起点 Q1（μL/min）',self.start_q1)
        start_form.addRow('实验起点 Q2（μL/min）',self.start_q2)
        layout.addLayout(start_form)
        self.survey_button=QPushButton('测量芯片节点／建立私库数据')
        self.survey_button.clicked.connect(self._open_survey)
        layout.addWidget(self.survey_button)
        self.differentiate_button=QPushButton('用本片响应分化控制模型')
        self.differentiate_button.clicked.connect(self._differentiate)
        layout.addWidget(self.differentiate_button)
        self.recognition_button=QPushButton('应用本片已复核识别模型')
        self.recognition_button.clicked.connect(self._recognition)
        layout.addWidget(self.recognition_button)
        actions=QHBoxLayout()
        self.import_button=QPushButton('导入已审核响应')
        self.import_button.clicked.connect(self._import)
        actions.addWidget(self.import_button)
        self.assess_button=QPushButton('检查本片模型与独立验证')
        self.assess_button.clicked.connect(self._assess)
        actions.addWidget(self.assess_button)
        self.export_button=QPushButton('导出实机准备包')
        self.export_button.clicked.connect(self._export)
        actions.addWidget(self.export_button)
        layout.addLayout(actions)
        self.status=QPlainTextEdit()
        self.status.setReadOnly(True)
        layout.addWidget(self.status,1)
        self._profile_changed()

    @staticmethod
    def _number(decimals):
        field=QDoubleSpinBox()
        field.setDecimals(decimals)
        field.setRange(0,10000)
        field.setSpecialValueText('未知')
        return field

    def reload(self):
        self.app.task(self.app.orchestrator.get_private_chip_catalog,self._loaded,disable=self.reload_button)

    def _loaded(self,payload):
        active=payload['status'].get('context_key') or self.app.frontend_config.get('private_chip_context_key')
        self.contexts.clear()
        for context in payload['contexts']:
            self.contexts.addItem(f"{context['chip_id']} · {context['measurement_domain']}",context['context_key'])
        if active:
            index=self.contexts.findData(active)
            if index>=0:
                self.contexts.setCurrentIndex(index)
        self.profiles.clear()
        self.profiles.addItem('新测量条件',None)
        for profile in payload['profiles']:
            self.profiles.addItem(f"{profile['measurement_domain']} · {len(profile['model_versions'])}个模型",profile)
        self._render(payload['status'])

    def _profile_changed(self):
        profile=self.profiles.currentData()
        self.same_conditions.setChecked(False)
        self.same_conditions.setEnabled(bool(profile))
        self.fluid.setEnabled(not profile)
        self.geometry_id.setEnabled(not profile)
        self.domain.setReadOnly(bool(profile))
        self.domain.setText(profile['measurement_domain'] if profile else '')
        self.conditions.setText('；'.join(f'{key}：{value}' for key,value in profile['conditions'].items()) if profile else '新测量条件采用结构框架，由本片响应建立模型')

    def _open_survey(self):
        from .chip_survey_dialog import ChipSurveyDialog
        dialog = getattr(self, '_survey_dialog', None)
        if dialog is None:
            dialog = self._survey_dialog = ChipSurveyDialog(self.app, self)
        dialog.show()
        dialog.raise_()

    def _render(self,status):
        match=status.get('match') or {}
        if status.get('stage')=='steady_model_ready_for_offline_control':
            support=match.get('input_support',{})
            lines=[f"当前芯片 {status.get('chip_id') or '未选择'}",'本片稳态模型已建立，可进行离线目标求解和反馈调节。']
            values=support.get('values',[])
            if values:
                channel=support.get('controlled_channel')
                if channel in (1,2):
                    lines.append(f'调节通道 Q{channel}，已测输入范围 {min(values):g}–{max(values):g} μL/min')
                else:
                    lines.append('两路流量沿已测工作点之间的路径共同调节。')
            lines.append('实机调节准备需要当前测量核对和独立动态响应验证。')
            self.status.setPlainText('\n'.join(lines))
            return
        lines=[f"当前芯片：{status.get('chip_id') or '未选择'}",f"阶段：{STAGES.get(status['stage'],status['stage'])}",
               f"有效适配记录：{status.get('adaptation_records',0)}；验证记录：{status.get('validation_records',0)}"]
        if match:
            validation=match.get('validation',{})
            lines.append(f"候选数：{match.get('candidate_count',0)}；独立验证：{'通过' if validation.get('passed') else '未通过'}")
            lines.append(str(validation.get('reason','')))
        structure = status.get('dynamic_structure')
        if structure:
            chosen = structure['selected']
            spec = chosen['spec']
            times = '、'.join(f'{t:g}' for t in (chosen['basis_taus'] or [spec['tau_s']]))
            kind = '非线性' if spec['quadratic'] else '线性'
            lines.append(f"公库选中的结构：{kind}，{spec['order']} 阶，响应时间 {times} 秒，延迟 {spec['delay_s']:g} 秒。")
            lines.append(f"本片适配留出误差（对数长度 RMSE）：{chosen['selection_log_rmse']:.4f}。")
            if structure['parameter_source'] == 'historical_prior_adapted_with_private_calibration':
                lines.append('已将同测量定义的历史参数先验与本片实测合并。')
            else:
                lines.append('已用历史结构作候选，尺寸与响应增益由本片数据拟合。')
            version = structure.get('source_archive_id') or structure['source_framework_version']
            lines.append(f"公库来源：{version}")
            for response in structure['responses']:
                delta = response['final_relative_change']
                if delta is not None:
                    q1, q2 = response['final_flows']
                    lines.append(f"本片换档到 {q1:g}/{q2:g} μL/min 后，后段轴向长度相对起点 {delta:+.1%}。")
        if status.get('preparation'):
            lines.append(f"准备包：{status['preparation']}")
        if status.get('experiment_start_flows'):
            q1,q2=status['experiment_start_flows']
            lines.append(f'实验起点 Q1={q1:g}，Q2={q2:g} μL/min')
        if status.get('last_calibration_archive'):
            lines.append('已有实机标定文件归档；响应质量与训练资格单独审核。')
        lines.append('本片模型通过独立变化检查后可导出控制准备包，上线时核对当前成像和测量基线。')
        self.status.setPlainText('\n'.join(lines))

    def _done(self,payload):
        previous_key=self.app.frontend_config.get('private_chip_context_key')
        self._render(payload['status'])
        key=payload['status'].get('context_key')
        if key!=previous_key:
            self.start_q1.setValue(0)
            self.start_q2.setValue(0)
        if key:
            self.app.save(private_chip_context_key=key)
        feedback=payload.get('framework_feedback')
        if feedback:
            if feedback.get('generation'):
                if feedback.get('changed'):
                    self.status.appendPlainText('本片数据已回流，共库已生成下一代模型框架。')
                else:
                    reasons={
                        'already_absorbed':'本片数据已包含在当前共库框架中。',
                        'overlapping_private_observations_require_explicit_source_aggregation':'重叠的原图已登记，等待合并来源后更新共库。'}
                    self.status.appendPlainText(reasons.get(feedback.get('reason'),'本片数据回流状态已归档。'))
            elif feedback.get('version'):
                self.status.appendPlainText('本片响应已回流，共库框架已更新；当前本片模型保持冻结。')
            else:
                self.status.appendPlainText(f"本片响应已回流；当前测量定义已有 {feedback.get('private_chips',0)} 片候选任务，继续积累框架先验。")

    def _select(self):
        key=self.contexts.currentData()
        if not key:
            self.app.error('选择私库','暂无可选私库，请先建立新芯片。')
            return
        self.app.task(lambda:self.app.orchestrator.select_private_chip(key),self._done,disable=self.select_button)

    def _create(self):
        profile=self.profiles.currentData()
        if profile and not self.same_conditions.isChecked():
            self.app.error('核对条件','请先核对当前实验条件与所选共库是否一致；不同条件应建立新条件。')
            return
        geometry=[self.scale_input.value(),self.width_input.value(),self.depth_input.value()]
        if any(geometry) and not all(geometry):
            self.app.error('测量几何','比例、宽度、深度应全部填写；未知时全部保留未知。')
            return
        conditions=dict(profile['conditions']) if profile else dict(fluid=self.fluid.text().strip(),chip_geometry=self.geometry_id.text().strip())
        context=dict(chip_id=self.chip.text().strip(),measurement_domain=self.domain.text().strip(),
                     conditions=conditions,geometry=geometry if all(geometry) else None)
        self.app.task(lambda:self.app.orchestrator.create_private_chip(context),self._created,disable=self.create_button)

    def _created(self,payload):
        self._done(payload)
        self.reload()

    def _import(self):
        path,_=QFileDialog.getOpenFileName(self,'导入已审核响应记录','','实验记录 (*.json)')
        if path:
            self.app.task(lambda:self.app.orchestrator.import_private_chip_experiments(path),self._done,disable=self.import_button)

    def _assess(self):
        self.app.task(self.app.orchestrator.assess_private_chip,self._done,disable=self.assess_button)

    def _differentiate(self):
        path,_=QFileDialog.getOpenFileName(self,'选择本片分化数据包','','分化数据包 (*.json)')
        if path:
            self.app.task(lambda:self.app.orchestrator.differentiate_private_chip(path),
                          self._done,disable=self.differentiate_button)

    def _recognition(self):
        path,_=QFileDialog.getOpenFileName(self,'选择本片识别配置','','识别配置 (*.json)')
        if path:
            def applied(payload):
                self._done(payload)
                self.status.appendPlainText('本片识别模型已应用：'+payload['recognition_profile'])
            self.app.task(lambda:self.app.orchestrator.apply_private_recognition_profile(path),
                          applied,disable=self.recognition_button)

    def _export(self):
        start=[self.start_q1.value(),self.start_q2.value()]
        if any(start) and not all(start):
            self.app.error('实验起点','请填写两路起点流量；均保留未知时采用已审核适配实验的参考点。')
            return
        root=ensure_user_subdir('models')
        path,_=QFileDialog.getSaveFileName(self,'导出实机准备包',str(root/'private_chip_preparation.json'),'准备包 (*.json)')
        if path:
            self.app.task(lambda:self.app.orchestrator.export_private_chip_preparation(path,start if all(start) else None),self._done,disable=self.export_button)
