from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PySide6.QtWidgets import QApplication

from frontend.private_chip_dialog import PrivateChipDialog
import pytest


@pytest.mark.parametrize('saved,expected',[
    (dict(private_library_archive_error='test-storage-error'),'私库归档失败：test-storage-error'),
    (dict(private_library_archive=dict(archive_id='test-archive')),'训练资格仍需单独审核'),
])
def test_saved_calibration_archive_result_is_visible_to_the_operator(saved,expected):
    from frontend.private_chip_dialog import calibration_archive_note
    assert expected in calibration_archive_note(saved)


def test_dialog_calls_only_orchestrator_and_keeps_context_values_on_ui_thread():
    application=QApplication.instance() or QApplication([])
    calls=[]
    status=dict(stage='collect_adaptation',chip_id='test-chip',context_key='test-key')
    profile=dict(measurement_domain='test-domain',conditions=dict(fluid='test-fluid'),model_versions=['test-version'])
    def create(context):
        calls.append(context)
        return dict(context_key='test-key',status=status)
    service=SimpleNamespace(create_private_chip=create,get_private_chip_catalog=lambda:dict(
        contexts=[],profiles=[profile],status=status))
    errors=[]
    app=SimpleNamespace(orchestrator=service,frontend_config={},save=lambda **_:None,
        error=lambda *message:errors.append(message),task=lambda task,success,**_:success(task()))
    dialog=PrivateChipDialog(app)
    dialog.reload()
    dialog.chip.setText('test-chip')
    dialog.profiles.setCurrentIndex(1)
    dialog._create()
    assert errors and not calls
    dialog.same_conditions.setChecked(True)
    dialog.scale_input.setValue(1.5)
    dialog.width_input.setValue(50.)
    dialog.depth_input.setValue(50.)
    dialog._create()
    assert calls==[dict(chip_id='test-chip',measurement_domain='test-domain',conditions=dict(fluid='test-fluid'),geometry=[1.5,50.,50.])]
    assert '等待适配实验' in dialog.status.toPlainText()
    application.processEvents()
    dialog.close()


def test_dialog_does_not_fill_missing_depth_from_width():
    application=QApplication.instance() or QApplication([])
    calls=[]
    errors=[]
    app=SimpleNamespace(orchestrator=SimpleNamespace(),frontend_config={},save=lambda **_:None,
        error=lambda *message:errors.append(message),task=lambda *_,**__:calls.append('unexpected worker'))
    dialog=PrivateChipDialog(app)
    dialog.chip.setText('test-chip')
    dialog.domain.setText('test-domain')
    dialog.fluid.setText('test-fluid')
    dialog.geometry_id.setText('test-geometry')
    dialog.scale_input.setValue(1.5)
    dialog.width_input.setValue(50.)
    dialog._create()
    assert errors and not calls and dialog.depth_input.value()==0
    assert dialog.width()>0 and dialog.depth()>0
    application.processEvents()
    dialog.close()


def test_steady_private_model_reports_offline_control_instead_of_zero_matched_candidates():
    application=QApplication.instance() or QApplication([])
    app=SimpleNamespace(orchestrator=SimpleNamespace(),frontend_config={},save=lambda **_:None,
        error=lambda *args:pytest.fail(str(args)),task=lambda *args,**kwargs:None)
    dialog=PrivateChipDialog(app)
    dialog._done(dict(status=dict(stage='steady_model_ready_for_offline_control',chip_id='steady-chip',
        context_key='steady',match=dict(offline_control_ready=True,input_support=dict(
            controlled_channel=2,values=[18.,20.,25.]))),
        framework_feedback=dict(generation='next-framework',changed=True)))
    text=dialog.status.toPlainText()
    assert '可进行离线目标求解和反馈调节' in text
    assert 'Q2' in text and '18–25' in text
    assert '下一代模型框架' in text
    assert '候选数' not in text and '0 片' not in text
    application.processEvents()
    dialog.close()


def test_select_existing_private_chip_updates_status_through_public_service(tmp_path):
    from dataclasses import asdict
    from backend.orchestrator.service import OrchestratorService
    from test_model_library import CONTEXT

    application=QApplication.instance() or QApplication([])
    service=OrchestratorService(vision_service=SimpleNamespace(),pump_service=SimpleNamespace(),
                                model_library_path=tmp_path/'library.sqlite3')
    created=service.create_private_chip(asdict(CONTEXT))
    saved={}
    app=SimpleNamespace(orchestrator=service,frontend_config={},save=lambda **values:saved.update(values),
        error=lambda *message:pytest.fail(str(message)),task=lambda task,success,**_:success(task()))
    dialog=PrivateChipDialog(app)
    dialog.reload()
    dialog.start_q1.setValue(60.)
    dialog.start_q2.setValue(22.)
    dialog._select()
    assert saved['private_chip_context_key']==created['context_key']
    assert CONTEXT.chip_id in dialog.status.toPlainText()
    assert dialog.start_q1.value()==0. and dialog.start_q2.value()==0.
    application.processEvents()
    dialog.close()


def test_export_uses_entered_start_values_before_worker_dispatch(monkeypatch):
    from frontend.private_chip_dialog import QFileDialog

    application=QApplication.instance() or QApplication([])
    calls=[]
    service=SimpleNamespace(export_private_chip_preparation=lambda *args:(calls.append(args) or dict(status=dict(
        stage='experimental_preparation_exported',context_key='test-context',chip_id='test-chip'))))
    app=SimpleNamespace(orchestrator=service,frontend_config={},save=lambda **_:None,error=lambda *m:pytest.fail(str(m)),
                        task=lambda task,success,**_:success(task()))
    monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *args:('test-export.json',''))
    dialog=PrivateChipDialog(app)
    dialog.start_q1.setValue(60.)
    dialog.start_q2.setValue(22.)
    dialog._export()
    assert calls==[('test-export.json',[60.,22.])]
    application.processEvents()
    dialog.close()
