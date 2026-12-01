from __future__ import annotations

import os
from types import SimpleNamespace
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication

from backend.orchestrator.chip_survey import make_survey_plan, survey_block_budget
from frontend.chip_survey_dialog import ChipSurveyDialog
from test_chip_survey import config


@pytest.fixture(scope="session")
def survey_application():
    application = QApplication.instance() or QApplication([])
    yield application
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    application.processEvents()


def test_survey_ui_has_no_fabricated_anchor_and_worker_captures_exact_reviewed_values(survey_application):
    application = survey_application
    cfg = config()
    calls, pending, errors = [], [], []
    def preview(values, path):
        calls.append((values, path))
        plan = make_survey_plan(type(cfg)(**values), "test-key")
        return dict(plan=plan, context=dict(chip_id="mock-chip"), history=None, block_budget=survey_block_budget(plan))
    app = SimpleNamespace(orchestrator=SimpleNamespace(preview_private_chip_survey=preview),
                          task=lambda action, done, **_: pending.append((action, done)),
                          error=lambda *args: errors.append(args))
    dialog = ChipSurveyDialog(app)
    assert dialog.fields["qc"].value() == dialog.fields["qd"].value() == 0
    assert dialog.fields["usable_oil_ul"].value() == 0
    assert not dialog.run_button.isEnabled()
    assert dialog.fields['steady_fraction'].value() == 10.
    for key, field in dialog.fields.items():
        field.setValue(getattr(cfg, key)*(100. if key == 'steady_fraction' else 1.))
    dialog.channels.setChecked(True)
    dialog.pump_source.setChecked(True)
    dialog._preview()
    task, done = pending.pop()
    values = task()
    done(values)
    assert dialog.run_button.isEnabled() and len(calls) == 1
    assert "mock-chip" in dialog.output.toPlainText() and calls[0][0]['randomize'] is True
    assert calls[0][0]['steady_fraction'] == .10
    assert '1000 μL可用油' in dialog.output.toPlainText()
    dialog.fields["qc"].setValue(61.)
    assert not dialog.run_button.isEnabled() and dialog.prepared is None
    assert calls[0][0]["qc"] == 60.
    application.processEvents()
    dialog.close()
    dialog.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_plan_changed_while_worker_running_is_not_enabled_for_execution(survey_application):
    application = survey_application
    app = SimpleNamespace(orchestrator=SimpleNamespace(), error=lambda *_: None)
    dialog = ChipSurveyDialog(app)
    cfg = config()
    for key, field in dialog.fields.items():
        field.setValue(getattr(cfg, key)*(100. if key == 'steady_fraction' else 1.))
    captured = dialog._config()
    dialog.fields["qc"].setValue(61.)
    dialog._show_plan({}, captured, "")
    assert dialog.prepared is None and not dialog.run_button.isEnabled()
    application.processEvents()
    dialog.close()
    dialog.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_finished_survey_shows_legacy_checkpoint_measured_range_before_completion_status(survey_application):
    dialog = ChipSurveyDialog(SimpleNamespace())
    dialog._finished(dict(status='partial', pump_stop_verified=True, result_path='survey.json',
                          checkpoint=dict(summary=dict(observed_stable_diameters_um=[74.39, 70.97, 71.79]))))
    assert dialog.output.toPlainText().splitlines()[0] == '本片私库实测范围（稳定节点均值）：70.97–74.39 μm'
    dialog.close()
    dialog.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_finished_survey_marks_unstable_nodes_without_promoting_sizes(survey_application):
    dialog = ChipSurveyDialog(SimpleNamespace())
    summary = dict(
        private_library_measured_range_um=[77.6, 80.],
        observed_diameter_nodes=[
            dict(q1=30., q2=20., mean_um=82.3, median_um=82., steady=False, measurement_valid=True),
            dict(q1=40., q2=20., mean_um=80., median_um=79.8, steady=True, measurement_valid=True),
            dict(q1=45., q2=20., mean_um=79., median_um=79., steady=False, measurement_valid=False),
        ],
    )
    dialog._finished(dict(status='complete', pump_stop_verified=True, result_path='survey.json',
                          checkpoint=dict(summary=summary)))
    rendered = dialog.output.toPlainText()
    assert "77.60–80.00 μm" in rendered and "尤其是上限" in rendered
    assert "30/20 μL/min（液滴尺寸变化不稳定，不推荐调入）" in rendered
    assert "45/20 μL/min（尺寸稳定性未确认，不推荐调入）" in rendered
    assert "82.30" not in rendered and "中位数 79.80 μm" in rendered
    dialog.close()
    dialog.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
