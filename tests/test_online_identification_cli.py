from __future__ import annotations

import json
from pathlib import Path

from tools import run_fixed_q2_survey as survey
from test_cycle_model_review import CycleModel
from test_online_identification import template, ReplayClock, ReplayPump, ReplayCamera, AcceleratedSession

def test_live_cli_with_simulated_devices_archives_full_result_and_provenance(tmp_path, monkeypatch):
    from backend.pid_control.model_library import ChipContext, ModelLibrary
    from test_transient_capture_lifecycle import RecordingLock

    monkeypatch.setenv('MCS_DATA_DIR', str(tmp_path/'isolated_data'))
    plan, image = template(tmp_path)
    plan['identification_stages'] = [dict(label='baseline', q1_ul_min=60., q2_ul_min=20., duration_s=180.)]
    library = ModelLibrary()
    key = library.create_private(ChipContext('simulated-chip', 'source axial L/W', {'fluid': 'simulated'}, (1., 50., 50.)))
    plan['private_context_key'] = key
    path = tmp_path/'plan.json'
    path.write_text(json.dumps(plan))
    clock = ReplayClock()
    pump, camera = ReplayPump(clock), ReplayCamera(clock, image)
    original = AcceleratedSession
    model = CycleModel()
    original_prepare = model.prepare
    model.prepare = lambda gray, ignored_ranges=(): original_prepare(gray, ignored_ranges=ignored_ranges)
    monkeypatch.setattr(survey, 'load_default_recognition', lambda **kw: (model, {'simulated': 'test'}))
    monkeypatch.setattr(survey.live, 'PumpHardwareService', lambda **kw: pump)
    monkeypatch.setattr(survey.live, 'HikrobotCameraAdapter', lambda **kw: camera)
    monkeypatch.setattr(survey.live, 'DeviceLock', lambda key: RecordingLock([], key=key))
    monkeypatch.setattr(survey, 'FixedQ2SurveySession', lambda **kw: original(**kw, clock=clock))
    assert survey.main(['--plan', str(path), '--live']) == 0
    output = Path(plan['capture_plan']['output_directory'])
    result = json.loads((output/'session_summary.json').read_text(encoding='utf-8'))
    assert result['completed'] and result['stop']['verified'] and result['provenance']['written']
    assert (output/'effective_plan.json').is_file() and (output/'model_preflight.json').is_file()
    assert pump.closed and camera.closed and not pump.running
    assert library.summary()['archives'] == 1
