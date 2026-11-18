from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools.run_fixed_q2_survey import OnlineSurveyRecorder
from test_online_model_review import make_observer
from test_cycle_model_review import CycleModel


def test_saved_twenty_hertz_originals_are_exactly_the_online_candidate_inputs(tmp_path):
    calls = []
    image = np.arange(800, dtype=np.uint8).reshape(20, 40)
    observer = SimpleNamespace(check=lambda: None, submit=lambda packet: calls.append(packet.hardware_frame_id),
        close=lambda: None, summary=lambda: {})
    recorder = OnlineSurveyRecorder(directory=tmp_path, interval_s=1., walls=[])
    recorder.prepare(SimpleNamespace(image=image))
    recorder.observer = observer
    try:
        for phase, start, offset in (('reference', 100., 0), ('transition', 101., 100), ('target', 102., 200)):
            recorder.set_phase(phase, start)
            for i in range(100):
                recorder.submit(SimpleNamespace(image=image, hardware_frame_id=offset+i+1,
                    host_monotonic_timestamp=start+i*.01))
    finally:
        recorder.close()
    rows = [json.loads(line) for line in (tmp_path/'frame_manifest.ndjson').read_text().splitlines()]
    assert len(rows) == len(calls) == 60
    assert calls == [row['hardware_frame_id'] for row in rows]
    assert recorder.received == 300 and recorder.hardware_gaps == 0


def test_online_model_errors_propagate_between_sampling_slots(tmp_path):
    image = np.arange(800, dtype=np.uint8).reshape(20, 40)
    recorder = OnlineSurveyRecorder(directory=tmp_path, interval_s=1., walls=[])
    recorder.prepare(SimpleNamespace(image=image))
    recorder.set_phase('reference', 100.)
    try:
        def failed():
            raise RuntimeError('Recognition worker failed')

        recorder.observer = SimpleNamespace(check=failed, close=lambda: None)
        with pytest.raises(RuntimeError, match='Recognition worker'):
            recorder.submit(SimpleNamespace(image=image, hardware_frame_id=1, host_monotonic_timestamp=100.01))
    finally:
        recorder.observer = None
        recorder.close()


def test_cycle_review_waits_for_all_pending_source_frames_before_sampling_cutoff(tmp_path):
    clock = [100.]
    worker, image = make_observer(tmp_path, model=CycleModel(), clock=lambda: clock[0], maximum_pending_frames=20)
    worker.set_workpoint(60., 20., 100.)
    worker._process(100., 1, image)
    worker.submit(SimpleNamespace(image=image, hardware_frame_id=2, host_monotonic_timestamp=100.8))
    worker.submit(SimpleNamespace(image=image, hardware_frame_id=3, host_monotonic_timestamp=101.2))
    clock[0] = 101.3
    assert worker._take_closed_cycle() is None
    worker._process(*worker._queue.get_nowait())
    cycle = worker._take_closed_cycle()
    assert cycle is not None and len(cycle[3]) == 2
    rows, period = worker._review_cycle(*cycle)
    assert [row['hardware_frame_id'] for row in rows] == [1, 2]
    assert period['candidate_frames'] == period['reviewed_frames'] == 2
    assert worker._queue.qsize() == 1 and worker.replaced == 0
