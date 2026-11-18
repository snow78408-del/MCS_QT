from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from test_online_model_review import FakeReviewedModel, make_observer, wait_for


class CycleModel(FakeReviewedModel):
    def __init__(self):
        super().__init__()
        self.batches = []

    def review_many(self, frames, prepared_frames, *, encoder_batch_size):
        self.batches.append((len(frames), encoder_batch_size))
        return [super(CycleModel, self).review(image, prepared)
                for image, prepared in zip(frames, prepared_frames)]


def send(worker, image, stamp, hid):
    worker.submit(SimpleNamespace(image=image, host_monotonic_timestamp=stamp, hardware_frame_id=hid))
    wait_for(lambda: (worker.fast_snapshot() or {}).get('hardware_frame_id') == hid)


def test_cycle_waits_for_boundary_then_reviews_all_frames_without_next_packet(tmp_path):
    clock = [100.]
    model = CycleModel()
    worker, image = make_observer(tmp_path, model=model, clock=lambda: clock[0], control_cycle_s=1., maximum_review_frames=5)
    assert worker.review_mode == 'control_cycle'
    worker.set_workpoint(40., 20., 100.)
    worker.start()
    try:
        for i in range(5):
            clock[0] = 100. + i * .02
            send(worker, image, clock[0], i + 1)
            assert model.batches == [] and worker.snapshot() is None
        clock[0] = 100.1
        wait_for(lambda: len(worker.periods()) == 1)
        period = worker.periods()[0]
        assert model.batches == [(5, 32)]
        assert period['complete'] and period['frames'] == period['valid_frames'] == 5
        assert period['source_start'] == 100. and period['source_end'] == 100.08
        assert period['window_end'] == period['review_completed_monotonic'] == 100.1
        assert period['control_cycle_deadline'] == 101.
        assert worker.snapshot()['valid']
        assert worker.health_snapshot()['capture_monotonic'] == 100.08
    finally:
        worker.close()
    rows = [json.loads(line) for line in (tmp_path / 'online_measurements.ndjson').read_text().splitlines()]
    assert [row['hardware_frame_id'] for row in rows] == [1, 2, 3, 4, 5]
    assert all(row['cycle_window_end'] == 100.1 for row in rows)


def test_cycle_overdue_review_preserves_rows_with_invalid_feedback(tmp_path):
    clock = [100.]
    model = CycleModel()
    original = model.review_many

    def delayed(*args, **kwargs):
        clock[0] = 103.
        return original(*args, **kwargs)

    model.review_many = delayed
    worker, image = make_observer(tmp_path, model=model, clock=lambda: clock[0], control_cycle_s=1.)
    worker.set_workpoint(40., 20., 100.)
    worker._process(100., 1, image)
    clock[0] = 100.1
    rows, period = worker._review_cycle(*worker._take_closed_cycle())
    assert rows[0]['conditional_diameters_um']
    assert rows[0]['reason'] == 'reviewed_measurement_stale'
    assert not rows[0]['valid'] and period['valid_frames'] == 0 and period['mean_um'] is None
    assert period['feedback_delay_s'] == pytest.approx(2.9)


def test_workpoint_change_during_cycle_gpu_review_discards_old_feedback(tmp_path):
    clock = [100.]
    model = CycleModel()
    entered, release = threading.Event(), threading.Event()
    original = model.review_many

    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(3.)
        return original(*args, **kwargs)

    model.review_many = delayed
    worker, image = make_observer(tmp_path, model=model, clock=lambda: clock[0], control_cycle_s=1.)
    worker.set_workpoint(40., 20., 100.)
    worker.start()
    try:
        send(worker, image, 100., 1)
        clock[0] = 100.1
        assert entered.wait(3.)
        worker.set_workpoint(50., 20., 102.)
        release.set()
        wait_for(lambda: len(model.reviewed) == 1)
        assert worker.periods() == [] and worker.snapshot() is None
    finally:
        release.set()
        worker.close()


def test_cycle_model_chunks_are_bounded_and_preserve_frame_order(tmp_path):
    clock = [100.]
    model = CycleModel()
    worker, image = make_observer(tmp_path, model=model, clock=lambda: clock[0], control_cycle_s=1., maximum_review_frames=32)
    worker.set_workpoint(40., 20., 100.)
    for i in range(20):
        worker._process(100. + i * .0045, i + 1, image)
    clock[0] = 100.1
    rows, period = worker._review_cycle(*worker._take_closed_cycle())
    assert model.batches == [(16, 32), (4, 32)]
    assert [r['hardware_frame_id'] for r in rows] == list(range(1, 21))
    assert period['complete'] and period['valid_frames'] == 20


def test_cycle_buffer_overflow_and_missing_model_outputs_are_errors(tmp_path):
    model = CycleModel()
    worker, image = make_observer(tmp_path, model=model, clock=lambda: 100.,
                                  control_cycle_s=1., maximum_cycle_frames=1)
    worker.set_workpoint(40., 20., 100.)
    worker._process(100., 1, image)
    with pytest.raises(RuntimeError, match='buffer is full'):
        worker._process(100.05, 2, image)
    model.review_many = lambda *args, **kwargs: []
    with pytest.raises(ValueError, match='own model review'):
        worker._review_cycle(0, worker._epoch, 101., worker._cycles[0])


@pytest.mark.parametrize('valid_geometry', [True, False])
def test_live_watchdog_reads_current_acquisition_during_cycle_review(valid_geometry):
    from tools.run_live_historical_mpc_trial import HistoricalTrialSession, CaptureLifecycleError

    clock = [100.]

    def wait_segment(seconds):
        clock[0] += seconds

    observer = SimpleNamespace(review_mode='control_cycle',
        health_snapshot=lambda: dict(capture_monotonic=clock[0], geometry_valid=valid_geometry),
        snapshot=lambda: pytest.fail('Pending review is separate from acquisition health'))
    session = SimpleNamespace(_clock=lambda: clock[0], _wait_segment=wait_segment,
        _delivery_ul=[0., 0.], _remaining_volume_caps=[100., 100.], online_started=100.,
        sink=SimpleNamespace(observer=observer))
    if valid_geometry:
        HistoricalTrialSession._wait_live(session, 11.)
        assert clock[0] == 111.
    else:
        with pytest.raises(CaptureLifecycleError, match='geometry guard'):
            HistoricalTrialSession._wait_live(session, 11.)


@pytest.mark.parametrize('localized', [False, True])
def test_desktop_candidates_run_on_arrival_and_batch_review_waits_for_capture_end(monkeypatch, localized):
    from test_default_recognition import Model
    from test_generation_measurement_wiring import _build_service, _channel_frame, _walls

    service = _build_service(monkeypatch, chip_depth_um=50.)
    service._recognition_backend = 'yolo_reviewed'
    prepared_calls, batches = [], []
    observed = []
    geometry = {}
    if localized:
        service.set_localization_mode(strict=True, enabled=True)

        def localize(frame, *, frame_id, capture_monotonic):
            assert not observed or frame_id > observed[-1]
            observed.append(frame_id)
            geometry.update(status='localized', reason='', wall_lines=_walls(), frame_id=frame_id,
                            image_shape=[frame.shape[1], frame.shape[0]], capture_monotonic=capture_monotonic)

        monkeypatch.setattr(service, 'localize_parallel_walls', localize)
        monkeypatch.setattr(service, 'current_wall_localization', lambda **kwargs: dict(geometry))

    class DesktopModel(Model):
        def prepare(self, image, **kwargs):
            prepared_calls.append(image.shape)
            return {'candidates': []}

        def review_many(self, frames, prepared, **kwargs):
            batches.append(len(frames))
            return [super(DesktopModel, self).predict(image) for image in frames]

        def review(self, *args, **kwargs):
            pytest.fail('A control batch must use batch review')

    pipeline = service._ensure_pipeline()
    pipeline.enable_default_recognition(lambda **kw: (DesktopModel(kw['flow_direction']), {}))
    request = service.request_control_batch(8, 5)
    service._candidate_worker = threading.Thread(target=service._candidate_loop)
    service._process_worker = threading.Thread(target=service._process_loop)
    service._candidate_worker.start()
    service._process_worker.start()
    frame = _channel_frame()
    try:
        for frame_id in range(1, 9):
            service._frame_metadata[frame_id] = {'capture_monotonic': time.monotonic(), 'hardware_frame_id': frame_id}
            service._submit_processing_frame(frame_id, float(frame_id), frame)
            wait_for(lambda: len(prepared_calls) == frame_id)
            if frame_id < 8:
                assert batches == []
        result = service.wait_for_control_batch(request, timeout=3.)
        assert result.control_batch_id == request, result.reason
        assert batches == [5] and len(prepared_calls) == 8
        assert result.frame_id == 8 and result.batch_analysis_frames == 5
        assert result.generation_measurement['valid']
        assert len(result.raw_frame_diameters) == 4 and len(result.frame_diameters) == 3
        assert not localized or observed == list(range(1, 9))
    finally:
        service.stop()
    assert service._process_worker is None and service._candidate_worker is None
