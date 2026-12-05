from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from backend.vision.config import DetectorConfig
from backend.vision.online_observer import OnlineDropletObserver


class FakeReviewedModel:
    metadata = dict(flow_direction="right_to_left")

    def __init__(self):
        self.prepared = []
        self.reviewed = []

    def prepare(self, image, *, ignored_ranges):
        self.prepared.append(image.copy())
        return dict(candidates=[dict(interval=[40.0, 120.0])])

    def review(self, image, prepared):
        self.reviewed.append(image.copy())
        return dict(
            intervals=[[40.0, 120.0]],
            candidate_reviews=[],
            excluded=[],
            models_executed=["endpoint_model", "adapted_sam_weak_cnn", "dinov2_review_head"],
            model_calls=dict(endpoint=1, cnn=1, dino_crops=1),
        )


def make_observer(tmp_path, *, model=None, clock=time.monotonic, **kwargs):
    image = np.random.default_rng(2).integers(20, 160, (80, 200), dtype=np.uint8)
    walls = [dict(x1=0.0, x2=0.99, y1=y, y2=y) for y in (0.2, 0.8)]
    worker = OnlineDropletObserver(
        directory=tmp_path,
        detector_config=DetectorConfig(),
        walls=walls,
        scale=1.0,
        reference=image,
        reference_patch=[130, 50, 30, 25],
        reviewed_model=model or FakeReviewedModel(),
        clock=clock,
        **kwargs,
    )
    return worker, image


def finish_one(worker, image, stamp=100.0, hid=1):
    worker._process(stamp, hid, image)
    return worker._finish_model_frame(*worker._review_queue.get_nowait())


def test_online_feedback_excludes_isolated_size_and_retains_raw_candidates(tmp_path):
    class MultipleModel(FakeReviewedModel):
        def review(self, image, prepared):
            result = super().review(image, prepared)
            result['intervals'] = [[10., 35.], [45., 70.], [80., 105.], [115., 156.]]
            return result

    worker, image = make_observer(tmp_path, model=MultipleModel(), clock=lambda: 100.1)
    worker.set_workpoint(40., 20., 100.)
    row = finish_one(worker, image)
    assert row['valid']
    assert row['complete_candidate_count'] == 4
    assert row['within_frame_size_consensus']['excluded_indices'] == [3]
    assert len(row['conditional_diameters_um']) == 4
    assert len(row['feedback_conditional_diameters_um']) == 3
    assert worker._bin['sum'] == pytest.approx(np.mean(row['feedback_conditional_diameters_um']))


def test_detected_drop_with_size_pending_does_not_reach_feedback(tmp_path):
    class PendingModel(FakeReviewedModel):
        def review(self, image, prepared):
            return dict(intervals=[], detected_intervals=[[40., 120.]], size_pending_intervals=[[40., 120.]])

    worker, image = make_observer(tmp_path, model=PendingModel(), clock=lambda: 100.1)
    worker.set_workpoint(40., 20., 100.)
    row = finish_one(worker, image)
    assert row['detected_intervals'] == row['size_pending_intervals'] == [[40., 120.]]
    assert row['complete_candidate_count'] == 1
    assert row['measurable_candidate_count'] == 0
    assert row['valid'] is False and row['reason'] == 'size_pending'
    assert row['feedback_conditional_diameters_um'] == []
    assert worker._bin['sum'] == 0


def wait_for(predicate):
    deadline = time.monotonic() + 3.0
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("Recognition worker did not reach the expected state")
        threading.Event().wait(0.002)


def test_reviewed_observer_uses_actual_models_and_same_frame_geometry(tmp_path):
    worker, image = make_observer(tmp_path, clock=lambda: 100.1)
    worker.set_workpoint(40.0, 20.0, 100.0)
    row = finish_one(worker, image)
    assert row["valid"] and row["eligible_after_wait"]
    assert row["hardware_frame_id"] == 1 and row["capture_monotonic"] == 100.0
    assert row["measurement_source"] == "async_cnn_endpoint_dino"
    assert row["model_calls"] == dict(endpoint=1, cnn=1, dino_crops=1)
    assert row["physical_accuracy_validated"] is False
    assert row["formal_mpc_qualified"] is False
    assert np.array_equal(worker.reviewed_model.prepared[0], worker.reviewed_model.reviewed[0])
    assert worker.fast_snapshot()["valid"] is False
    assert worker.pipeline is None
    assert worker.scale == pytest.approx(50.0 / (row["view_shape"][0] - 1))


def test_late_results_and_aging_snapshots_are_invalid(tmp_path):
    clock = [100.1]
    worker, image = make_observer(tmp_path, clock=lambda: clock[0])
    assert finish_one(worker, image)["valid"]
    clock[0] = 102.0
    assert worker.snapshot()["reason"] == "reviewed_measurement_stale"
    assert worker.snapshot()["valid"] is False
    assert finish_one(worker, image, hid=2)["valid"] is False


def test_workpoint_change_discards_an_inflight_review(tmp_path):
    worker, image = make_observer(tmp_path, clock=lambda: 100.1)
    worker.set_workpoint(40.0, 20.0, 100.0)
    worker._process(100.0, 1, image)
    task = worker._review_queue.get_nowait()
    worker.set_workpoint(50.0, 20.0, 101.0)
    assert worker._finish_model_frame(*task) is None
    assert worker.snapshot() is None and worker.periods() == []
    assert worker.reviewed_model.reviewed == []


def test_workpoint_change_during_review_discards_its_output(tmp_path):
    worker, image = make_observer(tmp_path, clock=lambda: 100.1)
    original = worker.reviewed_model.review

    def change(image, prepared):
        worker.set_workpoint(50.0, 20.0, 101.0)
        return original(image, prepared)

    worker.reviewed_model.review = change
    assert finish_one(worker, image) is None
    assert worker.snapshot() is None


def test_shifted_reference_prevents_any_model_inference(tmp_path):
    worker, image = make_observer(tmp_path, clock=lambda: 100.1)
    shifted = np.roll(image, 5, axis=1)
    row = finish_one(worker, shifted)
    assert row["reason"] == "geometry_invalid" and row["valid"] is False
    assert worker.reviewed_model.prepared == [] and worker.reviewed_model.reviewed == []
    assert row["models_executed"] == []


def test_async_review_does_not_block_fast_stage_and_replaces_pending_work(tmp_path):
    model = FakeReviewedModel()
    entered, release = threading.Event(), threading.Event()
    original = model.review

    def review(image, prepared):
        entered.set()
        assert release.wait(3.0)
        return original(image, prepared)

    model.review = review
    worker, image = make_observer(tmp_path, model=model)
    worker.start()
    try:
        worker.submit(SimpleNamespace(image=image, hardware_frame_id=1, host_monotonic_timestamp=time.monotonic()))
        assert entered.wait(3.0)
        for hid in (2, 3):
            worker.submit(
                SimpleNamespace(image=image, hardware_frame_id=hid, host_monotonic_timestamp=time.monotonic())
            )
            wait_for(lambda: worker.fast_snapshot()["hardware_frame_id"] == hid)
        assert worker._review_queue.qsize() == 1 and worker.review_replaced == 1
        release.set()
        wait_for(lambda: worker.snapshot() is not None and worker.snapshot()["hardware_frame_id"] == 3)
    finally:
        release.set()
        worker.close()
    rows = [json.loads(line) for line in (tmp_path / "online_measurements.ndjson").read_text().splitlines()]
    assert [row["hardware_frame_id"] for row in rows] == [1, 3]
    assert not worker._thread.is_alive() and not worker._review_thread.is_alive()


def test_review_failure_propagates_and_stops_both_workers(tmp_path):
    worker, image = make_observer(tmp_path)

    def broken(*args):
        raise ValueError("DINO inference failed")

    worker.reviewed_model.review = broken
    worker.start()
    worker.submit(SimpleNamespace(image=image, hardware_frame_id=1, host_monotonic_timestamp=time.monotonic()))
    wait_for(lambda: worker._error is not None)
    with pytest.raises(RuntimeError, match="DINO inference failed"):
        worker.close()
    assert not worker._thread.is_alive() and not worker._review_thread.is_alive()


@pytest.mark.parametrize("problem", ["mask", "direction", "age"])
def test_invalid_online_model_configuration_is_rejected(tmp_path, problem):
    kwargs = {
        "mask": dict(artifact_mask=np.zeros((2, 2), np.uint8)),
        "direction": dict(flow_direction="left_to_right"),
        "age": dict(maximum_result_age_s=float("nan")),
    }[problem]
    with pytest.raises(ValueError):
        make_observer(tmp_path, **kwargs)


def test_empty_candidates_preserve_unresolved_state(tmp_path):
    worker, image = make_observer(tmp_path, clock=lambda: 100.1)
    worker.reviewed_model.review = lambda *args: dict(intervals=[])
    row = finish_one(worker, image)
    assert row["reason"] == "phase_or_completeness_unresolved"
    assert row["valid"] is False and row["conditional_diameters_um"] == []


def test_closed_observer_rejects_new_frames_and_restart(tmp_path):
    worker, image = make_observer(tmp_path)
    worker.close()
    with pytest.raises(RuntimeError, match="Closed observer"):
        worker.submit(SimpleNamespace(image=image, hardware_frame_id=1, host_monotonic_timestamp=100.))
    with pytest.raises(RuntimeError, match="Closed observer"):
        worker.start()


def test_existing_live_entry_injects_review_models_before_pump_commands(tmp_path, monkeypatch):
    import cv2
    import tools.run_live_historical_mpc_trial as live

    events = []
    model = FakeReviewedModel()
    reference = np.ones((80, 200), np.uint8)
    assert cv2.imwrite(str(tmp_path / "pre_start.png"), reference)
    (tmp_path / "registered_geometry.json").write_text(
        json.dumps(dict(reference_patch_px=[100, 30, 30, 25], dx=0, dy=0))
    )
    worker = object.__new__(live.HistoricalTrialSession)
    worker.output_dir = tmp_path
    worker.detector_config = DetectorConfig()
    worker.args = SimpleNamespace(
        width_um=50.0,
        recognition_model=model,
        recognition_mask=reference,
        recognition_flow_direction="right_to_left",
        recognition_model_sources={"model": "bound"},
    )
    worker.sink = SimpleNamespace(start_observer=lambda observer: observer.start())
    worker._clock = lambda: 100.0
    worker._register_geometry = lambda: [dict(x1=0.0, x2=0.99, y1=y, y2=y) for y in (0.2, 0.8)]

    def observer(**kwargs):
        assert kwargs["reviewed_model"] is model and kwargs["artifact_mask"] is reference
        assert kwargs["model_sources"] == {"model": "bound"}
        events.append("models_injected")
        return SimpleNamespace(start=lambda: events.append("recognition_started"))

    monkeypatch.setattr(live, "OnlineDropletObserver", observer)
    monkeypatch.setattr(live.AFirstThreeSession, "_write_pump_parameters", lambda self: events.append("pump_commands"))
    worker._write_pump_parameters()
    assert events == ["models_injected", "recognition_started", "pump_commands"]


def test_feedback_updates_only_current_fresh_results_and_resets_with_geometry(tmp_path):
    from backend.vision.recognition_feedback import FeedbackParameterState

    class StatefulModel(FakeReviewedModel):
        def __init__(self):
            super().__init__()
            self.state=FeedbackParameterState(.55,6.)
            self.commits=[]

        def prepare(self,image,*,ignored_ranges):
            return dict(super().prepare(image,ignored_ranges=ignored_ranges),feedback_parameters=self.state.snapshot())

        def reset_feedback(self,*,keep_parameters=False):
            self.state.reset(keep_parameters=keep_parameters)

        def feedback_context_current(self,prepared):
            return prepared is not None and self.state.is_current(prepared.get('feedback_parameters',{}))

        def commit_feedback(self,prepared,result):
            self.commits.append(prepared['feedback_parameters'])
            return dict(committed=True)

    model=StatefulModel()
    clock=[100.1]
    worker,image=make_observer(tmp_path,model=model,clock=lambda:clock[0])
    worker.set_workpoint(40.,20.,100.)
    assert finish_one(worker,image)['feedback_parameter_update']['committed']
    assert len(model.commits)==1
    clock[0]=103.
    assert not finish_one(worker,image,hid=2)['valid']
    assert len(model.commits)==1
    worker._process(103.,3,image)
    task=worker._review_queue.get_nowait()
    worker.set_workpoint(50.,20.,104.)
    assert worker._finish_model_frame(*task) is None and len(model.commits)==1
    worker._process(104.,4,image)
    task=worker._review_queue.get_nowait()
    model.reset_feedback()
    clock[0]=104.1
    result=worker._finish_model_frame(*task)
    assert not result['valid'] and result['reason']=='recognition_context_changed'
    assert len(model.commits)==1


def test_observer_uses_source_metric_for_physical_size_and_keeps_raw_endpoint_length(tmp_path):
    from backend.vision.plug_geometry import equivalent_sphere_diameter_px
    from backend.vision.review_coordinates import source_channel_length_ratios

    model=FakeReviewedModel();model.measurement_coordinates='source_channel_metric'
    worker,image=make_observer(tmp_path,model=model,clock=lambda:100.1)
    result=finish_one(worker,image)
    ratios=source_channel_length_ratios(result['intervals'],worker._model_transform,tuple(result['view_shape']))
    assert result['lengths_px']==[80.]
    span=result['view_shape'][0]-1
    assert result['metric_lengths_px']==pytest.approx([ratios[0]*span])
    expected=equivalent_sphere_diameter_px(ratios[0],1.,1.)*50.
    assert result['conditional_diameters_um']==pytest.approx([expected])
