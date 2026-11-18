from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from backend.vision.measurement_readiness import readiness_errors
from tools import run_fixed_q2_survey as survey
from tools.plan_random_chip_survey import make_plans
from backend.orchestrator.random_survey import RandomSurveyConfig
from test_cycle_model_review import CycleModel
from test_transient_capture_entrypoints import valid_plan
from tools.run_a_first_three import AFirstThreeSession


def online_settings():
    return dict(enabled=True, feedback_control_enabled=False, data_status='pending_review',
                channel_width_um=50., channel_depth_um=50.)


def template(directory: Path, image=None, walls=None, patch=None):
    directory.mkdir(parents=True, exist_ok=True)
    if image is None:
        image = np.random.default_rng(7).integers(20, 190, (160, 240), dtype=np.uint8)
    path = directory / 'reference.png'
    assert cv2.imwrite(str(path), image)
    plan = valid_plan(directory / 'capture')
    plan.update(private_context_key='simulated-current-chip', capture_intent='online_identification',
        flow_direction='right_to_left', geometry_reference_image=str(path),
        reference_walls=walls or [dict(x1=.02, x2=.98, y1=y, y2=y) for y in (.3, .7)],
        geometry_guard=dict(reference_patch_px=patch or [180, 5, 30, 25]),
        online_recognition=online_settings())
    plan['apparatus'].update(pump_port='SIMULATED', camera_unique_id='HIKROBOT:DIRECT:SIMULATED')
    plan['flow_plan'].update(campaign_profile='randomized_online_identification',
        baseline_q1_ul_min=60., baseline_q2_ul_min=20., q1_allowed_range_ul_min=[29.5, 90.5],
        q2_allowed_range_ul_min=[19.5, 20.5], max_step_ul_min=10., steps=[], transaction_budget_s=30.,
        max_cumulative_delivery_each_ul=900., usable_confirmed_ul=dict(oil=1000., water=1000.))
    plan['capture_plan'].update(requested_fps=100., requested_gain=0.,
        timestamp_source_and_units='simulated monotonic seconds', max_no_valid_frame_s=3.)
    return plan, image


class ReplayClock:
    def __init__(self):
        self.value = 100.

    def __call__(self):
        return self.value

    def advance_to(self, value):
        self.value = max(self.value, value)


class ReplayCamera:
    def __init__(self, clock, image):
        self.clock, self.image = clock, image
        self.last = 0.
        self.frame_id = 0
        self.features = {}
        self.closed = False

    def discover_devices(self):
        return [SimpleNamespace(unique_id='HIKROBOT:DIRECT:SIMULATED', available=True)]

    def open(self, device):
        pass

    def start_stream(self):
        pass

    def stop_stream(self):
        pass

    def close(self):
        self.closed = True

    def set_feature(self, name, value):
        self.features[name] = value

    def get_feature(self, name):
        return self.features.get(name)

    def read_frame(self, timeout_ms):
        stamp = self.clock()
        if stamp <= self.last:
            threading.Event().wait(.001)
            return SimpleNamespace(valid=False)
        self.last = stamp
        self.frame_id += 1
        return SimpleNamespace(valid=True, image=self.image.copy(), device_unique_id='HIKROBOT:DIRECT:SIMULATED',
            frame_id=self.frame_id, hardware_frame_id=self.frame_id, host_monotonic_timestamp=stamp)


class ReplayPump:
    def __init__(self, clock, failure=None):
        self.clock, self.failure = clock, failure
        self.flows = [60., 20.]
        self.running = False
        self.stops = 0
        self.updates = []
        self.closed = False

    def connect_and_probe(self):
        return SimpleNamespace(comm_established=True)

    def read_rse(self):
        return SimpleNamespace(ok=True, parsed_reply=SimpleNamespace(system_running=self.running,
            channel_running=[self.running, self.running, False, False]))

    def get_current_q_state(self):
        return tuple(self.flows)

    def channel_params_for_flow(self, channel, flow):
        return float(flow)

    def flow_from_channel_params(self, params):
        return float(params)

    def write_wsp_and_verify(self, channel, params):
        self.flows[channel-1] = params
        return SimpleNamespace(ok=True)

    def start_infusion_and_verify(self, channels):
        self.running = True
        return SimpleNamespace(ok=self.failure != 'start')

    def update_flow_while_running(self, q1, q2):
        self.updates.append((q1, q2))
        self.clock.advance_to(self.clock()+2.)
        self.flows[:] = [q1, q2]
        threading.Event().wait(.01)
        return SimpleNamespace(ok=self.failure != 'transaction', still_running=True,
            stop_verified_before_write=True, restart_verified=self.failure != 'transaction',
            readback_completed_monotonic=self.clock())

    def stop_system_and_verify(self):
        self.running = False
        self.stops += 1
        return SimpleNamespace(ok=True)

    def disconnect(self):
        self.closed = True


class AcceleratedSession(survey.FixedQ2SurveySession):
    """Change only the wait clock; keep the production lifecycle and workers."""

    fault = None
    replay_interval_s = .4

    def _wait_for(self, predicate):
        deadline = time.monotonic() + 15.
        while not predicate():
            self._raise_reader_error()
            self.sink.check()
            if time.monotonic() > deadline:
                raise TimeoutError('Simulated camera or recognition did not drain')
            threading.Event().wait(.001)

    def _advance_source(self, stamp):
        self._clock.advance_to(stamp)
        self._wait_for(lambda: (self.sink._last_stamp or 0.) >= stamp)
        observer = getattr(self.sink, 'observer', None)
        if observer is not None:
            with self.sink._observer_lock:
                submitted = observer.last_submitted_stamp
            if submitted >= stamp:
                self._wait_for(lambda: (observer.fast_snapshot() or {}).get('capture_monotonic', 0.) >= submitted)

    def _wait_segment(self, duration_s):
        start, end = self._clock(), self._clock()+duration_s
        tick = start+.0001
        while self._clock() < end:
            if self.segment_records and self.fault == 'stop' and self._clock()-start > 2.:
                (self.output_dir / 'STOP').touch()
            # Exercise the existing STOP, liquid and storage checks.
            AFirstThreeSession._wait_segment(self, 0.)
            observer = getattr(self.sink, 'observer', None)
            if observer is not None and observer._cycles:
                index = min(observer._cycles)
                close = observer._not_before + index*observer.control_cycle_s + observer.cycle_timing.acquisition_s
                if self._clock() < close <= tick:
                    self._advance_source(close)
                    self._wait_for(lambda: any(p['index'] == index for p in observer.periods()))
            self._advance_source(min(tick, end))
            tick += self.replay_interval_s


def build_session(directory, *, failure=None, model=None, image=None, walls=None, patch=None,
                  block_index=0, model_sources=None):
    plan, image = template(directory, image, walls, patch)
    config = RandomSurveyConfig(seed=20261116, targets=(30., 40., 50., 60., 70., 80., 90.))
    campaign = make_plans(plan, config, 'simulated-current-chip', directory/'campaign',
                          online_identification=online_settings())
    plan = campaign['blocks'][block_index]['plan']
    output = directory / 'capture'
    plan['capture_plan']['output_directory'] = str(output)
    clock = ReplayClock()
    camera, pump = ReplayCamera(clock, image), ReplayPump(clock, failure)
    sink = survey.OnlineSurveyRecorder(directory=output, interval_s=1., walls=[])
    worker = AcceleratedSession.for_device_free_tests(plan=plan, camera=camera, pump=pump, locks=[], sink=sink,
        output_dir=output, clock=clock, log=lambda message: None, online_recognition=True,
        reviewed_model=model or CycleModel(), model_sources=model_sources or {'simulated-model': 'test-double'})
    worker.fault = failure
    return worker, pump, camera, sink, campaign


def test_online_identification_collects_pending_data_with_production_lifecycle(tmp_path):
    worker, pump, camera, sink, _ = build_session(tmp_path)
    report = worker.run()
    assert report['completed'], report['original_error']
    assert report['stop']['verified'] and pump.stops >= 1 and not pump.running
    assert pump.closed and camera.closed
    assert report['result_layers']['measurement_accepted'] is False
    nodes = [r for r in worker.segment_records if r['measurement_eligible']]
    assert len(nodes) == 3
    assert all(r['observation_finished_monotonic'] - r['observation_started_monotonic'] == pytest.approx(180.) for r in nodes)
    assert all(r['online_measurement_summary']['valid_frames'] > 0 for r in nodes)
    rows = [json.loads(line) for line in (worker.output_dir/'online/online_measurements.ndjson').read_text().splitlines()]
    assert rows and all(r['eligible_after_wait'] for r in rows)
    for row in rows:
        path = Path(row['source_original_path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['source_original_sha256']
    assert sink.observer._thread is not None and not sink.observer._thread.is_alive()
    assert not sink.observer._review_thread.is_alive()


@pytest.mark.parametrize('failure', ['start', 'transaction', 'stop'])
def test_online_identification_faults_preserve_stop_and_partial_data(tmp_path, failure):
    worker, pump, camera, sink, _ = build_session(tmp_path, failure=failure)
    report = worker.run()
    assert not report['completed'] and report['original_error']
    assert report['stop']['verified'] and not pump.running and pump.closed and camera.closed
    assert (worker.output_dir/'session_summary.json').is_file()
    assert sink._thread is None
    assert not sink.observer._review_thread.is_alive()


def test_identification_mode_cannot_declare_automatic_feedback_or_qualified_data(tmp_path):
    plan, _ = template(tmp_path)
    assert not readiness_errors(plan)
    plan['online_recognition']['feedback_control_enabled'] = True
    assert readiness_errors(plan)
    plan['online_recognition'] = online_settings()
    plan['online_recognition']['data_status'] = 'qualified'
    assert readiness_errors(plan)


def test_missing_recognition_weights_fail_before_the_device_lifecycle(tmp_path, monkeypatch):
    worker, pump, _, _, _ = build_session(tmp_path)
    worker._recognition_model = None

    def unavailable(**kwargs):
        raise FileNotFoundError('Default recognition weights unavailable')

    monkeypatch.setattr(survey, 'load_default_recognition', unavailable)
    with pytest.raises(FileNotFoundError, match='weights unavailable'):
        worker.run()
    assert pump.stops == 0 and pump.updates == [] and not pump.running
    assert not worker.hardware_touched


def test_cli_preflight_warms_actual_model_interface_without_constructing_devices(tmp_path, monkeypatch):
    plan, _ = template(tmp_path)
    plan['identification_stages'] = [dict(label='single', q1_ul_min=60., q2_ul_min=20., duration_s=180.)]
    path = tmp_path/'plan.json'
    path.write_text(json.dumps(plan))

    class Model(CycleModel):
        def prepare(self, image, *, ignored_ranges=()):
            return super().prepare(image, ignored_ranges=ignored_ranges)

    model = Model()
    monkeypatch.setattr(survey, 'load_default_recognition', lambda **kw: (model, {'frozen': 'test'}))
    monkeypatch.setattr(survey.live, 'PumpHardwareService', lambda **kw: pytest.fail('Preflight constructed hardware'))
    monkeypatch.setattr(survey, 'ModelLibrary', lambda **kw: pytest.fail('Preflight changed the library'))
    assert survey.main(['--plan', str(path)]) == 0
    assert model.batches == [(1, 32)]
    assert not Path(plan['capture_plan']['output_directory']).exists()
