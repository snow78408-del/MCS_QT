from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from backend.vision.cycle_monitor import CycleCandidateMonitor
from backend.vision.measurement_uncertainty import diameter_error_allowance
from test_cycle_model_review import CycleModel
from test_online_model_review import make_observer


def feed(monitor, stamp, length=80., *, index=0, acquisition=False, geometry=True):
    return monitor.observe(stamp=stamp, index=index, acquisition=acquisition,
        intervals=[] if length is None else [[10., 10.+length]],
        geometry_valid=geometry, hardware_frame_id=int(stamp*100))


def baseline(monitor):
    for t in (100., 100.3, 100.6):
        feed(monitor, t, acquisition=True)


@pytest.mark.parametrize('length,geometry,reason', [
    (120., True, 'candidate_length_changed'), (None, True, 'candidates_unresolved'),
    (80., False, 'geometry_changed')])
def test_persistent_late_change_requires_new_review(length, geometry, reason):
    monitor=CycleCandidateMonitor()
    baseline(monitor)
    for t in (105., 105.25, 105.5):
        state=feed(monitor, t, length, geometry=geometry)
    assert state['review_required'] and state['alarm']['reason']==reason
    monitor.confirm_review(source_start=100.,valid=True)
    assert monitor.snapshot()['review_required']
    # Recovery candidates alone cannot authorize measurements.
    assert feed(monitor, 105.6)['review_required']
    monitor.confirm_review(source_start=110.,valid=False)
    assert monitor.snapshot()['review_required']
    monitor.confirm_review(source_start=110.,valid=True)
    assert not monitor.snapshot()['review_required']


def test_isolated_change_and_sparse_samples_do_not_claim_persistent_alarm():
    monitor=CycleCandidateMonitor()
    baseline(monitor)
    assert not feed(monitor,105.,120.)['review_required']
    assert not feed(monitor,105.1)['review_required']
    for t in (106.,107.,108.):
        assert not feed(monitor,t,120.)['review_required']
    monitor.reset()
    assert monitor.snapshot() is None


def test_online_alarm_preserves_original_and_invalidates_feedback(tmp_path):
    class Monitored(CycleModel):
        length=80.
        def prepare(self,image,**kwargs):
            return dict(super().prepare(image,**kwargs),monitor_intervals=[[10.,10.+self.length]])
    clock=[100.]
    model=Monitored()
    worker,image=make_observer(tmp_path,model=model,clock=lambda:clock[0])
    worker.set_workpoint(40.,20.,100.)
    for i,t in enumerate((100.,100.3,100.6,100.9)):
        worker._process(t,i+1,image)
    clock[0]=101.
    worker._review_cycle(*worker._take_closed_cycle())
    assert worker.snapshot()['valid']
    model.length=120.
    for i,t in enumerate((101.1,101.35,101.6)):
        clock[0]=t
        audit=worker._prepare_model_frame(t,i+5,image)
    assert worker.snapshot()['reason']=='continuous_candidates_require_review'
    assert not worker.snapshot()['valid']
    assert audit['continuous_candidate_monitor']['review_required']
    from pathlib import Path
    original=Path(audit['monitor_original_path'])
    assert original.is_file() and len(audit['monitor_original_sha256'])==64
    assert worker.health_snapshot() is None  # direct processing bypasses capture health
    worker.set_workpoint(50.,20.,110.)
    assert worker.snapshot() is None and worker._candidate_monitor.snapshot() is None


def test_optical_allowance_propagates_without_sqrt_frame_discount():
    from tools.run_live_historical_mpc_trial import period_measurement_noise
    profile=dict(relative_length_allowance=.1)
    floor=diameter_error_allowance([90.],[80.],30.,profile)
    assert floor==pytest.approx(3.)
    assert diameter_error_allowance([90.]*100,[80.]*100,30.,profile)==floor
    row=dict(mean_um=80.,cv_percent=1.,optical_error_allowance_um=floor)
    assert period_measurement_noise([row]*6)==floor
    assert period_measurement_noise([dict(row,cv_percent=10.)])==8.
    assert period_measurement_noise([dict(row,optical_error_allowance_um=None)]) is None
    with pytest.raises(ValueError):
        diameter_error_allowance([10.],[80.],30.,profile)


def test_reviewed_cycle_exports_optical_noise_floor(tmp_path):
    class Noisy(CycleModel):
        def review(self,*args):
            return dict(super().review(*args),optical_error_model=dict(relative_length_allowance=.1))
        def review_many(self,frames,prepared_frames,**kwargs):
            return [self.review(a,b) for a,b in zip(frames,prepared_frames)]
    clock=[100.]
    worker,image=make_observer(tmp_path,model=Noisy(),clock=lambda:clock[0])
    worker.set_workpoint(40.,20.,100.)
    for i,t in enumerate((100.,100.3,100.6,100.9)):
        worker._process(t,i+1,image)
    clock[0]=101.
    rows,period=worker._review_cycle(*worker._take_closed_cycle())
    assert period['optical_error_allowance_um']>0
    assert period['optical_error_allowance_um']==max(r['optical_error_allowance_um'] for r in rows)
