from __future__ import annotations

from tools.review_fixed_wall_endpoints import inspect_strip
from test_phase_intensity_calibration import dim_train


def test_carrier_guard_and_registered_endpoints_preserved(monkeypatch):
    calls=[]
    def measure(image,width,**kwargs):
        calls.append(kwargs);return [(10,80)]
    monkeypatch.setattr('tools.review_fixed_wall_endpoints.calibrated_phase_intervals',measure)
    r=inspect_strip(dim_train(),2)
    assert [c['endpoint_support_fraction'] for c in calls]==[.02,.03,.04]
    assert all(c['support_fraction']==.02 and c['intensity_scale']==2 for c in calls)
    assert r['intervals']==[(10,80)] and r['max_matched_shift_px']==0


def test_continuous_phase_not_reported_as_stable_measurement():
    r=inspect_strip(dim_train(jet=True),2)
    assert r['intervals']==[] and r['max_matched_shift_px'] is None
    assert not r['measurement_accepted']
