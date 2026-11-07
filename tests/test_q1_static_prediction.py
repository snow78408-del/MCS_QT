import json
import pytest
from tools.q1_static_prediction import fit,predict,load
from tools.q2_prediction_gate import json_bytes,object_hash
from tools.analyze_q2_v2 import sha256
from test_q2_capture_gates import gated_session
from tools.q2_capture_gates import validate_gates
from tools.plant_flow_transient_capture import CaptureLifecycleError


def test_static_fit_uses_flows_without_recent_size():
    rows=[dict(q1=q1,q2=q2,center=100-q1+q2) for q1,q2 in [(60,20),(75,20),(60,25),(75,25)]]
    coef=fit(rows,'linear')
    assert predict(coef,'linear',65,22.5)==pytest.approx(57.5)


def static_session(tmp_path):
    s,calls,_=gated_session(tmp_path)
    s.plan['flow_plan']['campaign_profile']='q1_validation_V_up_20261030'
    s._upper_rates=(65.5,23.)
    s.pump.get_current_q_state=lambda:(70.,22.5)
    s.plan['stage_gates']['role']='validation'
    s.plan['stage_gates']['readiness'].update(mode='fixed_startup_30s',remind_after_s=30,maximum_wait_s=45)
    s._verified_start_monotonic=0.
    s.plan['stage_gates']['prediction'].update(required=True,protocol='q1_static')
    bundle=dict(schema='q1-static-validation-v1',chip_id='chip_test',camera_id='test_camera',
        camera={'requested_exposure_us':80.,'requested_gain':10.},
        reference_sha256=sha256(tmp_path/'reference.png'),walls_sha256=object_hash(s.plan['reference_walls']),
        training=[{'session_id':'train'}],source_hashes={},predictions={'65.0':{'constant':{'center_px':80.}},'70.0':{'constant':{'center_px':80.}}})
    path=tmp_path/'static.json';path.write_bytes(json_bytes(bundle))
    s.plan['stage_gates']['prediction'].update(bundle_path=str(path),bundle_sha256=sha256(path))
    return s,calls,path


def test_predictions_sealed_before_start_and_no_baseline_worker(tmp_path):
    s,calls,_=static_session(tmp_path)
    assert not validate_gates(s.plan)
    s._prepare_stage_gates()
    assert (tmp_path/'prospective_static_predictions.json').exists()
    s._launch_prediction_worker=lambda:pytest.fail('No dynamic worker permitted')
    s._run_segments()
    assert calls==[(70.,22.5)]
    assert s.segment_records[0]['observation_started_monotonic']==30.


@pytest.mark.parametrize('fault',['bundle','geometry','camera','chip','source','identity'])
def test_static_identity_or_hash_mismatch_is_blocked(tmp_path,fault):
    s,_,path=static_session(tmp_path)
    if fault=='bundle':path.write_text('{}')
    if fault=='geometry':s.plan['reference_walls'][0]['x1']=.2
    if fault=='camera':s.plan['capture_plan']['requested_gain']=11.
    if fault=='chip':s.plan['apparatus']['chip_id']='different'
    if fault in ('source','identity'):
        b=json.loads(path.read_text())
        if fault=='source':b['source_hashes']={'tools/q1_static_prediction.py':'invalid'}
        else:b['training']=[{'session_id':s.plan['session_id']}]
        path.write_bytes(json_bytes(b));s.plan['stage_gates']['prediction']['bundle_sha256']=sha256(path)
    with pytest.raises(ValueError):load(s.plan)


def test_tampered_local_prediction_prevents_flow_switch(tmp_path):
    s,calls,_=static_session(tmp_path);s._prepare_stage_gates()
    (tmp_path/'prospective_static_predictions.json').write_text('{}')
    with pytest.raises(CaptureLifecycleError,match='changed'):
        s._run_segments()
    assert not calls
