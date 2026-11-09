from __future__ import annotations

import hashlib
import json

from tools.audit_prediction_feedback_adjustments import audit
from test_commissioning_mpc import controller
from test_settled_response import window


def test_audit_retains_holds_and_missing_endpoints_without_inventing_responses(tmp_path):
    path=tmp_path/'session'
    path.mkdir()
    payload=dict(solves=[dict(transaction_committed=False,result='hold'),dict(transaction_committed=True)])
    source=path/'mpc_solves.json'
    source.write_text(json.dumps(payload),encoding='utf-8')
    original=source.read_bytes()
    result=audit(tmp_path)
    assert result['usable_response_count']==0
    assert [r['reason'] for r in result['records']]==['hold','no qualified six-period post-transaction response']
    assert source.read_bytes()==original and not result['hardware_accessed']


def test_audit_replays_with_verified_flows_and_bound_model_hash(tmp_path):
    c=controller()
    model_path=tmp_path/'model.json'
    model_path.write_text(json.dumps(dict(model=dict(output_unit='candidate_axial_strip_px',quadratic=True,
        coefficients=c.adapter.coefficients.tolist(),tau_s=30.,delay_s=0.),
        support_points=c.adapter.points.tolist())),encoding='utf-8')
    path=tmp_path/'session'
    path.mkdir()
    def save(name,value):
        (path/name).write_text(json.dumps(value),encoding='utf-8')
    save('mpc_solves.json',dict(solves=[dict(transaction_committed=True,
        source_window=window((60.,22.),75.,0.,1),verified_flows_ul_min=[61.,22.],
        transaction_started_monotonic=61.,transaction_completed_monotonic=65.,
        controller=dict(model_source=str(model_path),measurement_domain=c.adapter.domain),
        command=dict(q1=61.,q2=22.))]))
    save('final_steady_observation.json',dict(qualified=True,observation=window((61.,22.),75.13,155.,2)))
    save('response_wait_policy.json',dict(seconds=90.))
    save('session_plan.json',dict(historical_model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
        apparatus=dict(scale_um_per_px=1.5),measurement_definition=dict(width_um=50.,depth_um=50.),target_um=78.))
    result=audit(tmp_path)
    assert result['usable_response_count']==1 and result['observed_input_excitation_rank']==1
    row=result['records'][0]
    assert row['measurement_update']['anchor_updated'] and not row['measurement_update']['gains_updated']
    assert not row['replay_was_executed']
    model_path.write_text('{}',encoding='utf-8')
    result=audit(tmp_path)
    assert result['usable_response_count']==0 and 'hash' in result['records'][0]['reason']
