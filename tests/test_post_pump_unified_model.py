import numpy as np
import pytest

from tools.post_pump_unified_model import flow_basis, fit, plan, make_bins, steady_rows, forecast_package
from tools.post_pump_unified_model import apply_profile


def test_ratio_total_coordinates_and_invalid_flows():
    assert flow_basis([67.5,22.5]) == pytest.approx([0,0])
    assert len(flow_basis([70,20],True)) == 5
    with pytest.raises(ValueError):
        flow_basis([0,20])


def test_known_response_is_recovered_and_zero_input_has_zero_response():
    rows=[]
    for i,(a,b) in enumerate([([50,20],[70,20]),([70,20],[70,25]),([60,25],[75,25]),([90,20],[50,20])]):
        gain=(flow_basis(b)-flow_basis(a))@np.array([.2,-.35])
        rows.append(dict(uid=str(i),date=str(i),q0=a,q1=b,before=70,after=70*np.exp(gain)))
    model=fit(rows)
    assert model['coefficients']==pytest.approx([.2,-.35],abs=.015)
    assert np.allclose(plan(model,dict(q0=[70,20],q1=[70,20],base=70)),70)
    assert model['control_authorized'] is False


def test_missing_frames_are_not_zero_or_time_compressed():
    rows=[dict(t=i,values={'2':70 if i<7 else None}) for i in range(10)]
    rows += [dict(t=i,values={'2':72}) for i in range(20,30)]
    bins=make_bins(rows,'2')
    assert bins[0]['value'] is None and bins[1]['value'] is None
    assert bins[2]['value']==72 and len(bins)==30


def test_excluded_phase_cannot_enter_formula_even_with_perfect_coverage():
    stages=[dict(uid=str(i),date='20261014',block='a',q1=q,q2=20,
                 exclusion='unresolved_phase_identity' if i==1 else None,
                 bins={'main':[dict(value=70)]*30}) for i,q in enumerate([80,90])]
    rows,excluded=steady_rows(stages,'main')
    assert not rows and excluded[0]['reason']=='unresolved_phase_identity'


def test_different_refill_blocks_never_create_an_artificial_transition():
    stages=[dict(uid=str(i),date='20261014',block=str(i),q1=q,q2=20,
                 exclusion=None,bins={'main':[dict(value=70)]*30}) for i,q in enumerate([70,80])]
    assert steady_rows(stages,'main')==([],[])


def test_package_refuses_extrapolation_and_unidentified_direction():
    row=dict(uid='a',date='20261026',q0=[70,20],q1=[70,25],before=70,after=65)
    model=fit([row])
    package=dict(schema='post-pump-unified-offline-v1',policy={'10':'ratio_total_offset'},
                 dynamic={'ratio_total':model})
    answer=forecast_package(package,q_before=[70,20],q_after=[70,25],baseline_px=70,
                            completed_bins=[69,None,68],horizon_s=10)
    assert answer['predicted_length_px']>0 and answer['physical_diameter_um'] is None
    assert answer['target_interval_s']==[30,40]
    answer=forecast_package(package,q_before=[70,20],q_after=[75,20],baseline_px=70,
                            completed_bins=[],horizon_s=10)
    assert answer['predicted_length_px'] is None and not answer['input_direction_supported']


def test_domain_profile_is_not_chosen_by_values_and_does_not_mutate_source():
    stages=[dict(date=d,bins={'main':[dict(value=80)],'scale1':[dict(value=70)]})
            for d in ('20261014','20261030')]
    result=apply_profile(stages,'registered')
    assert [s['bins']['main'][0]['value'] for s in result]==[70,80]
    assert stages[0]['bins']['main'][0]['value']==80
    stages[0]['bins']['scale1'][0]['value']=999
    assert apply_profile(stages,'registered')[0]['measurement_intensity_scale']==1
