import numpy as np
import pytest

from tools.ratio_total_relation import flow_features,fit_pairs,predict_pair,fit_absolute,predict_absolute


def test_known_pair_law_and_zero_change():
    rows=[]
    for i,(a,b) in enumerate([([60,20],[75,20]),([70,20],[70,25]),([75,25],[60,25])]):
        ratio=np.exp((flow_features(b)-flow_features(a))@[.2,-.4])
        rows.append(dict(id=str(i),date=str(i),qbefore=a,qafter=b,before=70.,after=70*ratio))
    model=fit_pairs(rows)
    assert model['coefficients']==pytest.approx([.2,-.4])
    assert predict_pair(model,[70,20],[70,20],72)['length_px']==pytest.approx(72)
    assert model['physical_input_rank']==2
    assert predict_pair(model,[60,20],[75,25],70)['simultaneous_change_unvalidated']


def test_single_actuator_does_not_claim_other_direction_is_identified():
    rows=[dict(id=str(q),date='a',qbefore=[70,20],qafter=[70,q],before=70,after=65) for q in [24,25]]
    model=fit_pairs(rows)
    assert model['physical_input_rank']==1
    assert predict_pair(model,[70,20],[75,20],70)['length_px'] is None
    assert predict_pair(model,[70,20],[70,25],70)['input_direction_supported']


def test_absolute_law_is_domain_bound_and_never_labels_pixels_as_diameter():
    rows=[dict(id=str(i),q=q,length=72*np.exp((flow_features(q)-np.log([3,90]))@[.2,-.3]))
          for i,q in enumerate([[60,20],[75,20],[60,25],[75,25]])]
    model=fit_absolute(rows)
    assert model['reference_length_px']==pytest.approx(72)
    answer=predict_absolute(model,[67.5,22.5],domain=model['domain'])
    assert answer['length_px']==pytest.approx(72) and answer['physical_diameter_um'] is None
    with pytest.raises(ValueError):predict_absolute(model,[70,20],domain='new_chip')
    with pytest.raises(ValueError):flow_features([0,20])
    with pytest.raises(ValueError):fit_absolute(rows[:2])
