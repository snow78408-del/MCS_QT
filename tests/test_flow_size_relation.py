import pytest
from tools.flow_size_relation import fit,evaluate


def test_known_linear_function_and_unseen_domain():
    rows=[dict(date='a',uid=str(i),q1=q1,q2=q2,value=70-.1*(q1-70)-.5*(q2-20))
          for i,(q1,q2) in enumerate([(60,20),(70,20),(70,25),(80,25)])]
    m=fit(rows)
    assert m['b1']==pytest.approx(-.1)
    assert m['b2']==pytest.approx(-.5)
    assert evaluate(m,'a',65,22)['length_px']==pytest.approx(69.5)
    with pytest.raises(ValueError):evaluate(m,'new',70,20)


def test_fixed_q1_is_not_identified_as_zero_effect():
    m=fit([dict(date='a',uid=str(q),q1=70,q2=q,value=80-q/2) for q in (20,25)])
    assert m['flow_rank']==1
    assert evaluate(m,'a',60,20)['unidentifiable_flow_direction']
    assert not evaluate(m,'a',70,22)['unidentifiable_flow_direction']


def test_identifiability_uses_observed_affine_line_not_default_origin():
    m=fit([dict(date='a',uid=str(q),q1=60,q2=q,value=80-q/2) for q in (20,25)])
    assert not evaluate(m,'a',60,22)['unidentifiable_flow_direction']
    assert evaluate(m,'a',70,22)['unidentifiable_flow_direction']
    # Legacy local packages remain usable without inventing a 70/20 anchor.
    del m['domain_flow_centers']
    assert not evaluate(m,'a',60,22)['unidentifiable_flow_direction']


def test_shared_domains_have_separate_affine_anchors():
    rows=[dict(date=d,uid=f'{d}/{q}',q1=q1,q2=q,value=80-q/2)
          for d,q1 in [('a',60),('b',80)] for q in (20,25)]
    m=fit(rows)
    assert not evaluate(m,'b',80,22)['unidentifiable_flow_direction']
    assert evaluate(m,'b',60,22)['unidentifiable_flow_direction']
    del m['domain_flow_centers']
    assert evaluate(m,'b',80,22)['unidentifiable_flow_direction'] is None
