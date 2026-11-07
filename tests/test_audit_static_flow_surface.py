import numpy as np
from tools.audit_static_flow_surface import design, fit_predict


def test_flow_only_prediction_does_not_use_test_length():
    train=[dict(q1=q,q2=20.,value=100.-q/2) for q in (50.,60.,70.)]
    test=[dict(q1=65.,q2=20.,value=1.)]
    expected=fit_predict(train,test,'linear')
    test[0]['value']=9999.
    np.testing.assert_allclose(fit_predict(train,test,'linear'),expected)
    np.testing.assert_allclose(expected,[67.5])


def test_fixed_q1_does_not_identify_full_surface():
    x=design(np.array([[70.,20.],[70.,25.],[70.,20.]]),'linear')
    assert np.linalg.matrix_rank(x)==2
