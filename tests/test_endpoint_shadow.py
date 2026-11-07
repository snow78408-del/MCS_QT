from __future__ import annotations
import numpy as np
import pytest
from backend.vision.endpoint_shadow import bound_endpoint_proposals, endpoint_features, ShadowEndpointCorrection


def test_overlap_fallback_propagates_and_preserves_objects():
    old=[(10,20),(25,35),(40,50)]
    result=bound_endpoint_proposals(old,[(10,18),(17,34),(38,48)],100)
    assert result==[(10.,20.),(25.,35.),(38.,48.)]
    assert len(result)==len(old)


@pytest.mark.parametrize('proposal', [(float('nan'),30),(-1,30),(25,20),(0,90)])
def test_unusable_correction_keeps_original(proposal):
    assert bound_endpoint_proposals([(20,30)],[proposal],100)==[(20.,30.)]


def test_feature_intensity_offset_invariance_and_shape():
    im=np.arange(30*200).reshape(30,200).astype('float32')
    a=endpoint_features(im,50,100);b=endpoint_features(im+10,50,100)
    assert a.shape==(157,)
    np.testing.assert_allclose(a,b,atol=1e-6)


def test_model_rejects_nonfinite_coefficients(tmp_path):
    p=tmp_path/'bad.npz';np.savez(p,mean=np.zeros(157),scale=np.ones(157),coef=np.full((158,2),np.nan),maximum_shift_px=8)
    with pytest.raises(ValueError):ShadowEndpointCorrection(p)
