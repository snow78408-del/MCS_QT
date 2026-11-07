from __future__ import annotations

import numpy as np
import pytest

from backend.vision.completeness import completeness_features,CompletenessVerifier
from tools.completeness_verifier_lab import label_candidates


def test_features_preserve_meniscus_flanks_and_ignore_uniform_lighting_shift():
    gray=np.random.default_rng(4).normal(120,15,(30,200)).astype(np.float32)
    x=completeness_features(gray,(40,90))
    assert x.shape==(217,)
    np.testing.assert_allclose(x,completeness_features(gray+10,(40,90)),atol=3e-6)
    assert not np.allclose(x,completeness_features(gray[:,::-1],(40,90)))


def test_uncertain_or_partially_overlapping_truth_does_not_become_negative_thread_label():
    answer=dict(objects=[dict(kind='complete',interval=[20,60]),dict(kind='uncertain',interval=[100,140])])
    assert label_candidates([(20,60),(1,10),(45,80),(100,140)],answer)==[1,0,None,None]


def test_truncated_candidates_cannot_pass_even_when_model_probability_is_high():
    model=CompletenessVerifier(np.zeros(217),np.ones(217),np.r_[np.zeros(217),10.])
    result=model.assess(np.full((30,200),120,np.uint8),[(1,40),(70,110)])
    assert result[0]['status']=='truncated'
    assert result[1]['status']=='complete_candidate'
    assert all(not r['control_authorized'] and not r['physical_detachment_proven'] for r in result)


def test_rejected_candidate_remains_unresolved_instead_of_claiming_a_thread():
    model=CompletenessVerifier(np.zeros(217),np.ones(217),np.r_[np.zeros(217),-10.])
    result=model.assess(np.full((30,200),120,np.uint8),[(70,110)])
    assert result[0]['status']=='unresolved'


def test_weighted_fit_roundtrip_and_authority_rejection(tmp_path):
    rng=np.random.default_rng(5);x=rng.normal(size=(30,217));labels=(x[:,0]>0).astype(float)
    model=CompletenessVerifier.fit(x,labels,np.ones(30))
    p=tmp_path/'model.npz';model.save(p)
    np.testing.assert_array_equal(model.probabilities(x),CompletenessVerifier.load(p).probabilities(x))
    with np.load(p) as source:fields={k:source[k] for k in source.files}
    fields['control_authorized']=True;np.savez(p,**fields)
    with pytest.raises(ValueError,match='authority'):CompletenessVerifier.load(p)
    with pytest.raises(ValueError):CompletenessVerifier.fit(x,np.ones(30),np.ones(30))
