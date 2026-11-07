from __future__ import annotations

import numpy as np
import pytest

from tools.adapt_endpoint_cnn import uncertain_targets, fold_indices


def test_uncertain_boundaries_and_unlabeled_edges_are_not_negative():
    image=np.full((32,200),80.)
    image[2:8]+=5
    image[24:30]-=5
    ref=dict(envelopes=[dict(low=[30,70],high=[34,74],mean=[32,72]),
                        dict(low=[110,150],high=[114,154],mean=[112,152])],disputed=[])
    y,m=uncertain_targets(ref,image)
    x=np.linspace(0,199,720)
    assert np.all(m[x<30]==0)
    assert np.all(m[(x>=30)&(x<=36)]==0)
    assert np.all(y[(x>36)&(x<68)]==1)
    assert np.all(m[(x>80)&(x<100)]==.5)
    ref['disputed']=[[80,95]]
    _,m=uncertain_targets(ref,image)
    assert np.all(m[(x>=78)&(x<=97)]==0)


def test_no_negative_gap_without_carrier_evidence():
    ref=dict(envelopes=[dict(low=[30,70],high=[30,70],mean=[30,70]),
                        dict(low=[110,150],high=[110,150],mean=[110,150])],disputed=[])
    _,m=uncertain_targets(ref,np.full((32,200),80.))
    x=np.linspace(0,199,720)
    assert np.all(m[(x>75)&(x<105)]==0)


def test_whole_block_is_held_out():
    rows=[dict(id='a',block='A'),dict(id='b',block='A'),dict(id='c',block='B')]
    assert fold_indices(rows,'A')==([2],[0,1])
    with pytest.raises(ValueError):
        fold_indices(rows,'C')
    with pytest.raises(ValueError):
        fold_indices([dict(id='a',block='A'),dict(id='a',block='B')],'A')
