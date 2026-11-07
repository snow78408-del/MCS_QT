import pytest
from tools.conditional_size_distribution import summarize,combine,target_probability,compare_targets


def test_frames_not_candidates_have_equal_weight():
    d=summarize([{'candidate_lengths_strip_px':[60.]*10},{'candidate_lengths_strip_px':[80.]},{'candidate_lengths_strip_px':[]}])
    assert d['mean']==pytest.approx(70)
    assert d['coverage']==pytest.approx(2/3)
    assert target_probability(d,59,61)==pytest.approx(.5)


def test_blocks_have_equal_weight_and_no_missing_zero_lengths():
    a=dict(block='a',**summarize([{'candidate_lengths_strip_px':[60.]}]))
    b=dict(block='b',**summarize([{'candidate_lengths_strip_px':[80.]}]))
    assert combine([a,a,b])['mean']==pytest.approx(70)
    assert summarize([{'candidate_lengths_strip_px':[]}])['mass']==[]


def test_query_only_ranks_observed_flows():
    d=dict(q1=70,q2=20,window='tail',context='all',**combine([dict(block='a',**summarize([{'candidate_lengths_strip_px':[70.]}]))]))
    result=compare_targets({'distributions':[d]},69,71)
    assert len(result)==1 and result[0]['probability_given_detected']==1
    with pytest.raises(ValueError):compare_targets({'distributions':[d]},69,71,context='unknown')
