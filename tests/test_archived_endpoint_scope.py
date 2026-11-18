from tools.apply_archived_endpoint_scope import scoped_candidates


def test_uncertain_endpoints_are_rejected_and_complete_body_crossing_artifact_is_retained():
    original=dict(status='reviewed_optical_candidates',prediction=dict(intervals=[[10.,35.],[70.,150.],
        [180.,270.],[210.,280.]]),length_ratios=[.75,2.,2.2,1.9])
    result=scoped_candidates(original,[[0.,40.],[205.,250.]])
    assert result['prediction']['intervals']==[[70.,150.],[180.,270.]]
    assert result['length_ratios']==[2.,2.2]
    assert len(result['prediction']['endpoint_scope_rejections'])==2
    assert len(original['prediction']['intervals'])==4


def test_empty_scoped_result_remains_unresolved():
    original=dict(status='reviewed_optical_candidates',prediction=dict(intervals=[[10.,35.]]),length_ratios=[.75])
    result=scoped_candidates(original,[[0.,40.]])
    assert result['status']=='recognition_unresolved'
    assert result['mean_length_ratio'] is None
