from __future__ import annotations

import numpy as np
import pytest

from tools.endpoint_fusion_lab import reference_envelopes, evaluate, fuse, blocked_selection, supported_addition


def test_repeat_ranges_do_not_treat_one_click_as_truth():
    ref=reference_envelopes([[20,60]],[[24,66]])
    assert evaluate(ref,[[22,63]])['excess']==[0,0]
    assert evaluate(ref,[[18,68]])['excess']==[2,2]
    assert evaluate(ref,[])['loss']>evaluate(ref,[[18,68]])['loss']


def test_disputed_repeat_is_not_a_negative_and_empty_predictions_are_penalized():
    ref=reference_envelopes([[20,60],[90,130]],[[22,62]])
    result=evaluate(ref,[[22,62],[92,128]])
    assert result['disputed_candidates']==1
    assert result['extra']==0
    assert evaluate(ref,[[160,190]])['extra']==1
    assert evaluate(ref,[])['missing']==1


def test_split_merge_never_becomes_unique_consensus():
    ref=reference_envelopes([[20,120]],[[20,60],[80,120]])
    assert ref['envelopes']==[]
    assert len(ref['disputed'])==3


def test_fusion_retains_ambiguous_rules_and_labels_additions():
    gray=np.zeros((31,400),np.uint8)
    rules=[(50,100),(150,200)]
    result=fuse(gray,rules,[(52,98),(148,202),(270,310)])
    assert result['average']==[[51,99],[149,201]]
    assert result['provisional_additions']==[[270,310]]
    assert len(result['bounded'])==2
    assert len(result['union_proposals'])==3
    assert fuse(gray,rules,[(45,205)])['average']==[[50,100],[150,200]]


def test_blocked_selection_cannot_select_using_heldout_labels():
    def score(loss):
        return dict(loss=loss,matches=1,missing=0,extra=0,disputed_candidates=0,excess=[loss],absolute=[loss])
    rows=[dict(id='a',block='A',scores=dict(rule=score(0),cnn=score(9))),
          dict(id='b',block='B',scores=dict(rule=score(9),cnn=score(0)))]
    result=blocked_selection(rows,['rule','cnn'])
    assert result['folds'][0]['chosen']=='cnn'
    assert result['folds'][1]['chosen']=='rule'
    assert result['summary']['loss']==9
    assert all(r['heldout_block'] not in r['training_blocks'] for r in result['folds'])
    with pytest.raises(ValueError):
        blocked_selection(rows[:1],['rule','cnn'])


def test_supplement_requires_carrier_and_rejects_blank_thread_and_edges():
    signal=np.full(400,-12.)
    signal[80:140]=12
    image=np.full((32,400),80.)
    image[2:8]-=signal/2
    image[24:30]+=signal/2
    assert supported_addition(image,[80,140])
    assert not supported_addition(np.full((32,400),80.),[80,140])
    assert not supported_addition(image,[1,60])
    filament=image.copy()
    filament[11:20]+=25
    assert not supported_addition(filament,[80,140])
