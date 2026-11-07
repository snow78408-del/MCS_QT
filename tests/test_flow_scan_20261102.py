import pytest
from backend.pump_hardware.invariants import q1_is_at_least_twice_q2
from tools.run_q2_lab_capture import BLOCKS, target_reserve


@pytest.mark.parametrize('q1,q2,allowed',[(40,20,True),(39.999,20,False),(50,20,True),(40,20.001,False),(float('nan'),20,False),(40,0,False)])
def test_user_confirmed_ratio_boundary(q1,q2,allowed):
    assert q1_is_at_least_twice_q2(q1,q2) is allowed


def test_exact_requested_first_group_and_remaining_reserve():
    stages=BLOCKS['flow_scan_40_50_q2_20_20261102']
    assert [(s['q1_ul_min'],s['q2_ul_min'],s['duration_s']) for s in stages]==[(40,20,300),(50,20,300)]
    assert target_reserve([40.5*5,20.5*5],900,(40,20),(50,20))
    assert not target_reserve([850,0],900,(40,20),(50,20))
