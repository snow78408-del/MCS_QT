import numpy as np
from tools.scan_post_pump_history import kind


def test_joint_changes_not_mislabeled_as_isolated_q2():
    assert kind(np.array([70.,20.]),np.array([60.,25.]))=='joint'
    assert kind(np.array([70.,20.]),np.array([60.,20.]))=='q1_only'
    assert kind(np.array([70.,20.]),np.array([70.,25.]))=='q2_only'
    assert kind(np.array([70.,20.]),np.array([70.,20.]))=='sham'
