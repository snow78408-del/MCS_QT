from __future__ import annotations

import numpy as np
import pytest

from backend.vision.archived_geometry import locate_archived_pair
from tools.remeasure_chip_corpus import recorded_flow_at


def test_phase_label_does_not_override_acknowledged_changed_flow():
    history=[dict(at_s=100.,flow=[50.,20.]),dict(at_s=145.2,flow=[56.,20.])]
    assert recorded_flow_at(history,99.9) is None
    assert recorded_flow_at(history,145.1) == [50.,20.]
    assert recorded_flow_at(history,145.2) == [56.,20.]
    assert recorded_flow_at(history,180.) == [56.,20.]


def test_input_history_cannot_run_backwards_or_invent_flow():
    with pytest.raises(ValueError,match='Ordered'):
        recorded_flow_at([dict(at_s=2.,flow=[50.,20.]),dict(at_s=1.,flow=[60.,20.])],3.)
    with pytest.raises(ValueError,match='Ordered'):
        recorded_flow_at([dict(at_s=1.,flow=[0.,20.])],3.)


def test_archived_wall_fit_follows_a_real_displacement_and_rejects_blank_image():
    image=np.full((120,720),140,np.uint8)
    image[44:47]=30
    image[72:75]=30
    priors=[dict(slope=0.,intercept=40.),dict(slope=0.,intercept=68.)]
    walls, info=locate_archived_pair(image,priors)
    assert info['valid'] and walls is not None
    assert 26<=info['dark_wall_separation_px']<=30
    assert not info['physical_inner_walls_independently_validated']
    walls, info=locate_archived_pair(np.full_like(image,140),priors)
    assert walls is None and not info['valid']
