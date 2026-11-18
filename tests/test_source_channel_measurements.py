from __future__ import annotations

import numpy as np
import pytest

from backend.vision.review_coordinates import source_channel_length_ratios,source_channel_measurements


def test_known_channel_width_provides_axial_units_without_depth():
    rows=source_channel_measurements([[10.,70.]],np.eye(3),(21,100),known_width_um=50.)
    assert rows[0]['length_width_ratio']==3.
    assert rows[0]['axial_length_um']==150.
    assert rows[0]['equivalent_sphere_diameter_um'] is None
    assert rows[0]['axial_length_bounds_um'] is None


def test_source_coordinates_define_both_scale_and_localization_budget():
    transform=np.diag([2.,.5,1.])
    rows=source_channel_measurements([[20.,140.]],transform,(11,200),known_width_um=50.,
        endpoint_bound_px=1.,wall_bound_px=.5,width_bound_um=.2,depth_um=50.)
    item=rows[0]
    assert item['source_length_px']==pytest.approx(60.)
    assert item['source_wall_span_px']==pytest.approx(20.)
    assert item['axial_length_bounds_um']==pytest.approx([58/21*49.8,62/19*50.2])
    assert item['equivalent_sphere_diameter_um']>50.
    assert source_channel_length_ratios([[20.,140.]],transform,(11,200))==[3.]


@pytest.mark.parametrize('kwargs',[
    dict(known_width_um=0.),dict(known_width_um=True),dict(known_width_um=50.,depth_um=-1.),
    dict(known_width_um=50.,endpoint_bound_px=1.),
    dict(known_width_um=50.,endpoint_bound_px=1.,wall_bound_px=10.),
    dict(known_width_um=50.,width_bound_um=50.),
])
def test_invalid_scale_and_incomplete_bounds_are_rejected(kwargs):
    with pytest.raises(ValueError):
        source_channel_measurements([[10.,70.]],np.eye(3),(21,100),**kwargs)
