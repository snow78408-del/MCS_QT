from __future__ import annotations

import cv2
import numpy as np
import pytest

from backend.vision.review_coordinates import bounded_channel_view, transport_axial_interval


def walls():
    return [dict(x1=.1, y1=.3, x2=.9, y2=.3), dict(x1=.1, y1=.7, x2=.9, y2=.7)]


def test_observation_band_excludes_exterior_and_inset_is_not_a_scale():
    raw = np.full((100, 200), 250, np.uint8)
    raw[31:70] = 40
    view, transform, quad = bounded_channel_view(raw, walls(), inset_px=3)
    assert view.max() == 40
    assert view.shape == (34, 160)
    np.testing.assert_allclose(quad[:, 1], [33, 33, 67, 67])
    np.testing.assert_allclose(cv2.perspectiveTransform(quad[None], transform)[0],
                               [[0, 0], [159, 0], [159, 33], [0, 33]], atol=1e-5)


def test_reversed_wall_endpoints_do_not_reverse_the_image_or_flow():
    raw = np.tile(np.arange(200, dtype=np.uint8), (100, 1))
    reverse = [dict(x1=w['x2'], y1=w['y2'], x2=w['x1'], y2=w['y1']) for w in walls()]
    view, _, _ = bounded_channel_view(raw, reverse)
    assert view[10, 0] < view[10, -1]


@pytest.mark.parametrize('inset', [-1, float('nan'), 20])
def test_invalid_or_empty_interior_is_rejected(inset):
    with pytest.raises(ValueError):
        bounded_channel_view(np.zeros((100, 200), np.uint8), walls(), inset_px=inset)


def test_crossing_walls_are_rejected():
    crossing = [dict(x1=.1, y1=.3, x2=.9, y2=.8), dict(x1=.1, y1=.7, x2=.9, y2=.2)]
    with pytest.raises(ValueError, match='crossing'):
        bounded_channel_view(np.zeros((100, 200), np.uint8), crossing)


def test_transport_preserves_label_lines_without_inventing_y_and_sets_flow_head():
    old = np.array([[1, .2, -5], [0, 2, 3], [0, 0, 1]], float)
    row = transport_axial_interval([20, 80], old, np.eye(3), (21, 120), flow_sign=-1)
    assert row['interval_at_midline_px'] == [23, 83]
    np.testing.assert_allclose(row['endpoint_x_ranges_px'], [[21, 25], [81, 85]])
    assert row['length_range_px'] == [60, 60]
    assert row['leading_endpoint_at_midline_px'] == 23
    assert row['trailing_endpoint_at_midline_px'] == 83
    assert not row['transverse_position_recorded']
    assert not row['physical_scale_qualified']


def test_transport_reports_clipping_instead_of_silently_trimming_length():
    row = transport_axial_interval([-5, 80], np.eye(3), np.eye(3), (20, 70), flow_sign=1)
    assert not row['fully_inside_view']
    assert row['interval_at_midline_px'] == [-5, 80]
    assert row['leading_endpoint_at_midline_px'] == 80


def test_projective_transport_agrees_with_original_annotation_at_all_rows():
    old = np.array([[.9, .1, 7], [.1, 1.2, 5], [.0002, -.0001, 1]])
    new = np.array([[1.1, -.05, -8], [0, .8, -4], [0, .0001, 1]])
    row = transport_axial_interval([30, 90], old, new, (24, 150), flow_sign=-1)
    relation = old @ np.linalg.inv(new)
    for u, limits in zip([30, 90], row['endpoint_x_ranges_px']):
        for y in [0, 23]:
            x = (u*(relation[2, 1]*y+relation[2, 2])-relation[0, 1]*y-relation[0, 2])/(relation[0, 0]-u*relation[2, 0])
            projected = relation @ [x, y, 1]
            assert projected[0]/projected[2] == pytest.approx(u)
            assert limits[0]-1e-9 <= x <= limits[1]+1e-9


@pytest.mark.parametrize('matrix,sign', [(np.zeros((3, 3)), -1), (np.eye(3), 0), (np.eye(3), True)])
def test_transport_requires_valid_transforms_and_explicit_direction(matrix, sign):
    with pytest.raises(ValueError):
        transport_axial_interval([20, 80], matrix, np.eye(3), (20, 100), flow_sign=sign)
