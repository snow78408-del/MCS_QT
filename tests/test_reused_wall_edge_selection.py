"""Known geometry must be rechecked against supported walls, not longest liquid edges."""
from __future__ import annotations

import numpy as np
import pytest

from backend.vision.rectified_measurement import verify_reused_walls


def frame(*, offset=60, width=36, tilt=0.):
    image = np.full((180, 600), 40., np.float32)
    for x in range(70, 540):
        top = round(offset + tilt*x)
        image[top:top+width, x] += 5.
    # This bright interior ridge spans more of the full image than either wall.
    image[72:75, :] += 35.
    image += np.random.default_rng(7).normal(0, .25, image.shape)
    return np.uint8(np.clip(image, 0, 255))


def walls():
    return [dict(x1=70/600, x2=540/600, y1=y/180, y2=y/180) for y in (60, 96)]


def test_faint_reviewed_walls_survive_a_stronger_longer_interior_ridge():
    result = verify_reused_walls(frame(), walls(), frame_id=23)
    assert result['consistent']
    assert result['verified_frame_id'] == 23
    assert result['current_frame_separation_px'] == pytest.approx(36, abs=1.5)
    assert result['full_frame_estimate']['supported_segments'] >= 4


@pytest.mark.parametrize('change', [dict(offset=110), dict(width=60), dict(tilt=.12)])
def test_faint_wall_recovery_does_not_accept_changed_geometry(change):
    result = verify_reused_walls(frame(**change), walls(), frame_id=24)
    assert not result['consistent']
    assert result['status'] in {'mismatch', 'unverifiable'}


def test_an_interior_ridge_alone_cannot_substitute_for_two_walls():
    image = np.full((180, 600), 40, np.uint8)
    image[72:75] = 75
    assert not verify_reused_walls(image, walls(), frame_id=25)['consistent']
