from __future__ import annotations

import numpy as np
import pytest

from backend.vision.unclosed_structure import unclosed_axial_ranges


def test_thin_flow_structure_continuing_to_sensor_edge_is_not_a_closed_droplet():
    image=np.full((24,520),80,np.uint8);image[10:13,300:]=40
    before=image.copy();ranges=unclosed_axial_ranges(image)
    assert ranges and ranges[0][0]<300 and ranges[0][1]>=519
    np.testing.assert_array_equal(image,before)


def test_complete_bodies_and_wall_lines_do_not_become_unclosed_ribbons():
    image=np.full((24,520),80,np.uint8)
    image[:3]=40;image[-3:]=40
    for x in [30,150,270,390]:image[7:13,x:x+70]=40
    assert unclosed_axial_ranges(image)==[]


def test_long_but_closed_body_does_not_fail_merely_for_its_length():
    image=np.full((24,520),80,np.uint8);image[10:13,80:350]=40
    assert unclosed_axial_ranges(image)==[]


def test_empty_or_flat_candidate_remains_unresolved_evidence_not_stable_no_droplets():
    assert unclosed_axial_ranges(np.full((24,520),80,np.uint8))==[]
    with pytest.raises(ValueError):unclosed_axial_ranges(np.full((24,520),np.nan))
