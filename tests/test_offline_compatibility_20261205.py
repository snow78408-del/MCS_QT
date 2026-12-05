from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.campaign.decoupled_controller import (
    DecoupledQualityMPCController, diameter_um_to_log_ratio, log_ratio_to_diameter_um,
)
from backend.campaign.live_gateway import (
    ChronologicalFrameStream, MockTSPumpPlant, ReplayFrameBenchGateway, plug_lengths_to_conditional_diameters_um,
)
from backend.campaign.models import FlowPair
from backend.pid_control.model_library.decoupled_quality_mpc import (
    ChannelGeometry, _evaluate_donor_shape_scale_invariant, physics_trend_belief, select_decoupled_target_index,
)
from backend.pid_control.model_library.local_transition_goal import TransitionReference
from backend.pid_control.model_library.steady_goal_transfer import HistoricalShape
from backend.pid_control.model_library.steady_specialization import SteadyNode
from backend.vision.rectified_measurement import precheck_wall_centering
from backend.vision.recognition_preprocess import model_view
from backend.vision.yolo_recognition import axial_yolo_input
from tools import benchmark_library_size_curve as library
from tools.run_chapter3_live_arm import OFFLINE_ONLY_ARM, validate_arm_identity


def scene(span: int, dy: int = -4, artifact: str = '') -> tuple[list[np.ndarray], list[dict]]:
    height, width = 160, 320
    top, bottom = 25, 25 + span
    walls = [dict(x1=.05, x2=.95, y1=level / height, y2=level / height) for level in (top, bottom)]
    images = []
    for index in range(7):
        image = np.full((height, width), 135, np.uint8)
        image[top + dy, :] = 241 if artifact == 'reflection' else 22
        image[bottom + dy + (5 if artifact == 'unequal' else 0), :] = 24
        image[top + dy:bottom + dy + 1, 24 * index:24 * index + 24] = 155
        images.append(image)
    return images, walls


@pytest.mark.parametrize('span', [14, 31, 86, 106])
def test_wall_precheck_blocks_rigid_offset_and_auto_center_requires_permission(span):
    images, walls = scene(span)
    warning = precheck_wall_centering(images, walls, expected_span_px_range=(span - 1, span + 1))
    assert warning['status'] == 'geometry_offset_unresolved' and warning['effective_walls'] == walls
    assert warning['dy_px'] == pytest.approx(-4, abs=.25)
    assert warning['dy_fraction'] == pytest.approx(-4 / span, abs=.01)
    assert not warning['feedback_allowed']
    assert not precheck_wall_centering(images[:1], walls, auto_center=True)['feedback_allowed']
    assert not precheck_wall_centering(images, walls, auto_center=True, max_auto_shift_px=3)['feedback_allowed']
    corrected = precheck_wall_centering(images, walls, auto_center=True)
    assert corrected['status'] == 'auto_centered' and corrected['original_walls'] == walls
    assert corrected['effective_walls'][0]['y1'] == pytest.approx((25 - 4) / 160)
    assert walls[0]['y1'] == 25 / 160


@pytest.mark.parametrize('artifact', ['reflection', 'unequal'])
def test_wall_artifact_does_not_move_wall(artifact):
    images, walls = scene(36, artifact=artifact)
    result = precheck_wall_centering(images, walls, auto_center=True)
    assert not result['feedback_allowed'] and result['effective_walls'] == walls


def test_centered_preserved_and_geometry_loss_never_calls_analyzer(tmp_path):
    images, walls = scene(31, dy=0)
    diagnostic = precheck_wall_centering(images, walls, auto_center=True)
    assert diagnostic['status'] == 'centered' and diagnostic['effective_walls'] == walls
    images, walls = scene(31)
    (tmp_path / 'registered_geometry.json').write_text(json.dumps(dict(walls=walls)))
    for index, image in enumerate(images):
        assert cv2.imwrite(str(tmp_path / f'f{index}.png'), image)
    stream = ChronologicalFrameStream(tmp_path)
    plant = MockTSPumpPlant(initial_flow=FlowPair(40., 20.))
    gateway = ReplayFrameBenchGateway(stream, plant, lambda _: pytest.fail('Blocked geometry reached inference'))
    window = gateway.observe_window()
    assert window.measurement_quality == 'geometry_offset_unresolved' and window.center_um is None
    assert not window.is_valid() and window.expected_frames == 5 and window.valid_frames == 0


@pytest.mark.parametrize('height,width', [(14, 147), (32, 375), (86, 523), (106, 611)])
def test_yolo_coordinate_round_trip_and_default(height, width):
    gray = np.random.default_rng(23).integers(0, 255, (height, width), dtype=np.uint8)
    for mode in ('percentile_1_99', 'isotropic_percentile_1_99', 'isotropic_padded_1_99'):
        image, transform = axial_yolo_input(gray, preprocess_mode=mode, return_transform=True)
        _, scale = axial_yolo_input(gray, preprocess_mode=mode)
        assert scale == transform.x_scale
        for value in (0., 5.142, (width - 1) * .77, width - 1):
            assert abs(transform.inverse_x(transform.forward_x(value)) - value) < 1e-4
        if mode == 'percentile_1_99':
            assert image.shape == (128, width, 3) and scale == 1.
        elif mode == 'isotropic_percentile_1_99':
            _, matrix = model_view(gray, dict(channel_span_px=31, row_center=False))
            assert scale == matrix[0, 0]
        else:
            assert scale == transform.y_scale and transform.y_offset > 0
            assert np.max(np.abs(image[0].astype(float) - 114.)) <= 10.


def node(chip: str, flow: tuple, value: float) -> SteadyNode:
    return SteadyNode(chip=chip, flow=flow, domain='source axial L/W', mean_ratio=value, standard_error=.01,
                      source_sha256=('7' * 64,), quality_scope='unvalidated_optical_candidate')


def test_cross_scale_donor_requires_anchor_and_supported_branch():
    nodes = [node('donor', (oil, 20.), length) for oil, length in ((30., 2.6), (45., 2.2), (65., 2.0))]
    shape = HistoricalShape(nodes)
    geometry = ChannelGeometry(100., 100.)
    matched = [(oil, 80.) for oil in (80.8, 120., 160., 260.)]
    values = _evaluate_donor_shape_scale_invariant(shape, np.array(matched), geometry=geometry)
    assert np.isfinite(values[1:]).all() and np.isnan(values[0])
    unsupported = node('held', matched[0], 2.5)
    belief = physics_trend_belief(unsupported, matched, TransitionReference([shape]), geometry=geometry)
    assert len(belief.means) == 1
    off_branch = _evaluate_donor_shape_scale_invariant(shape, np.array([(140., 70.), (180., 70.)]), geometry=geometry)
    assert np.isnan(off_branch).all()
    surface = HistoricalShape([*nodes, node('donor', (38., 28.), 2.1)])
    assert np.isnan(_evaluate_donor_shape_scale_invariant(surface, np.array([(80., 60.), (100., 60.)]),
                                                        geometry=geometry)).all()


@pytest.mark.parametrize('factor', [.8, 1., 1.42])
def test_conditional_meter_round_trip_rectangular(factor):
    diameter, = plug_lengths_to_conditional_diameters_um([(25., 75.)], 31., 80., channel_height_um=50.,
                                                         volume_correction_factor=factor)
    ratio = diameter_um_to_log_ratio(diameter, 80., 50., factor)
    assert math.exp(ratio) == pytest.approx(50 / 31)
    assert log_ratio_to_diameter_um(ratio, 80., 50., factor) == pytest.approx(diameter)


def test_missing_measured_anchor_unknown_quality_and_arm_identity():
    controller = DecoupledQualityMPCController(grid_flows=[FlowPair(40., 20.), FlowPair(50., 20.)])
    with pytest.raises(ValueError, match='measured baseline_um'):
        controller.reset({'protocol': {'target_diameter_um': 77.}})
    assert (controller._quality == .5).all() and controller._quality_source == 'neutral_unknown'
    with pytest.raises(ValueError, match='positive'):
        diameter_um_to_log_ratio(77., volume_correction_factor=float('nan'))
    with pytest.raises(ValueError, match='contradicts'):
        validate_arm_identity('pi', Path('run_adaptive_mpc'))
    with pytest.raises(ValueError, match='Conflicting'):
        validate_arm_identity('adaptive_mpc', Path('run_adaptive_mpc'), controller_name='pi')
    with pytest.raises(ValueError, match='offline'):
        validate_arm_identity(OFFLINE_ONLY_ARM, Path(OFFLINE_ONLY_ARM))


def test_readback_gap_zero_probability_and_uncollected_denominator():
    plant = MockTSPumpPlant(initial_flow=FlowPair(40., 20.), readback_bias_q1=-20.)
    tx = plant.apply_flow(FlowPair(40., 20.), kind='nominal_step')
    assert not tx.ok and plant.stopped
    grid = ((40., 20.), (50., 20.))
    belief = physics_trend_belief(node('test', grid[0], 2.0), grid)
    selected, _ = select_decoupled_target_index(belief, (100., 101.), [1], [.5, .5], grid, 0, max_step_ul_min=22.)
    assert selected is None
    case = library.replay({'chip': 'test', 'attempts': []}, library.TARGET_FLOWS[0],
                          TransitionReference(()), np.full(len(library.COMMON_GRID), .5))
    assert not case['hit'] and case['target_state'] == case['baseline_state'] == 'archive_missing'
