from __future__ import annotations

import numpy as np
import pytest

from tools.audit_droplet_failure_modes import outline_trace, variants


def bodies(length: int = 65, contrast: float = 25.) -> np.ndarray:
    image = np.full((32, 480), 70., dtype=np.float32)
    for start in (45, 195, 345):
        image[24:30, start:start+length] -= contrast
    return image


def test_gain_can_recover_a_clean_low_exposure_signal():
    result = variants(bodies(contrast=1.))
    assert result['native']['candidates'] == []
    assert 'profile_span_below_8' in result['native']['global_reasons']
    assert len(result['gain_8']['candidates']) == 3


def test_gain_does_not_improve_actual_signal_to_noise_ratio():
    image = bodies(contrast=3.)
    image += np.random.default_rng(42).normal(0, 3, image.shape).astype(np.float32)
    result = variants(image)
    assert 'profile_snr_below_12' in result['native']['global_reasons']
    assert 'profile_snr_below_12' in result['gain_8']['global_reasons']
    assert result['native']['profile_snr'] == pytest.approx(result['gain_8']['profile_snr'], rel=1e-5)


def test_bounded_bodies_are_explained_with_public_detector_equivalence():
    trace = outline_trace(bodies())
    assert len(trace['candidates']) == 3
    assert not trace['global_reasons']
    assert all(not seed['reasons'] for seed in trace['seeds'])


def test_long_body_is_attributed_to_length_gate_not_low_contrast():
    image = np.full((32, 480), 70., dtype=np.float32)
    image[24:30, 80:350] = 40.
    trace = outline_trace(image)
    assert not trace['global_reasons'] and not trace['candidates']
    assert any('longer_than_5_channel_widths' in s['reasons'] for s in trace['seeds'])


def test_edge_truncation_remains_visible_as_rejected_seed():
    image = np.full((32, 480), 70., dtype=np.float32)
    image[24:30, :85] = 40.
    trace = outline_trace(image)
    assert not trace['candidates']
    assert any('edge_margin_missing' in s['reasons'] for s in trace['seeds'])


@pytest.mark.parametrize('bad', [np.ones((3, 4, 5)), np.full((32, 480), np.nan)])
def test_invalid_input_cannot_receive_gate_attribution(bad):
    with pytest.raises(ValueError, match='finite grayscale'):
        outline_trace(bad)


def test_unsupported_crop_is_explicit():
    assert outline_trace(np.ones((12, 100)))['status'] == 'unsupported_strip'


def test_candidates_do_not_modify_the_original_or_clip_normalized_float_values():
    image = bodies()
    before = image.copy()
    result = variants(image)
    np.testing.assert_array_equal(image, before)
    assert result['gain_8']['raw_span'] > result['native']['raw_span'] * 7.9


@pytest.fixture
def frozen_inputs(tmp_path):
    import json
    import cv2
    from tools.audit_droplet_failure_modes import sha256

    session = tmp_path/'session'
    package = tmp_path/'package'
    intake = tmp_path/'intake'
    for path in (session, package/'images', intake/'review'):
        path.mkdir(parents=True)
    def write(path, value):
        path.write_text(json.dumps(value), encoding='utf-8')
    source = session/'frame.png'
    cv2.imwrite(str(source), np.full((80, 480), 70, np.uint8))
    (package/'images/frame.png').write_bytes(source.read_bytes())
    manifest = session/'frame_manifest.ndjson'
    write(manifest, dict(image='frame.png', phase='sample', host_monotonic_s=10.))
    geometry = session/'registered_geometry.json'
    write(geometry, dict(walls=[dict(x1=0., x2=1., y1=y, y2=y) for y in (.2, .6)]))
    stage_path = intake/'stages.json'
    write(stage_path, dict(stages=[]))
    write(intake/'protocol.json', dict(optical_assets=dict(corrected_stages=str(stage_path))))
    frame_path = intake/'review/frames.ndjson'
    write(frame_path, dict(image='frame.png', image_sha256=sha256(source), capture_monotonic=10.,
                           geometry_valid=False, status='phase_unresolved'))
    review = intake/'review/review.json'
    write(review, dict(frames_sha256=sha256(frame_path), source_manifest_sha256=sha256(manifest),
                       source_sha256={str(geometry):sha256(geometry)}))
    write(package/'package.json', dict(items=[dict(frame_id='example', image='images/frame.png',
        source=str(source), session=str(session), image_sha256=sha256(source), review_source=str(review),
        review_sha256=sha256(review), campaign='example-day', split='test', chip_group='example-chip',
        source_excluded=True, capture_monotonic=10., prior_hypotheses={})]))
    return package/'package.json', intake, source, tmp_path/'output'


def test_audit_preserves_excluded_test_split_and_never_creates_labels(frozen_inputs):
    import json
    from tools.audit_droplet_failure_modes import run

    package, intake, _, output = frozen_inputs
    result = run(package, intake, output)
    row = json.loads((output/'frames.json').read_text(encoding='utf-8'))[0]
    assert row['split'] == 'test' and row['source_excluded']
    assert result['labels_added'] == 0 and not result['accuracy_estimated']
    assert not row['control_authorized']
    with pytest.raises(ValueError, match='overwrite'):
        run(package, intake, output)


def test_changed_raw_source_is_rejected_before_output_creation(frozen_inputs):
    from tools.audit_droplet_failure_modes import run

    package, intake, source, output = frozen_inputs
    source.write_bytes(b'changed')
    with pytest.raises(ValueError, match='raw source changed'):
        run(package, intake, output)
    assert not output.exists()


def test_output_cannot_enter_original_session(frozen_inputs):
    from tools.audit_droplet_failure_modes import run

    package, intake, source, _ = frozen_inputs
    with pytest.raises(ValueError, match='outside frozen'):
        run(package, intake, source.parent/'unsafe')
