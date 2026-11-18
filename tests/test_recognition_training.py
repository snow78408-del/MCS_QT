from __future__ import annotations

import numpy as np
import pytest

from tools.train_recognition_reviewers import (
    cnn_targets, review_regions, training_crops, truncated_review_examples, fit_review_heads,
)
from backend.vision.model_review import ENDPOINT_CONTEXT_LAYOUT, dino_candidate_features


def case():
    return dict(view=np.tile(np.arange(200, dtype=np.uint8), (30, 1)), references=[[40., 100.]])


def test_training_cut_retains_body_occupancy_at_actual_image_boundary():
    record = case()
    labels, weights = cnn_targets(record)
    start, stop = next(pair for pair in training_crops(record) if pair[0] > 40)
    assert labels[start] == 1 and weights[start] > 0
    np.testing.assert_array_equal(record['view'][:, start:stop][:, 0], record['view'][:, start])
    assert all(stop-start >= 32 for start, stop in training_crops(record))


def test_cnn_supervision_preserves_subpixel_occupancy_at_both_outer_ends():
    record = case()
    record['references'] = [[40.2, 100.3]]
    labels, _ = cnn_targets(record)
    assert labels[40] == pytest.approx(.3)
    assert labels[100] == pytest.approx(.8)
    assert labels.sum() == pytest.approx(60.1)


def test_extent_training_covers_both_small_and_large_boxes_with_same_phase():
    regions = review_regions(case())
    short = [r for r in regions if r['kind'] == 'incomplete_extent']
    large = [r for r in regions if r['kind'] == 'excessive_extent']
    assert short and large
    assert all(r['phase'] == 1 and r['extent'] == 0 for r in short+large)
    assert all(r['interval'][1]-r['interval'][0] < 60 for r in short)
    assert all(r['interval'][1]-r['interval'][0] > 60 for r in large)


def test_complete_object_absence_is_not_a_carrier_phase_annotation():
    record = case()
    record['negative_ranges'] = [[115., 190.]]
    _, weight = cnn_targets(record)
    assert not weight[130:180].any()
    assert not any(r['kind'] == 'reviewed_negative' for r in review_regions(record))
    record['negative_ranges_reviewed'] = True
    _, weight = cnn_targets(record)
    assert weight[130:180].all()
    assert any(r['kind'] == 'reviewed_negative' for r in review_regions(record))


def test_reviewed_noncomplete_region_trains_extent_without_inventing_phase():
    record = case()
    record.update(noncomplete_ranges=[[115., 190.]], annotation_exhaustive=True)
    extra = [r for r in review_regions(record) if r['kind'] == 'reviewed_noncomplete']
    assert extra and all(r['phase'] == -1 and r['extent'] == 0 for r in extra)
    x = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    regions = [dict(phase=1, extent=1), dict(phase=0, extent=0),
               dict(phase=-1, extent=0), dict(phase=-1, extent=0)]
    first, _ = fit_review_heads(x, regions)
    changed = x.copy(); changed[2:] *= 100
    second, _ = fit_review_heads(changed, regions)
    np.testing.assert_allclose(first[0].coef_, second[0].coef_)
    np.testing.assert_allclose(first[0].intercept_, second[0].intercept_)


def test_dino_truncated_examples_use_real_pixels_and_never_positive_extent():
    record = case()
    examples = list(truncated_review_examples(record))
    assert {r['kind'] for _, r in examples} == {'cut_left_endcap', 'cut_right_endcap'}
    for view, region in examples:
        assert np.shares_memory(view, record['view'])
        assert region['phase'] == 1 and region['extent'] == 0
        left, right = region['interval']
        assert 0 < left < right < view.shape[1]


def test_fine_resolution_review_retains_endpoint_shifts_hidden_in_global_embedding():
    image = np.random.default_rng(12).integers(10, 180, (30, 200), dtype=np.uint8)
    # Deliberately identical global embeddings isolate the added raw evidence.
    encoded = np.ones((4, 8))
    features = dino_candidate_features(encoded, 2, ENDPOINT_CONTEXT_LAYOUT,
                                       gray=image, intervals=[[40., 100.], [44., 100.]])
    np.testing.assert_allclose(features[0, :16], features[1, :16])
    assert not np.allclose(features[0, 16:], features[1, 16:])
    np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1.)
    with pytest.raises(ValueError, match='Same-image'):
        dino_candidate_features(encoded, 2, ENDPOINT_CONTEXT_LAYOUT)


def test_approximate_endpoint_uncertainty_is_withheld_from_occupancy_supervision():
    record = dict(case(), endpoint_uncertainty_px=6., annotation_source='assistant approximation')
    _, weights = cnn_targets(record)
    assert not weights[34:47].any()
    assert not weights[94:107].any()
    assert weights[60] == .25


def test_uncertain_references_supply_phase_without_fabricating_precise_extent_labels():
    record = dict(case(), endpoint_uncertainty_px=8.)
    regions = review_regions(record)
    nominal = [r for r in regions if r['kind'] in ('complete_reference', 'annotation_jitter')]
    assert nominal and all(r['extent'] == -1 and r['phase'] == 1 for r in nominal)
    slight = [r for r in regions if r['kind'] == 'incomplete_extent'
        and max(abs(r['interval'][0]-40.), abs(r['interval'][1]-100.)) <= 8.]
    assert slight and all(r['extent'] == -1 for r in slight)
    assert any(r['extent'] == 0 for r in regions)


@pytest.mark.parametrize('label,weight', [(-1, 1.), (0, 0.)])
def test_unknown_extent_examples_do_not_change_the_extent_head(label, weight):
    features = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    regions = [dict(phase=1, extent=1), dict(phase=0, extent=0),
        dict(phase=1, extent=label, extent_weight=weight),
        dict(phase=0, extent=label, extent_weight=weight)]
    first, _ = fit_review_heads(features, regions)
    changed = features.copy()
    changed[2:] *= 100
    second, _ = fit_review_heads(changed, regions)
    np.testing.assert_allclose(first[1].coef_, second[1].coef_)
    np.testing.assert_allclose(first[1].intercept_, second[1].intercept_)
