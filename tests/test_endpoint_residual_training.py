from __future__ import annotations

import json

import numpy as np

from backend.vision.recognition_preprocess import training_case
from test_reference_endpoints import checkpoint
from tools import fit_endpoint_residual as trainer


def test_residual_fitting_uses_transported_training_coordinates(tmp_path, monkeypatch):
    settings = dict(channel_span_px=31, row_center=True)
    endpoint = checkpoint(tmp_path/'parent.npz', metadata=dict(input_preprocessing=settings))
    bundle = tmp_path/'parent.json'
    bundle.write_text(json.dumps(dict(input_preprocessing=settings, components=dict(
        endpoint_model=dict(path=str(endpoint), sha256=trainer.sha(endpoint))))), encoding='utf-8')
    rows = []
    for index in range(6):
        source = tmp_path/f'source{index}.npy'
        np.save(source, np.full((50, 200), 30+index, np.uint8))
        rows.append(dict(source=str(source), source_sha256=trainer.sha(source), references=[[25.,85.]],
            walls=[dict(x1=.1,x2=.9,y1=y,y2=y) for y in (.2,.6)],input_preprocessing=settings,
            endpoint_uncertainty_px=6. if index == 5 else 0.))
    manifest = tmp_path/'references.json'
    manifest.write_text(json.dumps(rows), encoding='utf-8')
    observed = []

    def samples(view, references, side):
        observed.append((view.shape, references))
        return np.zeros((2,204)), np.zeros(2)

    monkeypatch.setattr(trainer, 'samples', samples)
    result = trainer.fit(manifest, bundle, tmp_path/'fitted')
    assert result['withheld_uncertain_originals'] == [rows[-1]['source_sha256']]
    assert len(observed) == 10
    expected = training_case(rows[0])
    assert expected['references'][0][0] != rows[0]['references'][0][0]
    for shape, references in observed:
        assert shape == expected['view'].shape
        np.testing.assert_allclose(references, expected['references'])
