from functools import partial
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tools import audit_q1_endpoints as audit


def test_changed_freeze_is_rejected(tmp_path):
    (tmp_path/'initial_review.json').write_text('{}')
    (tmp_path/'seal.json').write_text(json.dumps({'initial_review.json':'incorrect'}))
    with pytest.raises(ValueError,match='changed'):
        audit.frozen_input(tmp_path)


def test_replay_only_changes_endpoint_fraction_and_restores_symbol(tmp_path,monkeypatch):
    import backend.vision.detector as detector
    original = detector.calibrated_phase_intervals
    directory = tmp_path/'capture'
    directory.mkdir()
    cv2.imwrite(str(directory/'raw.png'),np.ones((8,10),np.uint8))
    geometry = directory/'registered_geometry.json'
    geometry.write_text(json.dumps({'walls':[{},{}]}))
    manifest = directory/'frame_manifest.ndjson'
    manifest.write_text(json.dumps({'image':'raw.png','host_monotonic_s':123.456})+'\n')
    contract = {'captures':[dict(round='C0',directory=str(directory),
        geometry_sha256=audit.sha256(geometry),manifest_sha256=audit.sha256(manifest))]}
    rows=[]
    for stage in (1,2):
        for slot in range(1500):
            rows.append(dict(block='C0',stage=stage,slot=slot,raw_available=slot==0,
                image='raw.png' if slot==0 else None,image_sha256=audit.sha256(directory/'raw.png'),
                frame_median_strip_px=9. if slot==0 else None,
                candidate_lengths_strip_px=[9.] if slot==0 else [],
                physical_state='unreviewed',detection_state='missing_raw'))
    monkeypatch.setattr(audit,'frozen_input',lambda _: (contract,rows))
    monkeypatch.setattr(audit,'make_pipeline',lambda:SimpleNamespace())
    calls=[]
    def measure(pipeline,image,walls,stamp):
        function = detector.calibrated_phase_intervals
        assert isinstance(function,partial) and function.func is original
        calls.append((function.keywords,stamp))
        return [7.]
    monkeypatch.setattr(audit,'measure_image',measure)
    (tmp_path/'seal.json').write_text('{}')
    out=tmp_path/'variant'
    audit.replay(tmp_path,out,.04)
    assert detector.calibrated_phase_intervals is original
    assert calls==[({'endpoint_support_fraction':.04},123.456)]*2
    result=json.loads((out/'results.json').read_text())
    assert result['carrier_support_fraction']==.02
    assert result['stages'][0]['windows']['tail']['center_px'] is None
    assert not result['measurement_accepted']
    with pytest.raises(ValueError,match='overwrite'):
        audit.replay(tmp_path,out,.04)
