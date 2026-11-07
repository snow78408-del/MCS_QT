from copy import deepcopy
import json

import cv2
import numpy as np
import pytest

from tools import analyze_q1_design as analysis


def test_missing_candidates_are_not_zero_and_target_needs_ten_tail_bins():
    rows = [dict(raw_available=True, frame_median_strip_px=None,
                 physical_state='unreviewed', detection_state='no_complete_candidate') for _ in range(1500)]
    result = analysis.stage_statistics(rows)
    assert result['raw_cells'] == 1500 and result['detected_cells'] == 0
    assert result['windows']['tail']['center_px'] is None
    for row in rows[900:1400]:
        row['frame_median_strip_px'] = 60.
    assert analysis.stage_statistics(rows)['windows']['tail']['center_px'] == 60.
    for row in rows[1350:1400]:
        row['frame_median_strip_px'] = None
    assert analysis.stage_statistics(rows)['windows']['tail']['center_px'] is None


def test_q1_direction_is_used_when_q2_does_not_change():
    assert analysis.response('X20_up', [70., 60.])['direction_aligned_delta_px'] == -10.
    assert analysis.response('X20_down', [60., 70.])['direction_aligned_delta_px'] == -10.
    assert analysis.response('C0', [60., 61.])['slope_px_per_ul_min'] is None
    assert analysis.response('X20_up', [None, 60.])['raw_delta_px'] is None


def test_freeze_initial_review_has_no_false_target_or_validation_acceptance(tmp_path, monkeypatch):
    for name, relative in analysis.SESSIONS.items():
        p = tmp_path / relative
        (p / 'frames').mkdir(parents=True)
        stages, records = [], []
        for index, (q1, q2) in enumerate(analysis.Q1_DESIGN_ROUNDS[name]):
            start = 10. + index * 310
            stages.append(dict(label=f'{name}_{index+1}',q1_ul_min=q1,q2_ul_min=q2,
                planned_duration_s=300.,observation_started_monotonic=start,
                observation_finished_monotonic=start+300.))
            image = f'frames/{index}.png'
            cv2.imwrite(str(p / image), np.ones((8,10),np.uint8))
            records.append(dict(host_monotonic_s=start+.01,hardware_frame_id=index+1,
                                image=image,raw_shape=[8,10]))
        summary = dict(plan=name,result_layers=dict(run_completed=True),stop=dict(verified=True),
                       segments=stages,frame_facts=dict(saved=2,hardware_gaps=0))
        (p / 'session_summary.json').write_text(json.dumps(summary))
        (p / 'registered_geometry.json').write_text(json.dumps(dict(walls=[{},{}])))
        (p / 'frame_manifest.ndjson').write_text(''.join(json.dumps(r)+'\n' for r in records))
        (tmp_path / f'{relative}_plan.json').write_text(json.dumps(dict(apparatus=dict(chip_id='test'))))
        invalid = deepcopy(summary)
        invalid['segments'][0]['q1_ul_min'] += 1
        with pytest.raises(ValueError,match='mismatch'):
            analysis.validate_capture(invalid,name)
    monkeypatch.setattr(analysis,'measure_image',lambda *args:[])
    output = tmp_path / 'review'
    analysis.run(tmp_path,output)
    result = json.loads((output/'initial_review.json').read_text())
    assert result['target_band_px'] is None
    assert not result['measurement_accepted'] and not result['prediction_freeze_complete']
    assert len(result['stages']) == 12
    with pytest.raises(ValueError,match='overwrite'):
        analysis.run(tmp_path,output)
