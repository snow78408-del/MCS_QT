import gzip
import json
import sys

import cv2
import numpy as np

from tools import merge_optical_replays as tool


def test_final_merge_retains_diagnostic_exclusion_and_all_source_entries(tmp_path,monkeypatch):
    base=tmp_path/'base'
    overlay=tmp_path/'overlay'
    base.mkdir()
    overlay.mkdir()
    rows=[]
    stages=[]
    for index,diagnostic in enumerate((True,False)):
        source=tmp_path/f'frame{index}.png'
        cv2.imwrite(str(source),np.full((20,30),index,np.uint8))
        rows.append(dict(stage_id=str(index),source=str(source),source_sha256=tool.sha(source),
            status='reviewed_optical_candidates',source_disposition=[],flow=[50.,20.],
            session='capture',session_offset_s=20.*index,length_ratios=[2.],offline_node_candidate=True))
        stages.append(dict(uid=str(index),date='20261113',diagnostic_phase=diagnostic,exclusion=None))
    frame_file=overlay/'frames.ndjson.gz'
    with gzip.open(frame_file,'wt',encoding='utf-8') as stream:
        stream.write(''.join(json.dumps(r)+'\n' for r in rows))
    item=dict(day='20261113',phases=2,counts=dict(inventoried_samples=2),
        frames_source=str(frame_file),frames_sha256=tool.sha(frame_file),model_sources={})
    payload=dict(days=[item],all_profiled_phases_processed=True)
    for directory in (base,overlay):
        (directory/'completion.json').write_text(json.dumps(payload),encoding='utf-8')
    manifest=tmp_path/'stages.json'
    manifest.write_text(json.dumps(stages),encoding='utf-8')
    output=tmp_path/'final'
    monkeypatch.setattr(sys,'argv',['merge','--base',str(base),'--overlay',str(overlay),
        '--stages',str(manifest),'--output',str(output)])
    tool.main()
    result=tool.read(output/'completion.json')
    assert result['inventoried_frame_entries']==2
    assert result['all_original_frames_processed'] is False
    with gzip.open(result['days'][0]['frames_source'],'rt',encoding='utf-8') as stream:
        diagnostic,normal=[json.loads(line) for line in stream]
    assert 'diagnostic_phase_not_for_model_fit' in diagnostic['source_disposition']
    assert not diagnostic['offline_node_candidate']
    assert normal['offline_node_candidate']
    assert tool.read(output/'20261113/envelope.json')['envelope']['unique_source_frames']==1
