"""Offline endpoint sensitivity and blinded review for frozen Q1 captures."""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.capsule_profile import calibrated_phase_intervals
from tools.analyze_q1_design import stage_statistics, response
from tools.analyze_q2_v2 import ROOT, contained_path, make_pipeline, measure_image, read_json, sha256, write_json
from tools.fixed_measurement_review import PRE_SECONDS, POST_SECONDS
from tools.strip_endpoint_review import build


def frozen_input(analysis: Path) -> tuple[dict, list]:
    seal = read_json(analysis / 'seal.json')
    if not all(sha256(analysis / name) == value for name, value in seal.items()):
        raise ValueError('Frozen analysis changed')
    contract = read_json(analysis / 'data_contract.json')
    if not all(sha256(ROOT / name) == value for name, value in contract['measurement_source_hashes'].items()):
        raise ValueError('Frozen measurement source changed')
    if sha256(ROOT / 'tools/analyze_q2_v2.py') != contract['pipeline_factory_sha256']:
        raise ValueError('Frozen pipeline factory changed')
    rows = [json.loads(line) for line in (analysis / 'replay_5hz.ndjson').read_text(encoding='utf-8').splitlines()]
    return contract, rows


def prepare(analysis: Path, output: Path) -> None:
    if output.exists():
        raise ValueError('Refusing overwrite')
    contract, rows = frozen_input(analysis)
    identities = {r['round']:r for r in contract['captures']}
    cases = []
    for row in rows:
        seconds = PRE_SECONDS if row['stage'] == 1 else POST_SECONDS
        if row['slot'] not in {s * 5 for s in seconds}:
            continue
        if not row['raw_available']:
            raise ValueError('Fixed review time missing; do not substitute a clear frame')
        identity = identities[row['block']]
        directory = Path(identity['directory'])
        geometry = directory / 'registered_geometry.json'
        if sha256(geometry) != identity['geometry_sha256']:
            raise ValueError('Registered geometry changed')
        image = contained_path(directory, row['image'])
        if sha256(image) != row['image_sha256']:
            raise ValueError('Original image changed')
        cases.append(dict(id=f"{row['block']}_{row['stage']}_{row['slot']}",
            domain='today', block=row['block'], stage=row['stage'], time_s=row['elapsed_s'],
            original_role='sham' if row['block'] in ('C0','C1') else 'training',
            image=str(image), image_sha256=row['image_sha256'], walls=read_json(geometry)['walls'],
            geometry_source_sha256=sha256(geometry), geometry_usable=True, geometry_accepted=False,
            intensity_scale=1., saved_lengths=row['candidate_lengths_strip_px'], physical_label='unreviewed'))
    if len(cases) != len(identities) * (len(PRE_SECONDS) + len(POST_SECONDS)):
        raise ValueError('Incomplete fixed review grid')
    output.mkdir(parents=True)
    suite = output / 'suite.json'
    write_json(suite, dict(domain=contract['domain'], cases=cases,
                          source_contract_sha256=sha256(analysis / 'data_contract.json')))
    build(suite, output / 'blind_review')


def replay(analysis: Path, output: Path, support: float) -> None:
    if output.exists():
        raise ValueError('Refusing overwrite')
    if support not in (.02, .04):
        raise ValueError('Use only the two declared endpoint sensitivity variants')
    contract, rows = frozen_input(analysis)
    identities = {r['round']:r for r in contract['captures']}
    output.mkdir(parents=True)
    summaries = []
    cv2.setNumThreads(1)
    # Process-local offline injection; restore even on failure. Never change
    # detector source, the carrier support, geometry or saved primary results.
    variant = partial(calibrated_phase_intervals, endpoint_support_fraction=support)
    with patch('backend.vision.detector.calibrated_phase_intervals', variant), (output / 'replay.ndjson').open('x',encoding='utf-8') as stream:
        for name, identity in identities.items():
            directory = Path(identity['directory'])
            geometry = directory / 'registered_geometry.json'
            if sha256(geometry) != identity['geometry_sha256']:
                raise ValueError('Registered geometry changed')
            walls = read_json(geometry)['walls']
            for stage in (1,2):
                source = [r for r in rows if r['block']==name and r['stage']==stage]
                if [r['slot'] for r in source] != list(range(1500)):
                    raise ValueError('Incomplete or reordered frozen time grid')
                pipeline = make_pipeline()
                measured = []
                # Use the actual acquisition timestamp, not a rounded grid time.
                manifest = directory / 'frame_manifest.ndjson'
                if sha256(manifest) != identity['manifest_sha256']:
                    raise ValueError('Raw manifest changed')
                stamps = {r['image']:r['host_monotonic_s'] for r in
                          (json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines())}
                for row in source:
                    item = dict(row)
                    if row['raw_available']:
                        path = contained_path(directory, row['image'])
                        if sha256(path) != row['image_sha256']:
                            raise ValueError('Frozen image changed')
                        image = cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
                        if image is None or image.ndim != 2 or image.dtype != np.uint8:
                            raise ValueError('Invalid original image')
                        lengths = measure_image(pipeline,image,walls,stamps[row['image']])
                        item.update(candidate_lengths_strip_px=lengths,
                            frame_median_strip_px=float(np.median(lengths)) if lengths else None,
                            detection_state='complete_candidates' if lengths else 'no_complete_candidate')
                    measured.append(item)
                    stream.write(json.dumps(item,allow_nan=False)+'\n')
                summaries.append(dict(round=name,stage=stage,**stage_statistics(measured)))
                stream.flush()
                print(json.dumps(dict(round=name,stage=stage,endpoint_support=support,
                                      tail=summaries[-1]['windows']['tail'])),flush=True)
    effects = {name:response(name,[r['windows']['tail']['center_px'] for r in summaries if r['round']==name]) for name in identities}
    write_json(output / 'results.json',dict(endpoint_support_fraction=support,
        carrier_support_fraction=.02,intensity_scale=1.,stages=summaries,responses=effects,
        source_seal_sha256=sha256(analysis/'seal.json'),runner_sha256=sha256(Path(__file__)),
        measurement_accepted=False,production_parameters_changed=False))
    write_json(output / 'seal.json',{name:sha256(output/name) for name in ('replay.ndjson','results.json')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','replay'))
    parser.add_argument('--analysis',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--support',type=float,choices=(.02,.04))
    args = parser.parse_args()
    if args.command=='prepare':
        prepare(args.analysis,args.output)
    else:
        replay(args.analysis,args.output,args.support)
