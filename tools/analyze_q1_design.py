"""Freeze six completed Q1 design rounds and review candidate pixels offline."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.analyze_q2_v2 import (
    SOURCE_FILES, ROOT, bin_rows, contained_path, make_pipeline, measure_image,
    select_grid, sha256, write_json,
)
from tools.run_q2_lab_capture import Q1_DESIGN_ROUNDS

SESSIONS = dict(C0='C0_restart02', X20_up='X20_up_retry01',
                X25_down='X25_down_01', X25_up='X25_up_01',
                X20_down='X20_down_01', C1='C1_01')


def validate_capture(summary: dict, name: str) -> list[dict]:
    if not summary['result_layers']['run_completed'] or not summary['stop']['verified']:
        raise ValueError('Completed capture and verified stop required')
    stages = summary['segments']
    if len(stages) != 2:
        raise ValueError('Two stages required')
    for stage, flows in zip(stages, Q1_DESIGN_ROUNDS[name]):
        start, end = stage['observation_started_monotonic'], stage['observation_finished_monotonic']
        if (tuple(stage[k] for k in ('q1_ul_min', 'q2_ul_min')) != flows
                or stage['planned_duration_s'] != 300
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                           and math.isfinite(v) for v in (start, end))
                or start <= 0 or end - start < 300):
            raise ValueError('Flow identity or complete observation interval mismatch')
    if stages[1]['observation_started_monotonic'] < stages[0]['observation_finished_monotonic']:
        raise ValueError('Overlapping stages')
    return stages


def stage_statistics(rows: list[dict]) -> dict:
    boxes = bin_rows(rows)
    windows = {}
    for name, begin, end, minimum in [('early', 0, 6, 5), ('middle', 6, 18, 10), ('tail', 18, 30, 10)]:
        selected = boxes[begin:end]
        values = [b['median_strip_px'] for b in selected if b['qualified']]
        windows[name] = dict(qualified_bins=len(values), total_bins=len(selected),
                             center_px=float(np.median(values)) if len(values) >= minimum else None)
    return dict(bins=boxes, windows=windows,
                raw_cells=sum(r['raw_available'] for r in rows), total_cells=len(rows),
                detected_cells=sum(r['frame_median_strip_px'] is not None for r in rows))


def response(name: str, centers: list[float | None]) -> dict:
    before, after = Q1_DESIGN_ROUNDS[name]
    delta = centers[1] - centers[0] if all(v is not None for v in centers) else None
    dq = after[0] - before[0]
    return dict(raw_delta_px=delta, delta_q1_ul_min=dq,
                direction_aligned_delta_px=delta * (1 if dq > 0 else -1) if delta is not None and dq else None,
                slope_px_per_ul_min=delta / dq if delta is not None and dq else None)


def run(source: Path, output: Path) -> None:
    if output.exists():
        raise ValueError('Refusing overwrite')
    captures = {}
    identities = []
    domains = set()
    for name, relative in SESSIONS.items():
        directory = source / relative
        summary = json.loads((directory / 'session_summary.json').read_text(encoding='utf-8'))
        stages = validate_capture(summary, name)
        plan_path = source / f'{relative}_plan.json'
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        domains.add(plan['apparatus']['chip_id'])
        geometry = json.loads((directory / 'registered_geometry.json').read_text(encoding='utf-8'))
        if len(geometry['walls']) != 2:
            raise ValueError('Current registered walls required')
        manifest = directory / 'frame_manifest.ndjson'
        records = [json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines()]
        if not records or len(records) != summary['frame_facts']['saved']:
            raise ValueError('Manifest count mismatch')
        grids = select_grid(records, stages)
        captures[name] = (directory, stages, geometry['walls'], grids)
        identities.append(dict(round=name, session_id=summary['plan'], directory=str(directory),
            plan_sha256=sha256(plan_path), manifest_sha256=sha256(manifest),
            summary_sha256=sha256(directory / 'session_summary.json'),
            geometry_sha256=sha256(directory / 'registered_geometry.json'),
            hardware_frame_gaps=summary['frame_facts']['hardware_gaps']))
    if len(domains) != 1:
        raise ValueError('Mixed measurement domains')
    output.mkdir(parents=True)
    config = asdict(make_pipeline().config)
    contract = dict(schema='q1-six-round-data-freeze-v1', domain=next(iter(domains)),
        captures=identities, measurement_source_hashes={name:sha256(ROOT / name) for name in SOURCE_FILES},
        pipeline_factory_sha256=sha256(ROOT / 'tools/analyze_q2_v2.py'), analyzer_sha256=sha256(Path(__file__)),
        sampling_hz=5, detector_support_fraction=.02, intensity_scale=1., pipeline_config=config,
        main_window_s=[180,300], window_bin_minimums=dict(early=5,middle=10,tail=10),
        target_rule='C0 second-stage tail qualified-bin median plus/minus5px,minimum10of12bins',
        independent_endpoint_review_complete=False, prediction_freeze_complete=False,
        sensitivity_review_pending=[.02,.03,.04], physical_scale_validated=False,
        note='Data and main initial-review contract only; not frozen validation predictions or model selection')
    write_json(output / 'data_contract.json', contract)
    results = []
    with (output / 'replay_5hz.ndjson').open('x',encoding='utf-8') as stream:
        for name, (directory, stages, walls, grids) in captures.items():
            for index, (stage, grid) in enumerate(zip(stages, grids), 1):
                pipeline = make_pipeline()
                rows = []
                for slot, record in enumerate(grid):
                    row = dict(block=name, stage=index, slot=slot, elapsed_s=slot / 5,
                        q1_command_ul_min=stage['q1_ul_min'], q2_command_ul_min=stage['q2_ul_min'],
                        raw_available=False, frame_median_strip_px=None, candidate_lengths_strip_px=[],
                        physical_state='unreviewed', detection_state='missing_raw', image=None)
                    if record is not None:
                        path = contained_path(directory, record['image'])
                        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                        if image is None or image.dtype != np.uint8 or image.ndim != 2 or list(image.shape) != record['raw_shape']:
                            raise ValueError(f'Invalid original image: {path}')
                        lengths = measure_image(pipeline, image, walls, record['host_monotonic_s'])
                        row.update(raw_available=True, image=record['image'], image_sha256=sha256(path),
                            candidate_lengths_strip_px=lengths, frame_median_strip_px=float(np.median(lengths)) if lengths else None,
                            detection_state='complete_candidates' if lengths else 'no_complete_candidate')
                    rows.append(row)
                    stream.write(json.dumps(row,allow_nan=False) + '\n')
                results.append(dict(round=name,stage=index,**stage_statistics(rows)))
                stream.flush()
                print(json.dumps(dict(round=name,stage=index,windows=results[-1]['windows'])),flush=True)
    effects = {name:response(name,[r['windows']['tail']['center_px'] for r in results if r['round']==name]) for name in SESSIONS}
    target = next(r for r in results if r['round']=='C0' and r['stage']==2)['windows']['tail']['center_px']
    write_json(output / 'initial_review.json', dict(stages=results,responses=effects,
        target_band_px=[target-5,target+5] if target is not None else None,
        target_unavailable_reason='C0 second-stage tail has fewer than10qualified bins' if target is None else None,
        measurement_accepted=False, prediction_freeze_complete=False,
        interpretation='Detected candidate axial pixels,not independent droplet yield;no sham drift subtraction;Q2 absolute effect confounded with refill round'))
    write_json(output / 'seal.json', {name:sha256(output / name) for name in ('data_contract.json','replay_5hz.ndjson','initial_review.json')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(args.source_root,args.output)
