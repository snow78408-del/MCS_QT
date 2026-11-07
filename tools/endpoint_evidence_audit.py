"""Fixed-wall sensitivity plus blinded human evidence, without hardware access."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.rectified_roi import wall_line_quad
from tools.analyze_q2_v2 import read_json, write_json, sha256
from tools.build_blind_boundary_review import build
from tools.fixed_measurement_review import endpoint_changes, load_case
from tools.review_fixed_wall_endpoints import inspect_strip
from backend.vision.rectified_roi import rectify_channel_frame
from tools.score_blind_boundary_review import validate, score as repeat_score


def sampled_effects(cases: list[dict], measurements: dict) -> list[dict]:
    """Sparse fixed frames only; never substitute these for full 10-second bins."""
    rows = []
    for block in sorted({c['block'] for c in cases if c['domain'] == 'today'}):
        block_cases = [c for c in cases if c['domain'] == 'today' and c['block'] == block]
        before = [c for c in block_cases if c['stage'] == 1]
        for name, low, high in [('middle', 60., 180.), ('tail', 180., 300.)]:
            after = [c for c in block_cases if c['stage'] == 2 and low <= c['time_s'] < high]
            values, missing = {}, {}
            for variant in ('0.02', '0.03', '0.04'):
                medians = []
                absent = []
                for group in (before, after):
                    lengths = []
                    for c in group:
                        pairs = measurements[c['id']]['variants'][variant]
                        if pairs:
                            lengths.append(float(np.median([b-a for a, b in pairs])))
                        else:
                            absent.append(c['id'])
                    medians.append(float(np.median(lengths)) if lengths else None)
                # Do not silently remove empty frames from a sign sensitivity test.
                values[variant] = medians[1]-medians[0] if not absent and all(x is not None for x in medians) else None
                missing[variant] = absent
            complete = all(v is not None for v in values.values())
            stable_sign = (all(v > 0 for v in values.values()) or all(v < 0 for v in values.values())) if complete else None
            rows.append(dict(block=block, window=name, effects_px=values,
                             missing_case_ids=missing, pre_frames=len(before), post_frames=len(after),
                             same_nonzero_sign=stable_sign,
                             sensitivity_px=max(abs(v-values['0.03']) for v in values.values()) if complete else None,
                             independent_precision_verified=False))
    return rows


def prepare(suite_path: Path, output: Path) -> None:
    if output.exists():
        raise ValueError('Refusing overwrite')
    suite = read_json(suite_path)
    cases = suite['cases']
    if len({c['id'] for c in cases}) != len(cases):
        raise ValueError('Duplicate case identity')
    current = [c for c in cases if c['domain'] == 'today']
    selected = [c for c in current if (c['stage'] == 1 and int(c['time_s']) == 275)
                or (c['stage'] == 2 and int(c['time_s']) in (175, 245))]
    blocks = {c['block'] for c in current}
    if not blocks or len(selected) != 3 * len(blocks):
        raise ValueError('Incomplete fixed blind-review time grid')
    for block in blocks:
        slots = {(c['stage'], int(c['time_s'])) for c in selected if c['block'] == block}
        if slots != {(1, 275), (2, 175), (2, 245)}:
            raise ValueError('Incomplete block selection')
    measured, sources = {}, []
    cv2.setNumThreads(1)
    for c in current:
        if not c['geometry_usable']:
            raise ValueError('Current fixed geometry is unconfirmed')
        image = load_case(c)
        if image.shape != (540, 720):
            raise ValueError('Existing blind reviewer requires original 720x540 Mono8')
        strip = rectify_channel_frame(image, c['walls'])
        if strip is None:
            raise ValueError('Invalid fixed geometry')
        measured[c['id']] = inspect_strip(strip, c['intensity_scale'])
        if c in selected:
            sources.append(dict(image=c['image'], sha256=c['image_sha256'], case_id=c['id'],
                                block=c['block'], stage=c['stage'], time_s=c['time_s'],
                                walls=c['walls'], algorithm_intervals=measured[c['id']]['intervals'],
                                intensity_scale=c['intensity_scale'], geometry_sha256=c['geometry_source_sha256']))
    output.mkdir(parents=True)
    build(sources, output/'blind_review')
    effects = sampled_effects(current, measured)
    write_json(output/'sensitivity.json', dict(suite_sha256=sha256(suite_path), effects=effects,
               measurements=measured, measurement_accepted=False, control_authorized=False))
    write_json(output/'provenance.json', dict(suite=str(suite_path), suite_sha256=sha256(suite_path),
               runner_sha256=sha256(Path(__file__)), sources=len(sources), review_presentations=2*len(sources),
               key_sha256=sha256(output/'blind_review/key_keep_closed.json'),
               profile_sha256=sha256(Path(__file__).resolve().parents[1]/'backend/vision/capsule_profile.py'),
               selection='Every current block: pre275, post175, post245; independent of candidate count or sensitivity',
               hardware_connected=False))
    blank = read_json(output/'blind_review/blank_answers.json')
    write_json(output/'review_status.json', validate(blank, blank))
    lines = ['# 固定端点核查与盲复核', '',
             f'重新读取并核对{len(current)}张本日固定原图哈希，保持原登记管壁和强度标定；仅比较端点收紧0.02/0.03/0.04。'
             '比较对象是直接相位候选端点，不是经过完整流水线历史守卫后的所有检测结果。', '',
             f'盲复核按每轮前275秒、后175/245秒选出{len(sources)}张原图，每张匿名出现两次，共{2*len(sources)}张。'
             '选择不依赖识别数量或误差，包含所有8轮，原图不显示算法端点、轮次或流量。', '',
             '打开blind_review/review.html；请先不要打开key_keep_closed.json。按可见完整主体标端点，'
             '弱尾部/光晕无法确定时标不确定；截断、液丝、间隙单独分类。'
             '页面中的管壁标注用于人工可见性记录，不替换本次冻结几何。可分别由两人独立导出答案；'
             '同一人重复只能说明重复性。未填答案不能得出端点精度、漏检率或通过结论。', '',
             '## 稀疏固定图的响应方向敏感性', '',
             '每张图先取候选长度中位数，再按前/后抽样帧取中位数。前段245/275/295秒；'
             '中窗5张、末窗4张。它不是原300秒评分的重算，也不是独立液滴统计。'
             '任一变体有空候选时保留缺测，本表该比较不补零、不挑剩余帧。', '',
             '|轮次|窗口|0.02变化px|0.03变化px|0.04变化px|方向一致|', '|---|---|---:|---:|---:|---|']
    for r in effects:
        vals = ['—' if v is None else f'{v:+.2f}' for v in r['effects_px'].values()]
        lines.append(f'|{r["block"]}|{r["window"]}|'+ '|'.join(vals)+f'|{r["same_nonzero_sign"]}|')
    lines += ['', '本次稀疏抽图的变化量与完整时间箱统计存在明显差异；尤其不能把抽图中的反向末段正变化'
              '拿去替换原完整窗口的结果。单帧相位与候选组成会影响抽样中心，这张表只评价参数敏感性。'
              '方向一致仅说明在这三种参数下的抽样诊断稳定，不证明真实端点正确。'
              '人工作答导入后，评分器使用冻结管壁的同一透视变换，将原图端点转换为扶正轴向像素；'
              '分别报告重复标注差异与算法对人工参考差异，保留未匹配/歧义对象，不自动授权控制。']
    (output/'核查说明.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'{len(current)} fixed frames; {len(sources)} blinded originals; human review pending')


def project_objects(objects: list[dict], walls: list[dict]) -> tuple[list, int]:
    geometry = wall_line_quad(720, 540, walls)
    if geometry is None:
        raise ValueError('Invalid frozen geometry')
    source, width, height = geometry
    target = np.array([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]], np.float32)
    transform = cv2.getPerspectiveTransform(source, target)
    projected, outside = [], 0
    for obj in objects:
        p = cv2.perspectiveTransform(np.array([obj['points']], np.float32), transform)[0]
        p = p[np.argsort(p[:, 0])]
        if (not np.isfinite(p).all() or np.any(p < -1e-4)
                or np.any(p[:, 0] > width-1+1e-4) or np.any(p[:, 1] > height-1+1e-4)):
            outside += 1
            continue
        if p[1, 0]-p[0, 0] <= 0:
            raise ValueError('Axially degenerate annotation')
        projected.append(dict(kind=obj['kind'], interval=[float(p[0, 0]), float(p[1, 0])]))
    return projected, outside


def distribution(errors: list[float]) -> dict:
    return dict(count=len(errors), absolute_p90_px=float(np.percentile(np.abs(errors), 90)) if errors else None,
                signed_mean_px=float(np.mean(errors)) if errors else None)


def score_answers(answer_path: Path, package: Path, output: Path) -> dict:
    if output.exists():
        raise ValueError('Refusing overwrite')
    answer = read_json(answer_path)
    public = read_json(package/'blank_answers.json')
    result = validate(answer, public)
    if result['status'] != 'ready_to_score':
        write_json(output, result)
        return result  # Do not open correspondence key before complete review.
    provenance = read_json(package.parent/'provenance.json')
    if sha256(package/'key_keep_closed.json') != provenance['key_sha256']:
        raise ValueError('Frozen geometry/algorithm correspondence key changed')
    key = read_json(package/'key_keep_closed.json')
    repeat_score(answer, public, key)  # Verify package/key binding and repetition identity.
    groups = defaultdict(list)
    algorithm_rows, repeat_rows = [], []
    for row, entry in zip(answer['images'], key):
        source = entry['source']
        objects, outside = project_objects(row['objects'], source['walls'])
        groups[source['sha256']].append((row['id'], objects))
        complete = [o['interval'] for o in objects if o['kind'] == 'complete_droplet']
        comparison = endpoint_changes(complete, source['algorithm_intervals'])
        algorithm_rows.append(dict(id=row['id'], outside_registered_strip=outside,
                                   noncomplete_objects=sum(o['kind'] != 'complete_droplet' for o in objects),
                                   **comparison))
    for pair in groups.values():
        (id_a, a), (id_b, b) = pair
        comparison = endpoint_changes([o['interval'] for o in a], [o['interval'] for o in b])
        errors, lengths, agreement = [], [], []
        for m in comparison['matched']:
            aa, bb = a[m['reference_index']], b[m['candidate_index']]
            agreement.append(aa['kind'] == bb['kind'])
            if aa['kind'] == bb['kind'] == 'complete_droplet':
                errors.extend([m['left_shift'], m['right_shift']])
                lengths.append(m['length_shift'])
        repeat_rows.append(dict(ids=[id_a, id_b], **comparison, endpoint_errors=errors,
                                length_errors=lengths, class_agreements=agreement))
    all_matches = [m for r in algorithm_rows for m in r['matched']]
    result.update(status='descriptive_fixed_strip_evidence', coordinate_system='registered_axial_strip_px',
                  comparison_target='direct_phase_candidates_before_pipeline_history_guards',
                  repeat_endpoint=distribution([v for r in repeat_rows for v in r['endpoint_errors']]),
                  repeat_length=distribution([v for r in repeat_rows for v in r['length_errors']]),
                  algorithm_minus_human_endpoint=distribution([v for m in all_matches for v in (m['left_shift'], m['right_shift'])]),
                  algorithm_minus_human_length=distribution([m['length_shift'] for m in all_matches]),
                  repeats=repeat_rows, algorithm_comparisons=algorithm_rows,
                  answer_sha256=sha256(answer_path), measurement_accepted=False, control_authorized=False,
                  limitations=['Matched objects only; unmatched and ambiguous retained.',
                               'Repeated same-person annotation is not physical truth.',
                               'Two presentations of one source are correlated, not independent accuracy samples.',
                               'Sparse reviewed images cannot re-score full response curves.'])
    write_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p = commands.add_parser('score')
    p.add_argument('--answers', type=Path, required=True)
    p.add_argument('--package', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.suite, args.output)
    else:
        print(score_answers(args.answers, args.package, args.output)['status'])
