"""Reproject exported endpoint labels into bounded offline survey views."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.review_coordinates import bounded_channel_view, transport_axial_interval
from tools.build_blind_boundary_review import render_html
from tools.strip_endpoint_review import SCHEMA, validate


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def display_gray(raw: np.ndarray) -> np.ndarray:
    """Display-only linear contrast; stored measurement pixels remain raw."""
    low, high = np.percentile(raw, [1, 99])
    return np.clip(35+(raw.astype(float)-low)*190/max(12., high-low), 0, 255).astype(np.uint8)


def wall_review(prepared: list, output: Path) -> Path:
    """Reuse the previous wall tool for one unmarked original per session."""
    root = output/'inner_wall_review'
    (root/'images').mkdir(parents=True)
    unique = {}
    for source, *_ in prepared:
        unique.setdefault(source['session'], source)
    rows, key = [], []
    for index, source in enumerate(unique.values(), 1):
        name = f'W{index:03d}'
        shutil.copyfile(source['image'], root/'images'/f'{name}.png')
        rows.append(dict(id=name, file=f'images/{name}.png', upper_wall_visibility=None,
                         lower_wall_visibility=None, upper_wall_points=None, lower_wall_points=None,
                         objects=[], review_complete=False, note=''))
        key.append(dict(id=name, source_id=index-1, source=source))
    write(root/'key_keep_closed.json', key)
    package_id = hashlib.sha256(('inner-wall-correction:'+digest(root/'key_keep_closed.json')).encode()).hexdigest()
    write(root/'blank_answers.json', dict(schema='blind-boundary-review-v1', package_id=package_id,
        reviewer=None, coordinate_system='original_sensor_px', human_review_complete=False, images=rows))
    render_html(rows, package_id, root)
    html_path = root/'review.html'
    html = html_path.read_text(encoding='utf-8')
    html = html.replace('液滴与管壁盲复核', '今日内壁纠正')
    intro_start = html.index('<h1>')
    intro_end = html.index('<div class="card">', intro_start)
    html = html[:intro_start] + ('<h1>今日内壁纠正</h1><p>液滴从右向左运动。每轮一张原图，'
        '只需标上、下两条真实内壁，每条点击直管段上相距较远的两点。'
        '已有液滴端点已保存，无需重标。外侧亮边、阴影和固定黑斑不作为内壁；'
        '看不清时选“不确定”。选可见性、画两条内壁后，勾选本图完成。</p>') + html[intro_end:]
    html = html.replace('<option value="object">对象左右端点</option>', '')
    html = html.replace('<select id="kind">', '<select id="kind" style="display:none">')
    html = html.replace('<button id="undo">', '<button id="undo" style="display:none">')
    html = html.replace('本页不自动永久保存；关闭前请导出答案。导出的未复核项会保留空白。',
                        '关闭前请导出答案；这份答案只纠正内壁，已有液滴端点不受影响。')
    html = html.replace('无可判定对象时可保持对象列表为空，并在备注说明；空列表不等于确认无液滴。',
                        '只核对内壁，无需标注液滴。')
    html = html.replace('管壁选同一实体边界上两个相距较远的点；对象按从左到右顺序逐个标注可判断的候选。',
                        '管壁选液体实际通道同一侧的两个内壁点，避开左端弯曲与右端交汇。')
    html = html.replace('<option value="bright">统一增亮（4×灰度−280）</option>',
                        '<option value="bright" selected>柔和增亮（仅显示）</option>')
    marker = 'let p=ctx.getImageData(0,0,720,540);'
    html = html.replace(marker, marker + 'let hist=new Array(256).fill(0);for(let n=0;n<p.data.length;n+=4)hist[p.data[n]]++;function q(f){let n=0;for(let v=0;v<256;v++){n+=hist[v];if(n>=720*540*f)return v;}return 255;}let lo=q(.01),span=Math.max(12,q(.99)-lo);')
    html = html.replace('p.data[k+j]*4-280', '35+(p.data[k+j]-lo)*190/span')
    html_path.write_text(html, encoding='utf-8')
    write(root/'provenance.json', dict(purpose='operator correction of disputed inner walls',
        repeated_blind_accuracy_trial=False, human_annotations_prefilled=False,
        source_images_unchanged=True, physical_scale_qualified=False))
    # Direct users to independent wall controls with automatic side switching.
    from tools.build_dual_wall_review import build as build_dual_wall
    return build_dual_wall(root, output/'dual_wall_review')


def build(package: Path, answers: Path, output: Path, *, flow_sign: int, inset_px: float) -> dict:
    if output.exists():
        raise ValueError('Refusing overwrite')
    public, answer = read(package/'blank_answers.json'), read(answers)
    if validate(answer, public)['status'] != 'ready_to_score':
        raise ValueError('Completed endpoint review required')
    provenance = read(package/'provenance.json')
    key_hash = digest(package/'key_keep_closed.json')
    if (key_hash != provenance['key_sha256'] or
            hashlib.sha256((SCHEMA+key_hash).encode()).hexdigest() != public['package_id']):
        raise ValueError('Package identity changed')
    key = read(package/'key_keep_closed.json')
    if [entry['id'] for entry in key] != [row['id'] for row in answer['images']]:
        raise ValueError('Mismatched correspondence key')
    prepared = []
    for entry, row in zip(key, answer['images']):
        source = entry['source']
        path = Path(source['image'])
        if digest(path) != source['image_sha256']:
            raise ValueError('Raw source identity changed')
        if digest(package/'strips'/f"{row['id']}.png") != source['strip_sha256']:
            raise ValueError('Presented image identity changed')
        raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        view, transform, quad = bounded_channel_view(raw, source['walls'], inset_px=inset_px)
        objects = [dict(original=o, transported=transport_axial_interval(
            o['interval'], np.asarray(source['source_to_strip_transform']), transform,
            view.shape, flow_sign=flow_sign)) for o in row['objects']]
        prepared.append((source, row, raw, view, transform, quad, objects))
    output.mkdir(parents=True)
    (output/'views').mkdir()
    shutil.copyfile(answers, output/'human_answers_original.json')
    shutil.copyfile(package/'key_keep_closed.json', output/'original_correspondence_key.json')
    records, seen, strips, contexts = [], set(), {125: [], 175: []}, {}
    for source, row, raw, view, transform, quad, objects in prepared:
        records.append(dict(
            presentation_id=row['id'], source=source,
            original_annotation=row, source_to_observation_transform=transform.tolist(),
            observation_quad_source_px=quad.tolist(), observation_shape=list(view.shape),
            objects=objects, flow_sign=flow_sign, geometry_status='operator_disputed',
            physical_wall_coordinates_changed=False, sampling_inset_px=inset_px,
            physical_size_qualified=False, training_eligible=False))
        if source['image_sha256'] in seen:
            continue
        seen.add(source['image_sha256'])
        cv2.imwrite(str(output/'views'/f"{row['id']}.png"), view)
        # The drawing is a bounded observation band with human endpoint lines.
        # It is not an automatic detection result or a replacement wall label.
        show = cv2.cvtColor(display_gray(view), cv2.COLOR_GRAY2BGR)
        for obj in objects:
            value = obj['transported']
            if value['fully_inside_view']:
                for x in value['interval_at_midline_px']:
                    cv2.line(show, (round(x), 0), (round(x), show.shape[0]-1), (0, 220, 255), 1)
        show = cv2.resize(show, (1040, 76), interpolation=cv2.INTER_LINEAR)
        panel = np.full((112, 1040, 3), 255, np.uint8)
        text = f"Q1/Q2={source['q1']:g}/{source['q2']:g}  t={source['time_s']:.1f}s  FLOW <---  human endpoints | inset {inset_px:g}px | walls unverified"
        cv2.putText(panel, text, (5, 23), cv2.FONT_HERSHEY_SIMPLEX, .53, (20, 20, 20), 1, cv2.LINE_AA)
        panel[36:] = show
        strips[min(strips, key=lambda t: abs(t-source['time_s']))].append((source['q1'], panel))
        session = Path(source['session']).name
        if session not in contexts:
            context = cv2.cvtColor(display_gray(raw), cv2.COLOR_GRAY2BGR)
            h, w = raw.shape
            for wall in source['walls']:
                cv2.line(context, (round(wall['x1']*w), round(wall['y1']*h)),
                         (round(wall['x2']*w), round(wall['y2']*h)), (0, 150, 255), 1)
            for a, b in [(quad[0], quad[1]), (quad[3], quad[2])]:
                cv2.line(context, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), (255, 230, 0), 1)
            y0 = max(0, int(quad[:, 1].min())-45)
            y1 = min(h, int(quad[:, 1].max())+45)
            crop = context[y0:y1]
            header = np.full((30, w, 3), 255, np.uint8)
            cv2.putText(header, f'{session}: orange saved walls (disputed); cyan interior sampling band',
                        (4, 21), cv2.FONT_HERSHEY_SIMPLEX, .48, (20, 20, 20), 1, cv2.LINE_AA)
            contexts[session] = np.vstack([header, crop])
    for time_s, panels in strips.items():
        if not panels:
            continue
        cv2.imwrite(str(output/f'human_endpoints_interior_{time_s}s.png'),
                    np.vstack([panel for _, panel in sorted(panels, key=lambda pair: pair[0])]))
    cv2.imwrite(str(output/'wall_scope_review.png'), np.vstack(list(contexts.values())))
    write(output/'reprojected_annotations.json', records)
    wall_review_html = wall_review(prepared, output)
    result = dict(
        schema='survey-geometry-correction-v1', answers_sha256=digest(answers),
        package_id=public['package_id'], original_key_sha256=key_hash,
        original_images=len(seen), annotated_presentations=len(records),
        flow_direction='right_to_left' if flow_sign < 0 else 'left_to_right',
        flow_direction_source='explicit operator statement 2026-11-12',
        original_expansion_per_side_channel_fraction=.35,
        observation_expansion_per_side_channel_fraction=0,
        sampling_inset_px=inset_px, physical_walls_status='operator_disputed',
        physical_wall_coordinates_changed=False,
        repeat_presentations_are_independent_samples=False,
        physical_size_qualified=False, training_eligible=False,
        inner_wall_review_html=str(wall_review_html),
        scope='Offline annotation transport and exterior exclusion; true inner walls still require verification. Inset is not physical wall localization.',
    )
    write(output/'correction_summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--answers', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--flow-sign', type=int, choices=(-1, 1), required=True)
    parser.add_argument('--inset-px', type=float, default=3.)
    args = parser.parse_args()
    print(json.dumps(build(args.package, args.answers, args.output,
                           flow_sign=args.flow_sign, inset_px=args.inset_px), ensure_ascii=False))
