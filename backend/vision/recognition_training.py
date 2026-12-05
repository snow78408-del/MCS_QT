"""Offline, whole-group training adapter for the existing YOLO/CNN/DINO model."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path

import numpy as np

from .recognition_research import checked_plan, digest, implementation_sources, load_view, write


def train(plan_path: Path, output: Path, *, test_group: str, initialization: Path,
          epochs: int = 40, seed: int = 20261119) -> dict:
    """Use only outer-training sources; inner group chooses the YOLO checkpoint.

    Generic initialization is an explicit source declaration bound to hashes,
    not a guess based on a filename. Weak/excluded/nonexhaustive references are
    rejected here: they require a separately reviewed weak-supervision adapter.
    """
    if type(epochs) is not int or not 1 <= epochs <= 1000:
        raise ValueError('Bounded positive training epoch count required')
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('An unsigned 32-bit training seed is required')
    plan = checked_plan(plan_path)
    fold = next((f for f in plan['folds'] if f['test_group'] == test_group), None)
    if fold is None:
        raise ValueError('Unknown training fold')
    rows = {r['research_id']: r for r in plan['rows']}
    training = [rows[i] for i in fold['train_ids']]
    validation = [rows[i] for i in fold['validation_ids']]
    groups = sorted({r['research_group'] for r in training})
    if len(groups) < 2:
        raise ValueError('Shared training needs two training groups plus separate inner/test groups')
    for row in training + validation:
        if (row.get('pump_status') != 'verified_post_replacement'
                or row.get('annotation_exhaustive') is not True or row.get('references') is None
                or row.get('reference_kind') != 'reviewed_exact_endpoints'
                or row.get('ignored_ranges') or row.get('scoring_excluded_ranges')):
            raise ValueError('Trainer requires admitted, exhaustive, unmasked reviewed optical references')
    from .recognition_research import read
    init = read(initialization)
    if init.get('schema') != 'recognition-generic-initialization-v1' or init.get('task_training_groups') != []:
        raise ValueError('Explicit generic-pretraining origin declaration required')
    for name in ('yolo', 'dino'):
        item = init[name]
        source = Path(item['path']) / 'model.safetensors' if name == 'dino' else Path(item['path'])
        if digest(source) != item['sha256']:
            raise ValueError('Generic initialization weights changed')
    # Optional training dependencies are imported after all source/split checks.
    import cv2
    import torch
    from sklearn.linear_model import LogisticRegression
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['YOLO_OFFLINE'] = 'true'
    from ultralytics import YOLO, settings
    settings.update({k: False for k in ('sync', 'hub', 'tensorboard', 'wandb', 'mlflow', 'comet', 'clearml', 'dvc', 'raytune') if k in settings})
    from .learned_phase import native_context_features, context_mlp_to_cnn
    from .model_bundle import DinoEncoder
    from .model_review import dino_candidate_crops, dino_candidate_features
    from .recognition_preprocess import model_view
    from .yolo_recognition import axial_yolo_input

    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(schema='recognition-training-run-v1', plan_sha256=digest(plan_path),
        initialization_sha256=digest(initialization), declared_generic_initialization=init,
        test_group=test_group, validation_group=fold['validation_group'], group_ids=groups,
        source_sha256=[r['source_sha256'] for r in training], epochs=epochs, seed=seed,
        same_model_architecture=True, hardware_operations=0, control_authorized=False)
    protocol['code_sha256'] = {**implementation_sources(), str(Path(__file__)): digest(__file__)}
    write(output / 'protocol.json', protocol)
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    preprocessing = dict(channel_span_px=31, row_center=True)
    rng = np.random.default_rng(seed)
    counts = Counter(r['research_group'] for r in training)
    cnn_x, cnn_y, cnn_w, bank, labels, bank_weights = [], [], [], [], [], []
    encoder = DinoEncoder(Path(init['dino']['path']), image_size=112,
                          device='cuda' if torch.cuda.is_available() else 'cpu')
    image_paths = []
    for split, items in [('train', training), ('val', validation)]:
        (output / 'data/images' / split).mkdir(parents=True)
        (output / 'data/labels' / split).mkdir(parents=True)
        for row in items:
            gray = load_view(row)
            image = output / 'data/images' / split / (row['research_id'] + '.png')
            model_image, transform = axial_yolo_input(gray, return_transform=True)
            if not cv2.imwrite(str(image), model_image):
                raise OSError('Cannot save source-bound training image')
            model_height, model_width = model_image.shape[:2]
            top, bottom = transform.content_rows
            lines = [f'0 {(left+right)/2/model_width:.10f} {(top+bottom)/2/model_height:.10f} '
                     f'{(right-left)/model_width:.10f} {(bottom-top)/model_height:.10f}'
                     for left, right in ((transform.forward_x(start), transform.forward_x(end))
                                         for start, end in row['references'])]
            (output / 'data/labels' / split / (row['research_id'] + '.txt')).write_text('\n'.join(lines), encoding='utf-8')
            if split != 'train':
                continue
            image_paths.append((row['research_group'], str(image)))
            z, matrix = model_view(gray, preprocessing)
            scale = matrix[0, 0]
            xx = np.arange(z.shape[1])
            target = np.zeros(z.shape[1], np.float32)
            weight = np.zeros_like(target)
            refs = sorted([[a * scale, b * scale] for a, b in row['references']])
            pairs, target_rows = [], []
            for a, b in refs:
                target[(xx >= a) & (xx <= b)] = 1
                weight[(xx > a + 2) & (xx < b - 2)] = 1
                pairs.append([a, b]); target_rows.append([1, 1])
                delta = .2 * (b - a)
                pairs.append([a + delta, b - delta]); target_rows.append([1, 0])
            for (_, b), (a, _) in zip(refs, refs[1:]):
                weight[(xx > b + 2) & (xx < a - 2)] = 1
                if a - b > 8:
                    pairs.append([b + 3, a - 3]); target_rows.append([0, 0])
            if not refs:
                for center in np.linspace(60, z.shape[1] - 60, 4):
                    pairs.append([center - 25, center + 25]); target_rows.append([-1, 0])
            keep = weight > 0
            if keep.any():
                cnn_x.append(native_context_features(z)[keep]); cnn_y.append(target[keep])
                cnn_w.append(np.full(int(keep.sum()), 1 / (counts[row['research_group']] * keep.sum()), np.float32))
            if pairs:
                crops = dino_candidate_crops(z, pairs, 'candidate_context_with_endpoints_v1', context_margin_scale=3.)
                features = dino_candidate_features(encoder.encode_many(crops, batch_size=16), len(pairs),
                    'candidate_context_with_endpoints_v1', gray=z, intervals=pairs)
                bank.append(features); labels.extend(target_rows)
                bank_weights.extend([1 / (counts[row['research_group']] * len(pairs))] * len(pairs))
    if not cnn_x or not bank:
        raise ValueError('Training requires both complete objects and known carrier gaps')
    x = torch.from_numpy(np.vstack(cnn_x)); y = torch.from_numpy(np.concatenate(cnn_y))[:, None]
    w = torch.from_numpy(np.concatenate(cnn_w))
    if len(np.unique(y.numpy())) != 2:
        raise ValueError('Both water and carrier CNN supervision are required')
    net = torch.nn.Sequential(torch.nn.Linear(84, 48), torch.nn.Tanh(), torch.nn.Linear(48, 24),
                              torch.nn.Tanh(), torch.nn.Linear(24, 1))
    optimizer = torch.optim.Adam(net.parameters(), lr=.005, weight_decay=.001)
    for _ in range(240):
        ids = torch.multinomial(w, min(4096, len(w)), replacement=True)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x[ids]), y[ids])
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    torch.save(dict(schema='rough-phase-cnn-v1', architecture='native_context_cnn_v1',
        training_method='multi_chip_review_training', training_chip_groups=groups,
        production_authorized=False, photometric_gain=1., threshold=.5, maximum_length_channels=16.,
        state_dict=context_mlp_to_cnn(net.state_dict()), input_preprocessing=preprocessing,
        training_image_sha256=protocol['source_sha256']), output / 'cnn.pt')
    features = np.vstack(bank); targets = np.asarray(labels); weights = np.asarray(bank_weights)
    weights *= len(weights) / weights.sum()
    heads = []
    for column in range(2):
        known = targets[:, column] >= 0
        head = LogisticRegression(C=10., class_weight='balanced', max_iter=1500, random_state=seed)
        head.fit(features[known], targets[known, column], sample_weight=weights[known]); heads.append(head)
    metadata = dict(backbone_sha256=init['dino']['sha256'], production_authorized=False,
        feature_layout='candidate_context_with_endpoints_v1', review_task='phase_and_extent', encoder_image_size=112,
        context_margin_scale=3., input_preprocessing=preprocessing, training_image_sha256=protocol['source_sha256'],
        training_chip_groups=groups)
    np.savez_compressed(output / 'dino_head.npz', coef=np.vstack([h.coef_ for h in heads]),
                        intercept=np.concatenate([h.intercept_ for h in heads]), classes=[0, 1], metadata=json.dumps(metadata))
    balanced = []
    for group in groups:
        paths = [path for g, path in image_paths if g == group]
        order = rng.permutation(len(paths))
        balanced.extend(paths[int(i)] for i in np.resize(order, 32))
    (output / 'data/train.txt').write_text('\n'.join(balanced), encoding='utf-8')
    import yaml
    (output / 'data/data.yaml').write_text(yaml.safe_dump(dict(path=str((output / 'data').resolve()),
        train=str((output / 'data/train.txt').resolve()), val='images/val', names={0: 'complete_droplet_axial_envelope'})), encoding='utf-8')
    detector = YOLO(init['yolo']['path'])
    if len(detector.names) <= 1:
        raise ValueError('A locally task-trained single-class YOLO cannot initialize a held-out experiment')
    detector.train(data=str(output / 'data/data.yaml'), epochs=epochs, patience=12, imgsz=640, batch=8,
        device=0 if torch.cuda.is_available() else 'cpu', workers=0, seed=seed, deterministic=True,
        project=str(output), name='yolo', exist_ok=False, optimizer='AdamW', lr0=.001, amp=False,
        rect=True, plots=False, mosaic=0., mixup=0., degrees=0., translate=0., scale=0.,
        flipud=.5, fliplr=.5, hsv_h=0., hsv_s=0., hsv_v=.15)
    components = {name: dict(path=str(path.resolve()), sha256=digest(path)) for name, path in dict(
        yolo_model=output / 'yolo/weights/best.pt', cnn_model=output / 'cnn.pt', dino_head=output / 'dino_head.npz').items()}
    components['dino_backbone'] = dict(path=str(Path(init['dino']['path']).resolve()), sha256=init['dino']['sha256'])
    bundle = dict(schema='reviewed-yolo-bundle-v1', scope='shared_optical_detector', control_authorized=False,
        flow_direction='right_to_left', inference_device='auto', components=components,
        parameters=dict(profile='soft_fusion', variant='raw', confidence=.5, allow_cnn_additions=True,
                        cnn_threshold=.5, addition_threshold=.9),
        training=dict(group_ids=groups, selection_group_ids=[fold['validation_group']],
                      source_sha256=protocol['source_sha256'], generic_initialization=init),
        validation=dict(completed=False, scope='training candidate, independent optical assessment required'))
    if digest(plan_path) != protocol['plan_sha256'] or digest(initialization) != protocol['initialization_sha256']:
        raise ValueError('Training plan or initialization declaration changed')
    if any(digest(p) != h for p, h in protocol['code_sha256'].items()):
        raise ValueError('Training implementation changed during the run')
    write(output / 'bundle.json', bundle)
    write(output / 'completion.json', dict(completed=True, bundle=str((output / 'bundle.json').resolve()),
        bundle_sha256=digest(output / 'bundle.json'), control_authorized=False))
    return bundle
