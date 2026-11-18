"""Frozen DINOv2 diversity curation and a raw-pixel human review package, offline."""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.vision.review_dataset import frame_identity,review_pool,select_review_items,sha256

DINO_COMMIT='7764ea0f912e53c92e82eb78a2a1631e92725fc8'


def write(path,value):
    with path.open('x',encoding='utf-8') as stream:
        stream.write(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--intake',type=Path,required=True)
    parser.add_argument('--dinov2-source',type=Path,required=True)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--per-campaign',type=int,default=24)
    args=parser.parse_args(argv)
    if not 4<=args.per_campaign<=40:
        parser.error('four to forty frames per campaign required')
    actual=subprocess.check_output(['git','-C',str(args.dinov2_source),'rev-parse','HEAD'],text=True).strip()
    if actual!=DINO_COMMIT:
        raise ValueError('the reviewed official DINOv2 source revision is required')
    if not args.weights.is_file():
        raise ValueError('explicit cached official weights required; this tool never downloads')
    repo=Path(__file__).resolve().parents[1]
    code=[Path(__file__),repo/'backend/vision/review_dataset.py',repo/'tools/assets/visual_review.html']
    code_hash={str(p):sha256(p) for p in code}
    model_hash=sha256(args.weights)
    source_hash={str(p.relative_to(args.dinov2_source)):sha256(p) for p in args.dinov2_source.rglob('*.py')}
    pool=review_pool(args.intake)
    if not pool:
        raise ValueError('no source-checked raw image candidates')
    target=args.output.resolve()
    protected=[args.intake.resolve(),args.dinov2_source.resolve(),*[Path(r['session']).resolve() for r in pool]]
    if any(target==p or p in target.parents for p in protected):
        raise ValueError('curation output must be outside immutable source directories')
    args.output.mkdir(parents=True,exist_ok=False)
    frozen=args.output/'frozen_source'
    frozen.mkdir()
    for path in code:
        (frozen/path.name).write_bytes(path.read_bytes())
    write(args.output/'protocol.json',dict(schema='frozen-visual-curation-v1',intake=str(args.intake),
        intake_sha256=sha256(args.intake/'inventory.json'),source_sha256=code_hash,
        official_repository='https://github.com/facebookresearch/dinov2',official_revision=actual,
        pretrained_weights=str(args.weights),pretrained_weights_sha256=model_hash,backbone='dinov2_vits14',
        third_party_source_sha256=source_hash,per_campaign=args.per_campaign,pool=len(pool),
        uses_human_labels_for_selection=False,image_encoder_trained_here=False,
        scores_are_not_physical_or_control_labels=True,control_authorized=False))
    import torch
    from torchvision import transforms
    torch.set_num_threads(2)
    model=torch.hub.load(str(args.dinov2_source),'dinov2_vits14',source='local',pretrained=False)
    model.load_state_dict(torch.load(args.weights,map_location='cpu',weights_only=True),strict=True)
    model.eval()
    transform=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    features=[]
    with torch.inference_mode():
        for start in range(0,len(pool),8):
            batch=[]
            for item in pool[start:start+8]:
                source=Path(item['source'])
                if sha256(source)!=item['image_sha256']:
                    raise ValueError('review source image bytes changed')
                with Image.open(source) as im:
                    batch.append(transform(im.convert('RGB')))
            value=model(torch.stack(batch)).numpy()
            if value.shape!=(len(batch),384) or not np.isfinite(value).all():
                raise ValueError('unexpected frozen DINOv2 features')
            features.append(value)
            print(json.dumps(dict(stage='embedded',completed=min(start+8,len(pool)),total=len(pool))),flush=True)
    embeddings=np.concatenate(features)
    np.save(args.output/'pool_embeddings.npy',embeddings,allow_pickle=False)
    write(args.output/'pool.json',pool)
    selected=select_review_items(pool,embeddings,per_campaign=args.per_campaign)
    images=args.output/'images'
    images.mkdir()
    items=[]
    for i in selected:
        row=dict(pool[i],frame_id=frame_identity(pool[i]),pool_index=i)
        raw=Path(row['source']).read_bytes()
        target=images/(row['frame_id']+'.png')
        with target.open('xb') as stream:
            stream.write(raw)
        with Image.open(io.BytesIO(raw)) as im:
            row.update(width=im.width,height=im.height)
        row['image']='images/'+target.name
        if sha256(target)!=row['image_sha256']:
            raise ValueError('copied raw image differs')
        items.append(row)
    pack=dict(schema='visible-interface-review-package-v1',items=items,
        selection_method='frozen_dinov2_cosine_diversity_with_temporal_and_campaign_strata',
        human_reviewed_frames=0,labels_status='pending_independent_review',
        challenge_set_is_not_unbiased_population_estimate=True,physical_size_validated=False,control_authorized=False)
    write(args.output/'package.json',pack)
    # Old predictions are deliberately absent from the labeling UI.
    ui=[{k:r[k] for k in ('frame_id','image_sha256','image','width','height','campaign','split','source_excluded')}
        for r in items]
    template=(repo/'tools/assets/visual_review.html').read_text(encoding='utf-8')
    encoded=json.dumps(dict(items=ui,package_sha256=sha256(args.output/'package.json')),ensure_ascii=False).replace('</','<\\/')
    (args.output/'review.html').write_text(template.replace('__PACKAGE_DATA__',encoded),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for page,start in enumerate(range(0,len(items),12)):
        fig,axes=plt.subplots(3,4,figsize=(14,9))
        for ax in axes.flat:
            ax.axis('off')
        for ax,row in zip(axes.flat,items[start:start+12]):
            ax.imshow(Image.open(args.output/row['image']),cmap='gray')
            ax.set_title(f"{row['campaign'].split('_')[2]} / {row['stratum']}\n{row['frame_id'][:8]}",fontsize=8)
        fig.tight_layout()
        fig.savefig(args.output/f'contact_{page+1:02d}.png',dpi=100)
        plt.close(fig)
    if (any(sha256(Path(p))!=h for p,h in code_hash.items()) or sha256(args.weights)!=model_hash
            or any(sha256(args.dinov2_source/p)!=h for p,h in source_hash.items())
            or any(sha256(Path(r['source']))!=r['image_sha256'] for r in pool)):
        raise ValueError('curation source changed')
    write(args.output/'completion.json',dict(pool=len(pool),selected=len(items),
        campaigns=dict(Counter(r['campaign'] for r in items)),splits=dict(Counter(r['split'] for r in items)),
        human_labels_created=0,source_unchanged=True,control_authorized=False))
    print(json.dumps(read_completion(args.output)),flush=True)
    return 0


def read_completion(output):
    return json.loads((output/'completion.json').read_text(encoding='utf-8'))


if __name__=='__main__':
    raise SystemExit(main())
