"""Compare actual reviewers on both transverse optical orientations, without choosing phase truth."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.vision.model_bundle import load_reviewed_bundle
from backend.vision.review_coordinates import bounded_channel_view
from tools.audit_reviewed_recognition import load_original, sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',type=Path,required=True)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    model,weights=load_reviewed_bundle(args.bundle)
    results=[]
    for row in json.loads(args.sources.read_text(encoding='utf-8')):
        if row['day'] not in ('20261109','20261110') or row['index']==24:
            continue
        if sha(Path(row['source']))!=row['source_sha256']:
            raise ValueError('Original changed')
        view,_,_=bounded_channel_view(load_original(Path(row['source'])),row['walls'])
        panels=[]
        result=dict(source=row['source'],source_sha256=row['source_sha256'],index=row['index'])
        for flipped in (False,True):
            input_view=np.ascontiguousarray(view[::-1]) if flipped else view
            prediction=model.new_session().predict(input_view)
            result[str(flipped)]=prediction
            image=cv2.resize(cv2.cvtColor(cv2.normalize(view,None,0,255,cv2.NORM_MINMAX),cv2.COLOR_GRAY2BGR),(1040,110))
            for a,b in prediction['intervals']:
                cv2.rectangle(image,(round(a*1040/view.shape[1]),0),(round(b*1040/view.shape[1]),109),(0,180,255),1)
            panel=np.full((136,1040,3),245,np.uint8)
            cv2.putText(panel,f"source {row['index']} flip_y={flipped} | {len(prediction['intervals'])} candidates; phase identity not certified",(3,20),0,.45,(0,0,0),1)
            panel[26:]=image
            panels.append(panel)
        cv2.imwrite(str(args.output/f"source_{row['index']:02d}.png"),np.vstack(panels))
        results.append(result)
    (args.output/'results.json').write_text(json.dumps(dict(records=results,model_sources=weights,
        phase_identity_independently_validated=False,hardware_operations=0),indent=2),encoding='utf-8')
    print(json.dumps([dict(index=r['index'],native=len(r['False']['intervals']),flipped=len(r['True']['intervals'])) for r in results]))


if __name__=='__main__':
    main()
