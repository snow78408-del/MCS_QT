"""Validate human polygons and preserve development/validation/test boundaries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.vision.review_dataset import read_json,sha256,validate_annotations


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package',type=Path,required=True)
    parser.add_argument('--annotations',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    annotations=read_json(args.annotations)
    if annotations.get('package_sha256')!=sha256(args.package):
        raise ValueError('annotation export references another review package')
    accepted=validate_annotations(read_json(args.package),annotations)
    result=dict(schema='audited-visible-interface-annotations-v1',reviewer=annotations['reviewer'],
        package=str(args.package),package_sha256=sha256(args.package),annotations=str(args.annotations),
        annotations_sha256=sha256(args.annotations),frames=accepted,
        original_capture_acceptance_changed=False,physical_size_validated=False,control_authorized=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as stream:
        stream.write(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(reviewed=len(accepted),development_candidates=sum(r['candidate_annotation_eligible'] for r in accepted))))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
