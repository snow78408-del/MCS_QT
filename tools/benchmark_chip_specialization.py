"""Whole-chip held-out specialization using admitted real recorded sequences."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.chip_specialization import (
    predict_chip, specialize_chip, train_shared_framework, validate_chip, verify_sequence_sources,
)
from backend.pid_control.model_library.trajectory_learning import RecordedSequence


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args=parser.parse_args(argv)
    rows=[RecordedSequence(**s) for s in json.loads(args.sequences.read_text(encoding="utf-8"))["sequences"]]
    source_hashes=verify_sequence_sources(rows)
    cohorts=defaultdict(list)
    for s in rows:
        cohorts[(s.measurement_domain,s.quality_scope)].append(s)
    args.output.mkdir(parents=True,exist_ok=False)
    def write(name,payload):
        with (args.output/name).open("x",encoding="utf-8") as stream:
            json.dump(payload,stream,ensure_ascii=False,indent=2,allow_nan=False)
    repo=Path(__file__).resolve().parents[1]
    code=[Path(__file__), *[repo/'backend/pid_control/model_library'/name for name in
        ('chip_specialization.py','controlled_dynamics.py','trajectory_learning.py','neural_prior.py','recorded_experts.py','models.py')]]
    code_hashes={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest() for p in code}
    for p in code:
        destination=args.output/'frozen_source'/p.relative_to(repo)
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes(p.read_bytes())
    write("protocol.json",dict(source=str(args.sequences),source_sha256=source_hashes,
        code_sha256=code_hashes,
        sequences_sha256=hashlib.sha256(args.sequences.read_bytes()).hexdigest(),
        partition="whole-chip outer leaveout; first two source-sorted private captures adapt, third validates, rest evaluate",
        chronology_proven=False,validation_selects_model=False,hardware_operations=0))
    folds=[];excluded=[]
    for (domain,quality),members in cohorts.items():
        chips=sorted({s.chip_group for s in members})
        if len(chips)<4:
            excluded.append(dict(domain=domain,quality_scope=quality,records=len(members),reason="four chips required for nested whole-chip evaluation"))
            continue
        framework=train_shared_framework(members)
        tag=hashlib.sha256((domain+quality).encode()).hexdigest()[:12]
        write(f"shared_{tag}.json",framework)
        for index,chip in enumerate(chips):
            shared=train_shared_framework([s for s in members if s.chip_group!=chip])
            private=sorted([s for s in members if s.chip_group==chip],key=lambda s:s.source_session)
            if len(private)<4:
                excluded.append(dict(chip=chip,reason="two adaptation, one validation and one query capture required"))
                continue
            model=specialize_chip(shared,private[:2])
            validation=validate_chip(model,private[2:3])
            predictions=[]
            for s in private[3:]:
                for t,value in zip(s.end_times_s,s.lengths_px):
                    if t<=s.baseline_end_s or value is None:continue
                    p=predict_chip(model,s,t,known_through_s=t)
                    truth=float(np.log(value/s.baseline_px))
                    predictions.append(dict(session=s.source_session,end_s=t,error=p["prediction_log_ratio"]-truth,
                        baseline_error=-truth,supported=p["model_supported"]))
            sessions=sorted({r["session"] for r in predictions})
            def rmse(key):
                return float(np.sqrt(np.mean([np.mean([r[key]**2 for r in predictions if r["session"]==s]) for s in sessions])))
            fold=dict(chip=chip,domain=domain,training_chips=shared["training_chips"],
                      adaptation_sessions=model["adaptation_sessions"],validation=validation,
                      query_sessions=sessions,query_log_rmse=rmse("error"),query_baseline_log_rmse=rmse("baseline_error"),
                      supported_windows=sum(r["supported"] for r in predictions),windows=len(predictions),
                      selected_spec=model["candidates"][0]["spec"],predictions=predictions)
            write(f"private_{tag}_{index}.json",dict(shared=shared,model=model,assessment=fold))
            folds.append(fold)
            print(json.dumps({k:v for k,v in fold.items() if k not in ("predictions","validation")}),flush=True)
    result=dict(folds=folds,excluded=excluded,raw_records=len(rows),evaluated_chips=len(folds),
                chip_balanced_query_log_rmse=float(np.sqrt(np.mean([f["query_log_rmse"]**2 for f in folds]))) if folds else None,
                chip_balanced_baseline_log_rmse=float(np.sqrt(np.mean([f["query_baseline_log_rmse"]**2 for f in folds]))) if folds else None,
                validation_passes=sum(f["validation"]["passed"] for f in folds),synthetic_training_samples=0,
                physical_size_validated=False,control_authorized=False,hardware_operations=0)
    write("results.json",result)
    if code_hashes!={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest() for p in code}:
        raise ValueError('training code changed during evaluation')
    write("completion.json",dict(completed=True,source_unchanged=source_hashes==verify_sequence_sources(rows),
                                 evaluated_chips=len(folds),hardware_operations=0))
    return 0


if __name__=="__main__":raise SystemExit(main())
