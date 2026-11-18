"""Offline, whole-chip expert selection on a completed recorded training corpus."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.recorded_experts import ExpertPolicy, fit_expert_bank, replay_expert_gate
from backend.pid_control.model_library.session_corpus import read_json, sha256
from backend.pid_control.model_library.trajectory_learning import RecordedSequence


def score(rows, key):
    curves, chips = defaultdict(list),defaultdict(list)
    for row in rows:
        if row[key] is not None:
            curves[(row['chip_group'],row['sequence_id'])].append(row[key]**2)
    for (chip,_),errors in curves.items():
        chips[chip].append(float(np.mean(errors)))
    return math.sqrt(float(np.mean([np.mean(v) for v in chips.values()]))) if chips else None


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if not (args.training/'completion.json').is_file():
        raise ValueError('completed recorded training required')
    args.output.mkdir(parents=True,exist_ok=False)
    source=args.training/'sequences.json'
    sequences=[RecordedSequence(**s) for s in read_json(source)['sequences']]
    policy=ExpertPolicy()
    code=Path(__file__).resolve().parents[1]/'backend/pid_control/model_library/recorded_experts.py'
    frozen={str(p):sha256(p) for p in (source,Path(__file__),code)}
    protocol=dict(source_sha256=frozen,policy=asdict(policy),synthetic_samples=0,
        test_error_used_for_thresholds=False,source='recorded_experiments_only',control_authorized=False)
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf-8')
    rows,banks,rejected=[],[],[]
    cohorts=defaultdict(list)
    for sequence in sequences:
        cohorts[(sequence.measurement_domain,sequence.quality_scope)].append(sequence)
    for (domain,quality),members in cohorts.items():
        for chip in sorted({s.chip_group for s in members}):
            training=[s for s in members if s.chip_group!=chip]
            if not training:
                rejected.append(dict(chip=chip,domain=domain,reason='no_other_chip_expert'))
                continue
            bank=fit_expert_bank(training)
            banks.append(bank)
            for sequence in members:
                if sequence.chip_group==chip:
                    rows.extend(replay_expert_gate(sequence,bank,policy))
    summaries=[]
    for domain,quality in sorted(cohorts):
        for horizon in (10.,30.,60.):
            selected=[r for r in rows if r['measurement_domain']==domain and r['quality_scope']==quality
                      and r['horizon_s']==horizon and r['error'] is not None]
            if not selected:
                continue
            summaries.append(dict(domain=domain,quality_scope=quality,horizon_s=horizon,
                log_rmse=score(selected,'error'),persistence_log_rmse=score(selected,'persistence_error'),
                predictions=len(selected),selected_expert_predictions=sum(r['selected_expert'] is not None for r in selected),
                reasons=dict(Counter(r['reason'] for r in selected))))
    final=[fit_expert_bank(members) for members in cohorts.values()]
    result=dict(summary=summaries,predictions=rows,fold_banks=banks,final_banks=final,rejected=rejected,
                averaged_expert_predictions=False,control_authorized=False)
    for name,h in frozen.items():
        if sha256(Path(name))!=h:
            raise ValueError('expert evaluation source changed')
    (args.output/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (args.output/'completion.json').write_text(json.dumps(dict(predictions=len(rows),banks=len(final),source_unchanged=True,
        control_authorized=False))+'\n',encoding='utf-8')
    print(json.dumps(summaries,indent=2),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
