"""Print each archived daily chip's admitted scalar control slices."""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path
from tools.build_remeasured_private_models import late_nodes
from backend.pid_control.model_library.steady_specialization import task_key


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',type=Path,required=True)
    args=parser.parse_args()
    completion=json.loads((args.replay/'completion.json').read_text(encoding='utf-8'))
    result=[]
    for item in completion['days']:
        with gzip.open(item['frames_source'],'rt',encoding='utf-8') as stream:
            rows=[json.loads(line) for line in stream]
        tasks,_,excluded=late_nodes(item['day'],rows)
        result.append(dict(day=item['day'],slices=[dict(key=task_key(task),nodes=len(task)) for task in tasks],
            exclusions=excluded))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
