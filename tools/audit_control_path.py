"""Audit archived control state commits without importing a device adapter."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.control_audit import control_report
from tools.offline_provenance import freeze, verify


def read(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def audit(session: Path, output: Path) -> dict:
    session, output = session.resolve(), output.resolve()
    if output == session or session in output.parents or output in session.parents:
        raise ValueError('Audit output must be separate from the source session')
    if output.exists():
        raise ValueError('Audit output already exists')
    solve_path = session / 'mpc_solves.json'
    solves = read(solve_path)['solves']
    paths = [solve_path, Path(__file__), Path(__file__).parents[1] / 'backend/pid_control/control_audit.py',
             Path(__file__).with_name('offline_provenance.py')]
    optional = {}
    for name in ('controller_runtime.json', 'controller_evidence.json', 'target_control_outcome.json',
                 'trial_result.json', 'session_plan.json'):
        path = session / name
        if path.is_file():
            optional[name] = read(path)
            paths.append(path)
    period_path = session / 'online/online_periods.ndjson'
    periods = None
    if period_path.is_file():
        periods = [json.loads(line) for line in period_path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        paths.append(period_path)
    runtime = optional.get('controller_runtime.json')
    if runtime is None:
        runtime = dict(actual_class=None, runtime_identity_recorded=False,
            reported_controller=(optional.get('controller_evidence.json') or {}).get('controller'),
            note='Archived labels cannot prove an exact runtime class or requested option')
    result = control_report(solves, runtime=runtime, periods=periods,
                            outcome=optional.get('target_control_outcome.json'))
    result.update(session=str(session), original_trial_result=optional.get('trial_result.json'),
        hardware_operations=0, physical_control_verified=False,
        new_chip_dynamic_identification=False)
    output.mkdir(parents=True, exist_ok=False)
    protocol = freeze(output, paths)
    with (output / 'cycles.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        if result['events']:
            writer = csv.DictWriter(stream, fieldnames=list(result['events'][0]))
            writer.writeheader()
            writer.writerows(result['events'])
    lines = ['# 控制通路只读审计', '', f'来源：{session}', '', '| 计数 | 结果 |', '|---|---:|']
    lines += [f'| {name} | {value if value is not None else "未记录"} |' for name, value in result['counts'].items()]
    lines += ['', '参数采用仅按实际提交状态计数；候选参数、拟合尝试和泵事务分别报告。',
              '旧日志缺失的类别与拟合尝试保留未知，不由命令行模式名推断。',
              '本报告未重新执行控制、核验原图测量精度或辨识新芯片动态。']
    (output / 'report_zh.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    verify(protocol)
    (output / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    (output / 'completion.json').write_text(json.dumps(dict(completed=True, hardware_operations=0)), encoding='utf-8')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.session, args.output)
    print(json.dumps(result['counts'], ensure_ascii=False))


if __name__ == '__main__':
    main()
