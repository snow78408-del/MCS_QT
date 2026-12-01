"""Render paired offline control evidence without recomputing or selecting it."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    args=parser.parse_args()
    results=json.loads(args.results.read_text(encoding='utf-8'))
    names=list(results)
    labels={'recheck':'Held combinations','signed_restart':'Negative restart',
        'boundary':'Flow boundaries','historical_formula':'Historical formula'}
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    x=np.arange(len(names));width=.36
    for offset,method,label,color in [(-width/2,'baseline','Previous controller','#8b929a'),
                                      (width/2,'optimized','Optimized controller','#176a9a')]:
        axes[0,0].bar(x+offset,[results[n][method]['mean_late_mae_um'] for n in names],width,label=label,color=color)
        axes[0,1].bar(x+offset,[100*results[n][method]['mean_late_band_fraction'] for n in names],width,color=color)
    axes[0,0].set_ylabel('Late mean absolute error (conditional um)')
    axes[0,1].set_ylabel('Late period means inside +/-1 um (%)')
    for ax in axes[0]:
        ax.set_xticks(x,[labels[n] for n in names],rotation=15)
        ax.grid(axis='y',alpha=.2)
    axes[0,0].legend(frameon=False,fontsize=8)
    historical=results['historical_formula']
    for ax,index,target in [(axes[1,0],4,64.),(axes[1,1],5,63.)]:
        ax.axhspan(target-1,target+1,color='#73b47d',alpha=.18,label='Accepted zone')
        for method,label,color in [('baseline','Previous controller','#8b929a'),('optimized','Optimized controller','#176a9a')]:
            rows=historical[method]['cases'][index]['trajectory']
            ax.plot([r['time_s']-60 for r in rows],[r['measured_um'] for r in rows],label=label,color=color,lw=1.8)
        ax.set_title(f'Historical-formula simulated target {target:g} um')
        ax.set_xlabel('Elapsed control time (s)');ax.set_ylabel('Simulated measured mean (conditional um)')
        ax.grid(alpha=.2)
    fig.suptitle('OFFLINE CLOSED-LOOP COMPARISON — no real-device performance claim',fontsize=12)
    fig.savefig(args.results.parent/'paired_control_performance.png',dpi=160)
    plt.close(fig)
    lines=['# Offline control performance comparison','',
        'Synthetic trajectories, including historical-formula worlds. No device was accessed.',
        'Each method uses identical cases and660s wall-clock budget. No six-transaction or fluid score cutoff.',
        'Late means are measured over the final180s of each run; failed proposals terminate a run and remain failures.',
        'No-hit time is penalized as660s in the reported mean first-hit metric; it is not a real arrival.', '',
        '|Group|MAE before/after|Band fraction before/after|Hit cases before/after|Transactions before/after|',
        '|---|---|---|---|---|']
    for n in names:
        a,b=results[n]['baseline'],results[n]['optimized']
        lines.append(f"|{n}|{a['mean_late_mae_um']:.4f}/{b['mean_late_mae_um']:.4f}|"
            f"{a['mean_late_band_fraction']:.1%}/{b['mean_late_band_fraction']:.1%}|"
            f"{a['hit_cases']}/{b['hit_cases']}|{a['total_transactions']}/{b['total_transactions']}|")
    lines+=['','The660s scenarios include oil delivery exceeding900uL at high flows. Offline cost is reported; '
            'these traces are not approved single-refill hardware experiments.',
            'The optimized method is not better in every case or every metric. See complete JSON trajectories.',
            'Parameters were selected on declared training worlds; inspected holdout worlds remain development evidence.']
    (args.results.parent/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(args.results.parent/'paired_control_performance.png')


if __name__=='__main__':main()
