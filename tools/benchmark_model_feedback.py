"""Device-free comparison: residual PI versus feedback-updated prediction model."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from backend.pid_control.predictive_feedback import PredictiveFeedbackController
from backend.pid_control.config import PIDConfig
from backend.pid_control.historical_adapter import HistoricalResponseAdapter,MeasurementAnchor
from backend.pid_control.models import PIDInput
from backend.pump_hardware.service import PumpHardwareService
from tools.offline_fluctuating_control import Case,read,simulate,write
from tools.refine_fluctuating_control import raw_controller


class ModelFeedbackController(PredictiveFeedbackController):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs,model_feedback=True)


def forecast_review(protocol: dict,before_type,output: Path) -> None:
    if output.exists():raise ValueError('refuse forecast audit overwrite')
    rows=[]
    for name,wave in protocol['waves'].items():
        periods=wave['periods']
        if len(periods)<=6:continue
        baseline=dict(periods=periods[:6],mean_length_px=float(np.mean([p['mean_length_px'] for p in periods[:6]])))
        adapter=HistoricalResponseAdapter(dict(output_unit='candidate_axial_strip_px',quadratic=True,
            coefficients=protocol['coefficients'],tau_s=30.,delay_s=0.),[[20,5],[100,5],[100,25],[50,25]],'recorded-fixed-flow-audit')
        anchor=MeasurementAnchor(50.,20.,baseline['mean_length_px'],50/33,50.,50.,adapter.domain,'first six recorded periods')
        encoder=object.__new__(PumpHardwareService)
        profiles=[encoder._default_channel_params_for_q(i+1,q) for i,q in enumerate((50.,20.))]
        def create(cls):
            c=cls(PIDConfig(q1_max=58.,total_flow_max=83.,max_flow_change_per_cycle=6.),adapter,anchor,10.,
                experiment_id=name,model_source='frozen historical curve',experimental_authorized=True,
                actuation_profiles=profiles,global_workpoint_search=True,use_mean_baseline=True)
            c.initialize_baseline(baseline,(50.,20.));return c
        controllers={'before':create(before_type),'after':create(ModelFeedbackController)}
        for p in periods[6:]:
            predictions={}
            for mode,c in controllers.items():
                start,end=p['window_start'],p['window_end']
                value=(c.predict_model_window(start,end) if getattr(c,'model_observer',None) is not None
                    else c.predict_window(start,end)+c.last_feedback.get('compensation_um',0.))
                predictions[mode]=dict(prediction_um=value,error_um=value-p['mean_um'])
                item=PIDInput(c.baseline_output,p['mean_um'],50.,20.,10.,p['index']+1,True,True,
                    droplet_count=p['valid_frames'],measurement_noise_est=p['cv_percent'])
                candidate,cmd=c.propose_at(item,window_start=start,window_end=end,decision_at=end)
                if cmd.freeze_feedback:raise ValueError(cmd.reason)
                # Recorded flow remains 50/20. No counterfactual action is
                # committed; future observations belong to this real history.
                controllers[mode]=candidate
            rows.append(dict(source=name,window_end=p['window_end'],measured_um=p['mean_um'],**predictions))
    write(output,dict(hardware_requested=False,control_counterfactual=False,
        protocol='first six source periods initialize; each next window forecast before observing it; real fixed-flow history retained',
        periods=rows,mean_abs_error_um={m:float(np.mean([abs(r[m]['error_um']) for r in rows])) for m in ('before','after')}))


def run(args) -> None:
    def forbidden(*a,**k):raise AssertionError('hardware construction forbidden')
    PumpHardwareService.__init__=forbidden
    before=raw_controller(args.baseline_source)
    protocol=read(args.previous/'paired_final/protocol.json')
    if not args.output.exists():
        args.output.mkdir(parents=True)
        write(args.output/'protocol.json',dict(protocol,feedback_candidate='persistent bias plus decaying residual state; no PI flow addition',
            baseline_source_sha256=hashlib.sha256(args.baseline_source.read_bytes()).hexdigest(),
            fixed_observer_priors=dict(bias_walk_std_um_per_10s=.08,transient_stationary_std_um=.35),
            physical_performance_validated=False))
    frozen=read(args.output/'protocol.json')
    if frozen['baseline_source_sha256']!=hashlib.sha256(args.baseline_source.read_bytes()).hexdigest():
        raise ValueError('baseline source changed')
    if args.forecast_review:
        forecast_review(protocol,before,args.output/'recorded_forecast_review.json');return
    specs={r['name']:r for r in frozen['all_cases_declared_before_run']}
    for name in args.cases or list(specs):
        spec=specs[name];path=args.output/(name+'.json')
        if path.exists():raise ValueError('refuse case overwrite')
        case=Case(**spec['case']);wave=frozen['waves'][spec['wave_source']]
        old=(read(args.previous/'paired_final'/(name+'.json'))['after'] if args.reuse_baseline
            else simulate(before,case,wave,frozen['coefficients']))
        new=simulate(ModelFeedbackController,case,wave,frozen['coefficients'])
        write(path,dict(name=name,split=spec['split'],before=old,after=new,
            baseline_evaluation='frozen deterministic paired_final trajectory' if args.reuse_baseline else 'repeated under same process environment',
            candidate_source_sha256=hashlib.sha256(Path('backend/pid_control/predictive_feedback.py').read_bytes()).hexdigest()))
        print(dict(name=name,mae=[old['late_mae_um'],new['late_mae_um']],
            band=[old['late_band_fraction'],new['late_band_fraction']],
            transactions=[old['transactions'],new['transactions']],
            failures=[old['failed_proposals'],new['failed_proposals']]),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('previous','baseline-source','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--cases',nargs='+');p.add_argument('--forecast-review',action='store_true')
    p.add_argument('--reuse-baseline',action='store_true',help='Reuse the identical deterministic prior-run trajectory; timing is then not paired')
    run(p.parse_args())
