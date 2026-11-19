from __future__ import annotations
from dataclasses import replace
from types import SimpleNamespace
import threading,time
import numpy as np
import pytest
from backend.vision.online_observer import OnlineDropletObserver
from backend.vision.config import DetectorConfig
from tools.run_live_historical_mpc_trial import qualify


class FakePipeline:
    def __init__(self,cfg):self.index=0
    def configure_expected_diameter(self,*args):pass
    def process_frame(self,image,**kwargs):
        self.index+=1
        valid=bool(kwargs['current_wall_lines'])
        return SimpleNamespace(frame_index=self.index,detections=SimpleNamespace(
            equivalent_diameters_px=[60.,60.] if valid else [],diameter_valid=[True,True] if valid else [],
            plug_lengths_px=[90.,90.] if valid else []))


@pytest.fixture
def observer(tmp_path):
    image=np.random.default_rng(9).integers(30,100,(80,200),dtype=np.uint8)
    worker=OnlineDropletObserver(directory=tmp_path,detector_config=DetectorConfig(),walls=[{},{}],scale=1.,
        reference=image,reference_patch=[120,40,40,30],pipeline_factory=FakePipeline,recognition_backend='legacy')
    return worker,image


def test_source_wait_and_complete_period_are_required(observer):
    worker,image=observer;worker.set_workpoint(50.,20.,100.)
    for t in [99.,*np.arange(100.,120.3,.1)]:worker._process(float(t),int(t*100),image)
    periods=worker.periods()
    assert len(periods)==2
    assert all(p['complete'] and p['source_start']>=100. and p['max_source_gap_s']<.11 for p in periods)
    assert periods[0]['mean_um']==60.
    assert periods[0]['invalid_fraction']==0
    assert worker.snapshot()['formal_mpc_qualified'] is False


def test_workpoint_change_discards_previous_epoch(observer):
    worker,image=observer;worker.set_workpoint(50.,20.,100.)
    worker._process(100.,1,image);worker._process(110.,2,image)
    assert len(worker.periods())==1
    worker.set_workpoint(51.,20.,200.)
    worker._process(199.,3,image)
    assert worker.periods()==[]
    assert not worker.snapshot()['eligible_after_wait']


def test_latest_queue_is_bounded_and_frame_buffer_is_owned(observer):
    worker,image=observer
    for i in range(1,30):worker.submit(SimpleNamespace(image=image,hardware_frame_id=i,host_monotonic_timestamp=float(i)))
    assert worker._queue.qsize()==1 and worker.replaced==28
    _,hid,owned=worker._queue.get_nowait();image[:]=0
    assert hid==29 and owned.any()


def test_worker_exception_propagates_and_close_does_not_hang(observer):
    worker,image=observer
    def broken(*args):raise ValueError('decoder failure')
    worker._process=broken;worker.start()
    worker.submit(SimpleNamespace(image=image,hardware_frame_id=1,host_monotonic_timestamp=1.))
    worker._thread.join(timeout=2)
    with pytest.raises(RuntimeError,match='decoder failure'):worker.check()
    with pytest.raises(RuntimeError,match='decoder failure'):worker.close()


def periods():
    return [dict(index=i,epoch=1,q1=50.,q2=20.,complete=True,mean_um=70.+(.1 if i%2 else 0),
        invalid_fraction=0.,cv_percent=2.,valid_frames=30,mean_length_px=100.) for i in range(6)]


def test_qualified_baseline_allows_small_bounded_fluctuations():
    result=qualify(periods());assert result is not None
    assert result['independent_droplet_count'] is None
    assert result['formal_mpc_qualified'] is False


@pytest.mark.parametrize('cv,accepted', [(9., True), (10., True), (10.01, False)])
def test_experimental_baseline_uses_ten_percent_combined_cv_limit(cv, accepted):
    values=periods()
    for p in values:
        p.update(mean_um=70.,cv_percent=cv)
    result=qualify(values)
    assert (result is not None) is accepted
    if accepted:
        assert result['steady_cv_max_percent']==10.
        assert result['metrics']['combined_cv_percent']==pytest.approx(cv)


def test_control_uses_full_qualified_centre_instead_of_last_period():
    from tools.run_live_historical_mpc_trial import settled_control_input
    values=periods()
    values[-1]['mean_um']=70.5
    settled=qualify(values)
    item=settled_control_input(72.5,(50.,20.),settled,123)
    assert item.current_diameter_um==settled['metrics']['mean_um']
    assert item.current_diameter_um!=values[-1]['mean_um']
    assert item.measurement_noise_est==settled['metrics']['combined_cv_percent']
    assert item.frame_id==123


@pytest.mark.parametrize('historical_allowance', [None, 4.63, 30.])
def test_feedback_noise_uses_only_current_reviewed_window_scatter(historical_allowance):
    from tools.run_live_historical_mpc_trial import period_measurement_noise, settled_control_input

    values = [dict(p, mean_um=80., cv_percent=1., optical_error_allowance_um=historical_allowance)
              for p in periods()]
    assert period_measurement_noise(values[:1]) == pytest.approx(.8)
    assert period_measurement_noise([dict(values[0], cv_percent=None)]) is None
    values[-1]['cv_percent'] = 2.
    settled = qualify(values)
    item = settled_control_input(77., (50., 20.), settled, 123)
    assert item.measurement_mean_noise_um == pytest.approx(1.6)
    assert settled['periods'][-1]['optical_error_allowance_um'] == historical_allowance


def test_explicit_diagnostic_probe_preserves_original_hold_and_never_claims_pi():
    from tools.run_live_historical_mpc_trial import diagnostic_probe_on_hold
    from test_prediction_feedback import hybrid
    from test_commissioning_mpc import measurement
    from backend.pid_control.models import PIDCommand
    c=hybrid();item=measurement(current_diameter_um=70.)
    hold=PIDCommand(60.,22.,8.,0.,False,False,'hold')
    command=diagnostic_probe_on_hold(c,item,hold,enabled=True,transactions=0)
    assert (command.q1,command.q2)==(61.,22.)
    assert command.control_owner=='DIAGNOSTIC_RESPONSE'
    assert (hold.q1,hold.q2)==(60.,22.) and not command.target_feedforward_active
    assert diagnostic_probe_on_hold(c,item,hold,enabled=False,transactions=0) is hold
    assert diagnostic_probe_on_hold(c,item,hold,enabled=True,transactions=1) is hold
    assert diagnostic_probe_on_hold(c,replace(item,current_diameter_um=78.),hold,enabled=True,transactions=0) is hold
    assert diagnostic_probe_on_hold(c,item,replace(hold,freeze_feedback=True),enabled=True,transactions=0).freeze_feedback
    assert diagnostic_probe_on_hold(c,item,replace(hold,q1=60.5),enabled=True,transactions=0).q1==60.5
    c.adapter.supports=lambda q:False
    assert diagnostic_probe_on_hold(c,item,hold,enabled=True,transactions=0) is hold


@pytest.mark.parametrize('problem',['gap','invalid','cv','drift','epoch'])
def test_bad_online_periods_are_not_baseline(problem):
    values=periods()
    if problem=='gap':values[3]['complete']=False
    if problem=='invalid':values[3]['invalid_fraction']=.3
    if problem=='cv':values[3]['cv_percent']=30.
    if problem=='drift':
        for i,p in enumerate(values):p['mean_um']=60.+3*i
    if problem=='epoch':values[3]['epoch']=2
    assert qualify(values) is None



@pytest.fixture
def transaction_session(tmp_path):
    from tools.run_live_historical_mpc_trial import HistoricalTrialSession
    worker=object.__new__(HistoricalTrialSession)
    clock=[10.]
    worker._clock=lambda:clock[0]
    worker.output_dir=tmp_path
    worker._reader_stop=threading.Event()
    worker.plan={'flow_plan':{'q1_allowed_range_ul_min':[49.5,100.], 'q2_allowed_range_ul_min':[19.,25.],
                              'baseline_q1_ul_min':50., 'baseline_q2_ul_min':20.}}
    worker.adapter=SimpleNamespace(supports=lambda q:True)
    worker._delivery_last=10.;worker._delivery_ul=[218.,88.]
    worker._upper_rates=(51.5,20.5);worker.segment_records=[];worker.active_segment=None
    worker.controller=object();worker.transactions=0
    worker.sink=SimpleNamespace(observer=SimpleNamespace(snapshot=lambda:dict(valid=True)))
    worker._record=lambda event:None
    worker._record_command=lambda *args,**kwargs:None
    worker._write_json=lambda *args:None
    def update(*q):
        clock[0]+=2.
        return SimpleNamespace(ok=True,reason='',verified_q1=q[0],verified_q2=q[1])
    worker.pump=SimpleNamespace(update_flow_while_running=update,flow_from_channel_params_strict=lambda q:q)
    return worker,clock


def test_success_commits_candidate_and_charges_decrease_transaction_at_old_upper(transaction_session):
    worker,clock=transaction_session;candidate=object();evidence={}
    actual,completed=worker._apply_mpc_transaction(candidate,(50.,20.),(51.,20.),evidence)
    assert worker.controller is candidate and worker.transactions==1
    assert actual==(50.,20.) and completed==12.
    assert worker._delivery_ul==pytest.approx([218.+51.5*2/60,88.+20.5*2/60])
    assert worker._upper_rates==(50.5,20.5)
    assert evidence['transaction_committed'] is True
    assert worker.segment_records[-1]['label']=='mpc_transaction'
    assert worker.segment_records[-1]['rate_kind']=='transaction_budget_upper_not_physical_flow'


@pytest.mark.parametrize('latest',[None,dict(valid=False,reason='continuous_candidates_require_review'),dict(valid=False,reason='reviewed_measurement_stale')])
def test_unreviewed_or_stale_optics_prevents_pump_dispatch(transaction_session,latest):
    from tools.plant_flow_transient_capture import CaptureLifecycleError
    worker,clock=transaction_session
    worker.sink.observer.snapshot=lambda:latest
    worker.pump.update_flow_while_running=lambda *_:pytest.fail('Invalid feedback reached pump')
    old=worker.controller
    with pytest.raises(CaptureLifecycleError,match='Fresh reviewed optical feedback'):
        worker._apply_mpc_transaction(object(),(50.,20.),(51.,20.),{})
    assert worker.controller is old and worker.transactions==0 and clock[0]==10.
    assert worker.segment_records==[]


@pytest.mark.parametrize('outcome',['fail','stop','reader_stop','missing_readback'])
def test_failed_or_superseded_transaction_discards_controller_state(transaction_session,outcome):
    from tools.plant_flow_transient_capture import CaptureLifecycleError
    worker,clock=transaction_session;original=worker.controller
    def update(*q):
        clock[0]+=2.
        if outcome=='stop':(worker.output_dir/'STOP').write_text('stop')
        if outcome=='reader_stop':worker._reader_stop.set()
        return SimpleNamespace(ok=outcome!='fail',reason='test',verified_q1=None if outcome=='missing_readback' else q[0],verified_q2=q[1])
    worker.pump.update_flow_while_running=update
    with pytest.raises(CaptureLifecycleError):worker._apply_mpc_transaction(object(),(50.,20.),(51.,20.),{})
    assert worker.controller is original and worker.transactions==0
    assert worker._delivery_ul[0]>218.


def test_trial_plan_q2_minimum_is_checked_before_dispatch(transaction_session):
    from tools.plant_flow_transient_capture import CaptureLifecycleError
    worker,_=transaction_session
    worker.pump.update_flow_while_running=lambda *q:pytest.fail('out-of-plan write')
    with pytest.raises(CaptureLifecycleError,match='restricted domain'):
        worker._apply_mpc_transaction(object(),(50.,18.),(50.,19.),{})


def test_excessive_readback_quantization_does_not_commit_search_state(transaction_session):
    from tools.plant_flow_transient_capture import CaptureLifecycleError
    worker,_=transaction_session;original=worker.controller
    worker.pump.update_flow_while_running=lambda *q:SimpleNamespace(ok=True,reason='',verified_q1=52.,verified_q2=20.)
    with pytest.raises(CaptureLifecycleError):
        worker._apply_mpc_transaction(object(),(51.,20.),(50.,20.),{})
    assert worker.controller is original and worker.transactions==0


def test_explicit_phase_records_preserve_actual_q2(transaction_session):
    worker,clock=transaction_session
    worker._switch_phase('mpc_evaluate',50.,20.,20.)
    clock[0]+=2.
    row=worker._switch_phase('mpc_response_wait',51.,19.5,90.,transaction_completed_monotonic=12.)
    assert worker.segment_records[0]['observation_finished_monotonic']==12.
    assert row['q2_ul_min']==19.5 and row['label']=='mpc_response_wait'
    assert row['transaction_completed_monotonic']==12.


def test_latest_windows_reader_lock_is_observable_and_does_not_stop_recognition(observer,monkeypatch):
    from pathlib import Path
    worker,image=observer;blocked=threading.Event();published=threading.Event()
    original=Path.replace;attempts=[0]
    def replacement(path,target):
        if path.name=='online_latest.tmp.json':
            attempts[0]+=1
            if attempts[0]==1:
                blocked.set();raise PermissionError('latest reader owns file')
            result=original(path,target);published.set();return result
        return original(path,target)
    monkeypatch.setattr(Path,'replace',replacement)
    worker.start()
    worker.submit(SimpleNamespace(image=image,hardware_frame_id=1,host_monotonic_timestamp=1.))
    assert blocked.wait(2.)
    # Synchronize on the state update after replacement raises.
    deadline=time.monotonic()+2
    while worker.preview_publish_errors!=1 and time.monotonic()<deadline:
        threading.Event().wait(.001)
    worker.check()
    assert worker.snapshot()['preview_publish_errors']==1
    assert worker.summary()['preview_publish_errors']==1
    worker.submit(SimpleNamespace(image=image,hardware_frame_id=2,host_monotonic_timestamp=2.))
    assert published.wait(2.)
    worker.close()
    assert len((worker.directory/'online_measurements.ndjson').read_text().splitlines())==2
    assert worker.summary()['worker_failed'] is False


def test_committed_ndjson_write_failure_remains_fatal(observer,monkeypatch):
    from pathlib import Path
    worker,image=observer;original=Path.open
    class BrokenStream:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def write(self,*args):raise OSError('raw archive write failed')
        def flush(self):pass
    def opening(path,*args,**kwargs):
        return BrokenStream() if path.name=='online_measurements.ndjson' else original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',opening)
    worker.start();worker.submit(SimpleNamespace(image=image,hardware_frame_id=1,host_monotonic_timestamp=1.))
    worker._thread.join(timeout=2.)
    with pytest.raises(RuntimeError,match='raw archive write failed'):worker.check()
    with pytest.raises(RuntimeError,match='raw archive write failed'):worker.close()
    assert worker.summary()['worker_failed'] is True


def test_non_permission_status_io_failure_remains_fatal(observer,monkeypatch):
    from pathlib import Path
    worker,image=observer
    def failed(*args):raise OSError('disk failure')
    monkeypatch.setattr(Path,'replace',failed)
    worker.start();worker.submit(SimpleNamespace(image=image,hardware_frame_id=1,host_monotonic_timestamp=1.))
    worker._thread.join(timeout=2.)
    with pytest.raises(RuntimeError,match='disk failure'):worker.close()
    assert worker.preview_publish_errors==0


@pytest.mark.parametrize('report,code',[({'stop':None},4),({},4),({'stop':{'verified':True}},0)])
def test_null_stop_report_does_not_mask_original_failure(report,code):
    from tools.run_live_historical_mpc_trial import trial_exit_code
    assert trial_exit_code(report)==code


@pytest.mark.parametrize('available_seconds,expected', [(80., True), (40., False)])
def test_final_endpoint_requires_six_new_windows_even_after_hold(transaction_session, available_seconds, expected):
    worker, clock = transaction_session
    start = clock[0]
    origins = []
    saved = {}
    worker.args = SimpleNamespace(target_um=75.5)
    worker._wait_live = lambda duration: clock.__setitem__(0, clock[0]+duration)
    worker._verify_running = lambda: None
    worker._write_json = lambda name, payload: saved.update({name: payload})
    def current_periods():
        if clock[0]-start < 60.:
            return []
        return [dict(p, source_start=start+10*i, source_end=start+10*i+9.9)
                for i, p in enumerate(periods())]
    worker.sink = SimpleNamespace(observer=SimpleNamespace(
        set_workpoint=lambda *args: origins.append(args), periods=current_periods))
    result = worker._observe_final((50., 20.), start+available_seconds)
    assert (result is not None) == expected
    assert origins == [(50., 20., start)]
    assert saved['final_steady_observation.json']['qualified'] == expected
    assert saved['final_steady_observation.json']['physical_target_success'] is False
    assert worker.segment_records[-1]['label'] == 'final_steady_observation'


def test_restart_pressure_pulse_and_mixed_old_samples_cannot_be_feedback():
    from tools.run_live_historical_mpc_trial import settled_response
    values=[dict(p,source_start=200.+10*i) for i,p in enumerate(periods())]
    assert settled_response(values[:3],200.) is None
    assert settled_response(values,201.) is None
    assert settled_response(values,200.) is not None
    for p in values:p['mean_um']=60.+4*p['index']
    assert settled_response(values,200.) is None


def test_new_flow_is_withheld_without_room_for_restart_wait_and_steady_evidence():
    from tools.run_live_historical_mpc_trial import response_observation_fits
    assert response_observation_fits(120.,420.,90.)
    assert not response_observation_fits(180.,300.,90.)


def test_single_response_reuses_full_settled_response_not_a_second_minute():
    from tools.run_live_historical_mpc_trial import response_observation_fits
    assert response_observation_fits(220.,420.,90.,single_response=True)
    assert not response_observation_fits(270.,420.,90.,single_response=True)


def test_verified_response_endpoint_retains_original_source_windows(transaction_session):
    worker,clock=transaction_session
    worker.args=SimpleNamespace(target_um=72.5)
    captured={}
    worker._write_json=lambda name,value:captured.update({name:value})
    final={'periods':[{'window_start':1.}], 'metrics':{'mean_um':72.7}}
    worker._record_final_observation(final,(51.,20.),1.)
    saved=captured['final_steady_observation.json']
    assert saved['observation'] is final
    assert saved['qualified'] and saved['conditional_center_in_target_band']
    assert saved['physical_target_success'] is False


def test_remaining_volume_caps_are_independent_and_preserve_original_syringe_limit():
    from tools.run_live_historical_mpc_trial import usable_volume_limits
    assert usable_volume_limits((237.,94.),(223.,111.),200.)==[450.,195.]
    assert usable_volume_limits((237.,94.),(None,None),200.)==[900.,900.]
    assert usable_volume_limits((237.,94.),(1000.,1000.),200.)==[900.,900.]
    with pytest.raises(ValueError):usable_volume_limits((237.,94.),(223.,None),200.)
    with pytest.raises(ValueError):usable_volume_limits((237.,94.),(223.,111.),420.)


def test_response_assimilation_requires_actual_commit_and_happens_once(transaction_session):
    from test_prediction_feedback import hybrid
    from test_settled_response import window
    worker,_=transaction_session
    worker.controller=hybrid()
    before=window((60.,22.),75.,0.,1)
    after=window((61.,22.),75.13,155.,2)
    evidence=dict(source_window=before,verified_flows_ul_min=(61.,22.),
        transaction_started_monotonic=61.,transaction_completed_monotonic=65.,transaction_committed=False)
    with pytest.raises(ValueError):worker._assimilate_response(after,evidence,155.)
    evidence['transaction_committed']=True
    worker._assimilate_response(after,evidence,155.)
    assert evidence['settled_response']['anchor_updated']
    worker._assimilate_response(after,evidence,155.)
    assert worker.controller.anchor.q1==61.


def test_single_hold_trial_finishes_with_new_endpoint_inside_short_budget(transaction_session,monkeypatch):
    import tools.run_live_historical_mpc_trial as module
    from backend.pid_control.models import PIDCommand
    from test_settled_response import window
    worker,clock=transaction_session
    worker.args=SimpleNamespace(max_block_seconds=200.,width_um=50.,depth_um=50.,
        controller='prediction-feedback',target_um=72.5,experimental_authorized=True,single_response=True)
    worker.source_model='synthetic-only'
    worker.adapter=SimpleNamespace(domain='synthetic',delay=0.,tau=30.)
    worker._wait_live=lambda duration:clock.__setitem__(0,clock[0]+duration)
    worker._verify_running=lambda:None
    origins=[];saved={}
    worker._write_json=lambda name,value:saved.update({name:value})
    def current_periods():
        if not origins or clock[0]<origins[-1][2]+60.:
            return []
        return window(origins[-1][:2],70.,origins[-1][2],len(origins))['periods']
    worker.sink=SimpleNamespace(observer=SimpleNamespace(scale=1.5,
        set_workpoint=lambda *args:origins.append(args),periods=current_periods,
        snapshot=lambda:dict(valid=True,processed_frame_id=int(clock[0]*100))))
    class HoldingController:
        evidence={}
        def propose_input(self,item):
            return self,PIDCommand(item.current_q1,item.current_q2,item.target_diameter_um-item.current_diameter_um,
                0.,False,False,'synthetic hold')
    monkeypatch.setattr(module,'make_controller',lambda *a,**kw:HoldingController())
    worker._observe_final=lambda *a:pytest.fail('must reuse six new hold windows')
    worker._apply_mpc_transaction=lambda *a:pytest.fail('hold must not write hardware')
    worker._run_segments()
    assert worker.run_finished and worker.transactions==0
    assert saved['trial_result.json']['final_steady_qualified']
    final=saved['final_steady_observation.json']['observation']['periods']
    baseline=saved['live_baseline.json']['periods']
    assert final[0]['epoch']!=baseline[0]['epoch']
    assert final[0]['source_start']>baseline[-1]['source_end']
    assert clock[0]<210.


def test_search_budget_increases_with_transaction_count_and_reserves_quantization():
    from tools.run_live_historical_mpc_trial import trial_upper_rates,usable_volume_limits
    assert trial_upper_rates(6)[0]>trial_upper_rates(2)[0]
    assert trial_upper_rates(6)[1]==25.5
    # Old two-step reserve would admit this, six-step reserve must refuse.
    usable_volume_limits((0.,0.),(220.,120.),200.,2)
    with pytest.raises(ValueError):usable_volume_limits((0.,0.),(220.,120.),200.,6)


def test_live_search_route_learns_then_dispatches_measured_feedback_with_fresh_windows(transaction_session):
    from test_commissioning_mpc import controller
    from test_settled_response import window
    worker,clock=transaction_session
    worker.args=SimpleNamespace(max_block_seconds=720.,width_um=50.,depth_um=50.,
        controller='measured-search',target_um=70.5,experimental_authorized=True,
        single_response=False,max_search_moves=6)
    worker.adapter=controller().adapter;worker.source_model='synthetic-only'
    worker._wait_live=lambda duration:clock.__setitem__(0,clock[0]+duration)
    worker._verify_running=lambda:None
    origins=[];saved={}
    worker._write_json=lambda name,value:saved.update({name:value})
    def current_periods():
        if not origins or clock[0]<origins[-1][2]+60.:
            return []
        q1,q2,start=origins[-1]
        return window((q1,q2),75.-3.*(q1-50.),start,len(origins))['periods']
    worker.sink=SimpleNamespace(observer=SimpleNamespace(scale=1.5,
        set_workpoint=lambda *args:origins.append(args),periods=current_periods,
        snapshot=lambda:dict(valid=True,processed_frame_id=int(clock[0]*100))))
    worker._run_segments()
    result=saved['trial_result.json']
    assert result['transactions']==3 and result['diagnostic_transactions']==2
    assert result['final_steady_qualified']
    assert abs(result['final_metrics']['mean_um']-70.5)<=1.
    solves=saved['mpc_solves.json']['solves']
    actions=[r for r in solves if r['transaction_committed']]
    assert [r['command']['control_mode'] for r in actions]==[
        'MEASURED_EXPLORATION','MEASURED_EXPLORATION','MEASURED_FEEDBACK']
    assert all('settled_response' in r for r in actions)
    assert clock[0]<=730.


@pytest.mark.parametrize('transaction_limit',[2,None])
def test_predictive_live_route_dispatches_during_lag_and_uses_noisy_mean_feedback(transaction_session,transaction_limit):
    from test_commissioning_mpc import controller
    from test_settled_response import window
    from dataclasses import asdict
    from backend.optimization.wide_range import FlowDomain
    worker,clock=transaction_session
    worker.args=SimpleNamespace(max_block_seconds=420.,width_um=50.,depth_um=50.,
        controller='predictive-feedback',target_um=78. if transaction_limit else 70.,experimental_authorized=True,
        single_response=False,max_search_moves=transaction_limit)
    domain=FlowDomain(20.,200.,5.,25.,225.,1.)
    worker.plan['flow_plan'].update(experimental_domain=asdict(domain),historical_hull_limits_exploration=False,
        q1_allowed_range_ul_min=[20.,200.],q2_allowed_range_ul_min=[5.,25.],
        max_step_ul_min=1.,total_flow_max_ul_min=225.)
    worker.adapter=controller().adapter;worker.source_model='synthetic-only'
    worker._wait_live=lambda duration:clock.__setitem__(0,clock[0]+duration)
    worker._verify_running=lambda:None
    origins=[];saved={}
    worker._write_json=lambda name,value:saved.update({name:value})
    def current_periods():
        if not origins:return []
        q1,q2,start=origins[-1];count=int((clock[0]-start)//10)
        if count<=0:return []
        result=[]
        for i in range(max(0,count-12),count):
            p=window((q1,q2),75.,start+10*i,len(origins))['periods'][0]
            p['index']=i
            # Baseline passes; feedback after a command has a broad distribution.
            if len(origins)>1:p['cv_percent']=12.
            result.append(p)
        return result
    worker.sink=SimpleNamespace(observer=SimpleNamespace(scale=1.5,
        set_workpoint=lambda *args:origins.append(args),periods=current_periods,
        snapshot=lambda:dict(valid=True,processed_frame_id=int(clock[0]*100))))
    worker._run_segments()
    actions=[r for r in saved['mpc_solves.json']['solves'] if r['transaction_committed']]
    assert len(actions)==2 if transaction_limit else len(actions)>6
    assert actions[1]['transaction_completed_monotonic']-actions[0]['transaction_completed_monotonic']<40.
    assert len(worker.controller.history.records)==1+len(actions)
    assert actions[1]['feedback_window']['cv_percent']==12.
    assert actions[1]['proposed_controller']['last_feedback']['feedback_eligible']
    assert not saved['response_wait_policy.json']['fixed_90_second_command_wait']
    assert saved['trial_result.json']['transactions']==len(actions)


def test_new_domain_admits_40_20_and_commits_only_verified_readback(transaction_session):
    from dataclasses import asdict
    from backend.optimization.wide_range import FlowDomain
    worker,_=transaction_session
    worker.args=SimpleNamespace(controller='predictive-feedback')
    domain=FlowDomain(20.,200.,5.,25.,225.,1.)
    worker.plan['flow_plan'].update(experimental_domain=asdict(domain),historical_hull_limits_exploration=False,
        q1_allowed_range_ul_min=[20.,200.],q2_allowed_range_ul_min=[5.,25.],
        max_step_ul_min=1.,total_flow_max_ul_min=225.)
    worker.adapter.supports=lambda q:False
    committed=[]
    candidate=SimpleNamespace(commit_applied=lambda *args:committed.append(args))
    actual,completed=worker._apply_mpc_transaction(candidate,(40.,20.),(41.,20.),{})
    assert actual==(40.,20.)
    assert committed==[('transaction-1',completed,actual)]


@pytest.mark.parametrize('field,value',[
    ('max_step_ul_min',10.),('q1_allowed_range_ul_min',[1.,1000.]),
    ('total_flow_max_ul_min',1000.),('historical_hull_limits_exploration',True)])
def test_modified_execution_domain_is_rejected_before_any_pump_write(transaction_session,field,value):
    from dataclasses import asdict
    from backend.optimization.wide_range import FlowDomain
    worker,_=transaction_session
    worker.args=SimpleNamespace(controller='predictive-feedback')
    domain=FlowDomain(20.,200.,5.,25.,225.,1.)
    worker.plan['flow_plan'].update(experimental_domain=asdict(domain),historical_hull_limits_exploration=False,
        q1_allowed_range_ul_min=[20.,200.],q2_allowed_range_ul_min=[5.,25.],
        max_step_ul_min=1.,total_flow_max_ul_min=225.)
    worker.plan['flow_plan'][field]=value
    worker.pump.update_flow_while_running=lambda *q:pytest.fail('changed domain must not reach pump')
    with pytest.raises(ValueError,match='archived execution plan'):
        worker._apply_mpc_transaction(object(),(40.,20.),(41.,20.),{})


def test_uncapped_control_reserves_fluid_from_time_and_reachable_flows():
    from backend.optimization.wide_range import FlowDomain
    from tools.run_live_historical_mpc_trial import trial_delivery_reserve,usable_volume_limits
    domain=FlowDomain(20.,200.,5.,25.,225.,1.)
    shorter=trial_delivery_reserve(300.,None,domain)
    longer=trial_delivery_reserve(420.,None,domain)
    assert all(b>a for a,b in zip(shorter,longer))
    # This includes baseline, all physically possible10s command intervals,
    # final observation, quantization and an independent stop reserve.
    assert longer[0]>50.*420/60 and longer[1]>20.*420/60
    assert usable_volume_limits((304.,122.),(700.,300.),420.,None,domain)==[900.,412.]
    with pytest.raises(ValueError):usable_volume_limits((304.,122.),(10.,10.),420.,None,domain)
    with pytest.raises(ValueError):trial_delivery_reserve(420.,None,None)
