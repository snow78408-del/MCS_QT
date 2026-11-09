from __future__ import annotations

from dataclasses import dataclass
import json
import hashlib
from types import SimpleNamespace
import time

import cv2
import numpy as np
import pytest

from backend.orchestrator.state import SystemState
from backend.vision.config import ChannelRegionConfig, DetectorConfig
from frontend.vision_tuning_store import VisionTuningSettingsStore
from tools import run_live_mpc_validation as entry


@pytest.fixture
def args(tmp_path):
    image = tmp_path / 'reviewed.png'
    assert cv2.imwrite(str(image), np.full((100, 300), 100, np.uint8))
    walls = {'source_image':image.name, 'walls':[
        dict(x1=.1,x2=.9,y1=.2,y2=.2), dict(x1=.1,x2=.9,y1=.6,y2=.6)]}
    (tmp_path/'walls.json').write_text(json.dumps(walls))
    (tmp_path/'profile.json').write_text(json.dumps(dict(generation_phase_mode='transverse_bounded',
        generation_phase_polarity='inverted',generation_phase_support_fraction=.12,
        generation_phase_intensity_scale=2.)))
    (tmp_path/'settings.json').write_text(json.dumps({'settings':dict(video_source='HIKROBOT:DIRECT:0',
        pump_port='COM3',pixel_to_micron=1.725,plant_id='simulation',chip_id='test',fluid_id='test',pump_model='mock',syringe_profile='mock')}))
    VisionTuningSettingsStore(tmp_path/'tuning.json').save(DetectorConfig(),ChannelRegionConfig())
    return entry.parser().parse_args(['--settings',str(tmp_path/'settings.json'),
        '--walls',str(tmp_path/'walls.json'),'--profile',str(tmp_path/'profile.json'),
        '--tuning',str(tmp_path/'tuning.json'),'--output',str(tmp_path/'output'),
        '--seconds','.01','--camera-only'])


def test_default_check_has_no_device_io_and_uses_reviewed_scale(args):
    def forbidden(**_):raise AssertionError('Device creation during check')
    result = entry.execute(args,vision_factory=forbidden,service_factory=forbidden,discover=forbidden)
    assert result['device_io'] is False
    assert result['derived_scale_um_per_px']==pytest.approx(1.25)
    assert not args.output.exists()


def test_unqualified_model_is_blocked_before_factories_or_discovery(args):
    args.live=True;args.camera_only=False
    def forbidden(**_):raise AssertionError('Device IO despite missing model')
    with pytest.raises(ValueError,match='MPC_BLOCKED'):
        entry.execute(args,vision_factory=forbidden,service_factory=forbidden,discover=forbidden)
    assert not args.output.exists()


def test_camera_only_applies_current_profile_and_stops_without_pump(args,monkeypatch):
    calls=[]
    class Vision:
        def __init__(self,**_):pass
        def __getattr__(self,name):return lambda *a,**k:calls.append((name,a,k))
    def fake_poll(vision,**kwargs):
        calls.append(('poll',(),kwargs));return dict(processed_frames_observed=4,mpc_executed=False)
    monkeypatch.setattr(entry,'poll',fake_poll)
    def forbidden(**_):raise AssertionError('Camera-only touched pump/service')
    args.live=True
    result=entry.execute(args,vision_factory=Vision,service_factory=forbidden,discover=forbidden)
    assert not result['mpc_executed']
    assert calls[-1][0]=='stop'
    applied=next(c for c in calls if c[0]=='apply_tuning_config')[1][0]
    assert applied.generation_phase_mode=='transverse_bounded'
    assert applied.generation_phase_intensity_scale==2.
    assert applied.generation_phase_polarity=='inverted'
    assert (args.output/'summary.json').is_file()


def test_recognition_error_stops_camera_and_preserves_error(args,monkeypatch):
    calls=[]
    class Vision:
        def __init__(self,**_):pass
        def __getattr__(self,name):return lambda *a,**k:calls.append(name)
    def fail(*a,**k):raise RuntimeError('recognition worker failed')
    monkeypatch.setattr(entry,'poll',fail);args.live=True
    with pytest.raises(RuntimeError,match='recognition worker failed'):
        entry.execute(args,vision_factory=Vision)
    assert calls[-1]=='stop'
    assert 'recognition worker failed' in (args.output/'summary.json').read_text()


def test_mpc_uses_original_lifecycle_and_stops_after_failure(args,monkeypatch):
    from test_mpc_controller import record
    (args.settings.parent/'model.json').write_text(json.dumps(record(channel_width_um=50.,channel_height_um=50.).to_dict()))
    args.model=args.settings.parent/'model.json';args.live=True;args.camera_only=False
    calls=[]
    class Vision:
        def __init__(self,**_):pass
        def __getattr__(self,name):return lambda *a,**k:None
    class Service:
        def __init__(self,**kwargs):
            pid=kwargs['pid_config'];assert (pid.q1_max,pid.q2_max,pid.total_flow_max,pid.max_flow_change_per_cycle)==(100,25,125,1)
        def configure(self,cfg):
            calls.append('configure');assert cfg.feedback_controller=='MPC';assert cfg.pump_port=='COM77';assert (cfg.initial_q1,cfg.initial_q2)==(50,20)
        def prepare_video(self):calls.append('prepare_video')
        def initialize_system(self):calls.append('initialize_system')
        def start(self):calls.append('start');raise RuntimeError('start failed after write')
        def stop(self):calls.append('stop')
        def get_snapshot(self):return SimpleNamespace(system_state=SystemState.STOPPED,safety={'stop_verified':True})
    with pytest.raises(RuntimeError,match='start failed'):
        entry.execute(args,vision_factory=Vision,service_factory=Service,
                      discover=lambda **_:SimpleNamespace(port='COM77'))
    assert calls==['configure','prepare_video','initialize_system','start','stop']


def test_poll_writes_live_source_identity_and_latency(tmp_path):
    @dataclass
    class Rec:
        frame_id:int=7
        capture_monotonic:float=0.
        hardware_frame_id:int=93
        recognition_latency_ms:float=4.
        current_frame_droplet_count:int=5
    class Vision:
        def get_snapshot(self):return Rec(capture_monotonic=time.monotonic())
    report=entry.poll(Vision(),output=tmp_path,seconds=.005,interval=.001)
    rows=[json.loads(s) for s in (tmp_path/'online_snapshots.ndjson').read_text().splitlines()]
    assert report['processed_frames_observed']==1
    assert rows[0]['recognition']['hardware_frame_id']==93
    assert rows[0]['recognition']['frame_id']==7
    assert rows[0]['recognition']['recognition_latency_ms']==4.
    assert rows[0]['recognition']['snapshot_age_s']<1.
    assert rows[0]['mpc_executed'] is False


def confirmed_walls(args):
    payload=entry.read(args.walls)
    source=args.walls.parent/payload['source_image']
    payload.update(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        manual_review_status='confirmed_by_user',reference_width_um=50.,reference_depth_um=50.)
    args.walls.write_text(json.dumps(payload))
    return payload


def test_unconfirmed_review_never_inherits_scale_authority(args):
    settings=entry.read(args.settings)
    settings['settings']['recognition_roi']={'scale_validated':True}
    args.settings.write_text(json.dumps(settings))
    _,roi,*_=entry.load_inputs(args)
    assert roi['scale_validated'] is False and roi['chip_depth_validated'] is False


def test_confirmed_hash_bound_geometry_grants_only_runtime_scale(args):
    confirmed_walls(args)
    _,roi,*_=entry.load_inputs(args)
    assert roi['scale_validated'] is True
    assert roi['chip_depth_validated'] is True
    assert roi['channel_width_um']==50


@pytest.mark.parametrize('change',['hash','width','depth'])
def test_reviewed_scale_rejects_tampering_and_wrong_geometry(args,change):
    payload=confirmed_walls(args)
    if change=='hash':payload['source_sha256']='0'*64
    elif change=='width':payload['reference_width_um']=60.
    else:payload['reference_depth_um']=100.
    args.walls.write_text(json.dumps(payload))
    with pytest.raises(ValueError,match='SHA256|geometry'):
        entry.load_inputs(args)


@pytest.mark.parametrize('owner,command_id,completed,ok,executed',[
    ('MPC',0,0.,False,False),('MPC',1,42.,False,False),
    ('PID',1,42.,True,False),('MPC',1,42.,True,True)])
def test_mpc_execution_requires_owner_and_completed_pump_transaction(tmp_path,owner,command_id,completed,ok,executed):
    @dataclass
    class Rec:
        frame_id:int=1
        capture_monotonic:float=0.
    @dataclass
    class Control:
        control_owner:str=owner
        command_id:int=0
        command_completed_monotonic:float=completed
    @dataclass
    class Pump:
        last_update_ok:bool=ok
    class Vision:
        def get_snapshot(self):return Rec(capture_monotonic=time.monotonic())
    class Service:
        def get_snapshot(self):return SimpleNamespace(system_state=SystemState.RUNNING,
            control=Control(owner,command_id,completed),pump_state=Pump(),safety={})
    result=entry.poll(Vision(),output=tmp_path,seconds=.003,interval=.001,service=Service())
    assert result['mpc_executed'] is executed
    assert json.loads((tmp_path/'latest.json').read_text())['mpc_executed'] is executed


@pytest.mark.parametrize('key,value',[('chip_id','other'),('syringe_profile','wrong')])
def test_mpc_identity_mismatch_blocks_before_device_creation(args,key,value):
    from test_mpc_controller import record
    settings=entry.read(args.settings)['settings'];settings[key]=value
    with pytest.raises(ValueError,match=key):
        entry.check_model(record(channel_width_um=50.,channel_height_um=50.).to_dict(),settings=settings,width_um=50.,depth_um=50.)


def test_mpc_geometry_mismatch_is_not_authorized_by_flag(args):
    from test_mpc_controller import record
    with pytest.raises(ValueError,match='channel_width_um'):
        entry.check_model(record().to_dict(),settings=entry.read(args.settings)['settings'],width_um=50.,depth_um=50.)


def test_conservative_budget_includes_initialization_and_transaction_time():
    assert entry.delivery_upper(10.,now=70.)==[100.5,25.5]

