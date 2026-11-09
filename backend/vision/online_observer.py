"""Bounded online observer sharing a capture session's original camera packets."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict
import json
import math
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np

from .config import default_config
from .pipeline import VisionPipeline


class OnlineDropletObserver:
    def __init__(self, *, directory: Path, detector_config, walls: list[dict], scale: float,
                 reference: np.ndarray, reference_patch: list[int], pipeline_factory=VisionPipeline):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        cfg=default_config();cfg.detector=detector_config
        cfg.detector.measurement_mode='generation_plug'
        cfg.metrics.flow_axis='x'
        self.pipeline=pipeline_factory(cfg)
        self.pipeline.configure_expected_diameter(72.5,scale)
        self.walls=walls;self.scale=scale;self.shape=reference.shape
        x,y,w,h=reference_patch
        self.template=reference[y:y+h,x:x+w].copy();self.anchor=(x,y)
        if self.template.shape!=(h,w) or min(w,h)<20 or float(np.std(self.template))<1e-6:
            raise ValueError('Textured, valid static reference patch required')
        self._queue=queue.Queue(maxsize=1);self._stop=threading.Event();self._lock=threading.RLock()
        self._thread=None;self._error=None;self._latest=None;self._periods=deque(maxlen=48)
        self._epoch=0;self._not_before=math.inf;self._q=(50.,20.);self._bin=None
        self.preview_publish_errors=0;self.last_preview_error=None
        self.replaced=0;self.processed=0;self.last_submitted_stamp=0.;self.last_submitted_id=0

    def start(self):
        if self._thread is not None:raise RuntimeError('Observer already started')
        self._thread=threading.Thread(target=self._run,name='online-droplet-observer',daemon=True)
        self._thread.start()

    def set_workpoint(self,q1:float,q2:float,not_before:float):
        if not all(math.isfinite(v) and v>0 for v in (q1,q2,not_before)):
            raise ValueError('Finite positive workpoint and source deadline required')
        with self._lock:
            self._epoch+=1;self._q=(q1,q2);self._not_before=not_before;self._bin=None;self._periods.clear()

    def submit(self,packet):
        self.check()
        stamp=float(packet.host_monotonic_timestamp);hid=int(packet.hardware_frame_id)
        if stamp<=self.last_submitted_stamp or hid<=self.last_submitted_id:
            raise ValueError('Camera identity or time regressed')
        if packet.image.shape!=self.shape or packet.image.dtype!=np.uint8:
            raise ValueError('Camera format changed')
        self.last_submitted_stamp=stamp;self.last_submitted_id=hid
        item=(stamp,hid,packet.image.copy())
        try:self._queue.put_nowait(item)
        except queue.Full:
            try:self._queue.get_nowait();self.replaced+=1
            except queue.Empty:pass
            try:self._queue.put_nowait(item)
            except queue.Full:self.replaced+=1

    def check(self):
        if self._error is not None:raise RuntimeError(f'Online recognition worker failed: {self._error!r}') from self._error

    def snapshot(self):
        self.check()
        with self._lock:
            if self._latest is None:return None
            return dict(self._latest,preview_publish_errors=self.preview_publish_errors,last_preview_error=self.last_preview_error)

    def summary(self):
        with self._lock:
            return dict(processed_frames=self.processed,replaced_pending_frames=self.replaced,
                preview_publish_errors=self.preview_publish_errors,last_preview_error=self.last_preview_error,
                worker_failed=self._error is not None)

    def periods(self):
        self.check()
        with self._lock:return [dict(p) for p in self._periods]

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.)
            if self._thread.is_alive():raise RuntimeError('Online recognition worker did not stop')
        self.check()

    def _geometry(self,image):
        x,y=self.anchor;h,w=self.template.shape
        x0=max(0,x-4);y0=max(0,y-4)
        region=image[y0:min(image.shape[0],y+h+4),x0:min(image.shape[1],x+w+4)]
        _,score,_,(mx,my)=cv2.minMaxLoc(cv2.matchTemplate(region,self.template,cv2.TM_CCOEFF_NORMED))
        return bool(score>=.85 and abs(mx+x0-x)<=2 and abs(my+y0-y)<=2),float(score)

    def _process(self,stamp,hid,image):
        started=time.monotonic()
        with self._lock:epoch=self._epoch;q=self._q;not_before=self._not_before
        geometry_ok,correlation=self._geometry(image)
        result=self.pipeline.process_frame(image,timestamp=stamp,current_wall_lines=self.walls if geometry_ok else [],wall_rejection_reason='static reference shifted')
        diameters=[float(d)*self.scale for d,valid in zip(result.detections.equivalent_diameters_px,result.detections.diameter_valid) if valid and math.isfinite(d) and d>0]
        lengths=[float(v) for v in result.detections.plug_lengths_px]
        valid=bool(geometry_ok and diameters and len(diameters)==len(lengths))
        row=dict(capture_monotonic=stamp,hardware_frame_id=hid,processed_frame_id=result.frame_index,
            completed_monotonic=time.monotonic(),latency_ms=(time.monotonic()-stamp)*1000,
            processing_ms=(time.monotonic()-started)*1000,geometry_valid=geometry_ok,
            geometry_correlation=correlation,complete_candidate_count=len(diameters),
            conditional_diameters_um=diameters,lengths_px=lengths,valid=valid,
            reason='ok' if valid else 'geometry_invalid' if not geometry_ok else 'phase_or_completeness_unresolved',
            q1=q[0],q2=q[1],epoch=epoch,not_before=not_before if math.isfinite(not_before) else None,
            eligible_after_wait=stamp>=not_before,physical_accuracy_validated=False,
            formal_mpc_qualified=False,replaced_pending_frames=self.replaced,
            preview_publish_errors=self.preview_publish_errors,last_preview_error=self.last_preview_error)
        with self._lock:
            if epoch!=self._epoch:return row
            self.processed+=1;self._latest=row
            if stamp>=not_before:self._add_period(row,not_before)
        return row

    def _add_period(self,row,origin):
        index=int((row['capture_monotonic']-origin)//10)
        if self._bin is not None and index!=self._bin['index']:
            b=self._bin;n=b['valid_frames'];mean=b['sum']/n if n else None
            variance=max(0,b['squares']/n-mean*mean) if n else None
            self._periods.append(dict(index=b['index'],epoch=row['epoch'],q1=row['q1'],q2=row['q2'],
                window_start=origin+10*b['index'],window_end=origin+10*(b['index']+1),
                source_start=b['first'],source_end=b['last'],frames=b['frames'],valid_frames=n,
                invalid_fraction=1-n/b['frames'],mean_um=mean,
                cv_percent=100*math.sqrt(variance)/mean if mean else None,
                mean_length_px=b['length_sum']/n if n else None,max_source_gap_s=b['gap'],
                complete=bool(b['first']<=origin+10*b['index']+1 and b['last']>=origin+10*(b['index']+1)-1 and b['gap']<=.5 and b['frames']>=10)))
            self._bin=None
        if self._bin is None:self._bin=dict(index=index,first=row['capture_monotonic'],last=row['capture_monotonic'],frames=0,valid_frames=0,sum=0.,squares=0.,length_sum=0.,gap=0.)
        b=self._bin;b['gap']=max(b['gap'],row['capture_monotonic']-b['last']);b['last']=row['capture_monotonic'];b['frames']+=1
        if row['valid']:
            values=np.asarray(row['conditional_diameters_um']);b['valid_frames']+=1;b['sum']+=float(values.mean());b['squares']+=float(np.mean(values**2));b['length_sum']+=float(np.mean(row['lengths_px']))

    def _publish_latest(self,row):
        temporary=self.directory/'online_latest.tmp.json'
        temporary.write_text(json.dumps(row,allow_nan=False),encoding='utf-8')
        try:
            temporary.replace(self.directory/'online_latest.json')
        except PermissionError as exc:
            # Immutable NDJSON has already been committed. Windows readers may
            # briefly deny replacement of the disposable latest-status view.
            with self._lock:
                self.preview_publish_errors+=1;self.last_preview_error=repr(exc)

    def _run(self):
        try:
            with (self.directory/'online_measurements.ndjson').open('x',encoding='utf-8') as stream:
                while not self._stop.is_set():
                    try:item=self._queue.get(timeout=.2)
                    except queue.Empty:continue
                    row=self._process(*item)
                    stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
                    self._publish_latest(row)
        except BaseException as exc:self._error=exc;self._stop.set()
