"""One fixed 80/20, 90/20 or 100/20 stage, 30s startup then 300s; --live for hardware."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.run_q2_lab_capture import LabRecorder, live
from tools.run_q1_response import ResponseSession, registration_patch
from tools.plant_flow_transient_capture import CaptureLifecycleError, declared, live_effective_config

PROFILES = {f"flow_scan_single_{q}_20_300s_20261105": q for q in (80, 90, 100)}


class SingleRecorder(LabRecorder):
    def full_rate(self, name: str, elapsed: float) -> bool:
        if name in ("S80", "S90", "S100"):
            return elapsed < 30 or 180 <= elapsed < 210 or 270 <= elapsed < 300
        return super().full_rate(name, elapsed)


class SingleScanSession(ResponseSession):
    def _run_segments(self) -> None:
        if not self._geometry_registered:
            raise CaptureLifecycleError("No current geometry registration")
        q1 = PROFILES[self.plan['flow_plan']['campaign_profile']]
        rates = (q1 + .5, 20.5)

        def reserve(duration: float) -> None:
            self._update_delivery()
            if any(used + rate * duration / 60 + rate + 10 > self._delivery_limit_ul
                   for used, rate in zip(self._delivery_ul, rates)):
                raise CaptureLifecycleError("Insufficient single-stage reserve")

        self._check_geometry()
        reserve(330.)
        self.sink.set_phase('fixed_startup', self._clock())
        self._record('fixed_startup_started')
        self._wait_segment(30.)
        self._record('fixed_startup_finished')
        reserve(300.)
        row = self._begin_segment(f'S{q1}', float(q1), 300.)
        self._wait_segment(300.)
        self._end_segment(row)
        self.run_finished = True


def validate(plan: dict) -> list[str]:
    errors = live.validate_session_plan(plan)
    flow = plan.get('flow_plan', {})
    q1 = PROFILES.get(flow.get('campaign_profile'))
    if q1 is None:
        return errors + ['Only fixed single80/20,90/20 or100/20 profiles permitted']
    expected = dict(label=f'S{q1}', q1_ul_min=float(q1), q2_ul_min=20., duration_s=300.)
    if (plan.get('identification_stages') != [expected]
            or (flow.get('baseline_q1_ul_min'), flow.get('baseline_q2_ul_min')) != (q1, 20)
            or flow.get('steps') != [] or 'stage_gates' in plan
            or plan.get('capture_plan', {}).get('raw_only') is True):
        errors.append('Fixed single300s stage, geometry and30s startup required')
    if (flow.get('q1_allowed_range_ul_min'), flow.get('q2_allowed_range_ul_min')) != ([q1-.5, q1+.5], [19.5, 20.5]):
        errors.append('Fixed tolerance bounds required')
    cap = flow.get('max_cumulative_delivery_each_ul')
    budget = (q1 + .5) * 6.5 + 10
    if (isinstance(cap, bool) or not isinstance(cap, (int, float))
            or not math.isfinite(cap) or not budget <= cap <= 900):
        errors.append('Cap must cover300s,30s startup,60s transaction reserve and10uL within900uL')
    for name in ('oil', 'water'):
        value = flow.get('usable_confirmed_ul', {}).get(name)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not isinstance(cap, (int, float)) or value < cap + 10):
            errors.append(f'Confirmed {name} volume insufficient')
    if (not Path(str(plan.get('geometry_reference_image', ''))).is_file()
            or len(plan.get('reference_walls', [])) != 2):
        errors.append('Current geometry reference required')
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    errors = validate(plan)
    output = Path(plan['capture_plan']['output_directory'])
    if output.exists():
        errors.append('Output exists; refuse overwrite')
    if shutil.disk_usage(output.parent).free < plan['capture_plan']['required_free_space_bytes']:
        errors.append('Insufficient storage')
    print(json.dumps(dict(preflight_gaps=errors, hardware_requested=args.live)), flush=True)
    if errors or not args.live:
        return 2 if errors else 0
    import cv2
    registration_patch(plan, cv2.imread(plan['geometry_reference_image'], 0))
    output.mkdir()
    sources = (Path(__file__), Path(__file__).with_name('run_q1_response.py'), args.plan)
    (output/'explicit_source_identity.json').write_text(json.dumps(
        {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}, indent=2), encoding='utf-8')
    a = plan['apparatus']
    serial = live.SerialConfig(port=a['pump_port'], address=a['pump_address'],
                               baudrate=a['pump_baudrate'], parity=a['pump_parity'])
    pump = live.PumpHardwareService(serial_config=serial, logger=lambda m: print(m, flush=True))
    camera = live.HikrobotCameraAdapter(logger=lambda m: print(m, flush=True))
    locks = [live.DeviceLock(live.normalize_port_key(serial.port)), live.DeviceLock(live.camera_lock_key(a['camera_unique_id']))]
    sink = SingleRecorder(directory=output, interval_s=1., walls=[])
    provenance = dict(directory=output/'provenance', effective=live_effective_config(
        plan=plan, strict_localization=declared(True, reason='fixed single-stage range scan'),
        wall_source='registered_same_chip_reference'))
    report = SingleScanSession(plan=plan, pump=pump, camera=camera, locks=locks, sink=sink,
        output_dir=output, log=lambda m: print(m, flush=True), provenance=provenance).run()
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return live.exit_code(report)


if __name__ == '__main__':
    raise SystemExit(main())
