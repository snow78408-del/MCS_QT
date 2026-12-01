"""Device-free synthetic survey exercise. Never writes to a real model library."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.orchestrator.chip_survey import SurveyConfig, make_survey_plan
from backend.orchestrator.chip_survey_runner import SurveyRunner


class SyntheticSurveyIO:
    def __init__(self, config: SurveyConfig, scenario: str):
        self.config, self.scenario = config, scenario
        self.now, self.origin, self.count = 100., 100., 0
        self.flows = (config.qc, config.qd)
        self.commands, self.events = [], []

    def clock(self): return self.now
    def check(self): pass
    def apply(self, qc, qd):
        sent = self.now
        self.now += .2
        self.origin = self.now
        self.flows = (qc, qd)
        self.commands.append(self.flows)
        return qc, qd, sent, self.now
    def observe(self):
        self.count += 1
        u = math.log(self.flows[0]/self.config.qc)/math.log(self.config.kc)
        v = math.log(self.flows[1]/self.config.qd)/math.log(self.config.kd)
        if self.scenario == "missing_region" and u > 1.5:
            return []
        diameter = 70.+4.*math.cos(math.pi*u)+2.*v
        if self.scenario == "history_dependent" and len(self.commands) >= 7 and .9 < u < 1.1:
            diameter += 12.
        if self.scenario == "persistent_drift":
            diameter += .4*(self.now-self.origin)
        diameter *= 1.+(.12 if self.count % 2 else -.12)
        return [dict(droplet_id=self.count, session_id="synthetic-survey-only", frame_id=self.count,
                     capture_monotonic=self.now, sample_start_monotonic=self.now-.001,
                     diameter_um=diameter, quality_valid=True)]
    def wait(self, seconds): self.now += seconds
    def save(self, event):
        if event["event"] == "model_frozen_before_validation": self.events.append(event)
    def progress(self, values): pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = SurveyConfig(qc=60., qd=20., qc_min=45., qc_max=80., qd_min=15., qd_max=25.,
                          usable_oil_ul=10000., usable_water_ul=5000., max_nodes=16,
                          max_session_seconds=10000.)
    reports = {}
    for scenario in ("multi_peak", "missing_region", "history_dependent", "persistent_drift"):
        plan = make_survey_plan(config, "synthetic-context-not-a-real-chip")
        io = SyntheticSurveyIO(config, scenario)
        result = SurveyRunner(plan, io).run()
        reports[scenario] = result
    split_config = replace(config, usable_oil_ul=900., usable_water_ul=900.)
    plan = make_survey_plan(split_config, "synthetic-context-not-a-real-chip")
    checkpoint, blocks = None, []
    for _ in range(20):
        io = SyntheticSurveyIO(split_config, "multi_peak")
        checkpoint = SurveyRunner(plan, io, checkpoint).run()
        blocks.append(dict(completed=len(checkpoint["records"]), delivery_upper_ul=checkpoint["delivery_upper_ul"]))
        if checkpoint["status"] == "complete": break
    else:
        raise RuntimeError("Synthetic campaign failed to complete within bounded refill blocks")
    assertions = dict(multi_peak_forward_nodes_passed=reports["multi_peak"]["summary"]["forward_validation_passed"],
        three_turns_preserved=len(reports["multi_peak"]["summary"]["extrema_candidates"]) == 3,
        missing_region_rejected=not reports["missing_region"]["summary"]["forward_validation_passed"],
        history_conflict_rejected=not reports["history_dependent"]["summary"]["forward_validation_passed"],
        persistent_drift_rejected=reports["persistent_drift"]["summary"]["stable_nodes"] == 0,
        split_campaign_completed=checkpoint["status"] == "complete",
        no_continuous_range_claimed=all(r["summary"]["continuous_reachable_range"] is None for r in reports.values()))
    payload = dict(synthetic_offline_only=True, control_success_rate_measured=False,
                   real_hardware_used=False, real_training_records_added=0,
                   assertions=assertions, scenarios=reports, refill_blocks=blocks,
                   config=asdict(config), note="Forward survey checks only; not real-chip or closed-loop MPC validation")
    (args.output/"summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(assertions=assertions, refill_blocks=blocks, output=str(args.output)), indent=2))
    return 0 if all(assertions.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
