"""Generate randomized fill-block plans offline; never connect a device."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.orchestrator.random_survey import RandomSurveyConfig, delivery_budget, random_campaign
from tools.run_fixed_q2_survey import validate
from backend.vision.measurement_readiness import readiness_errors


def make_plans(template: dict, config: RandomSurveyConfig, context_key: str, output: Path,
               *, online_identification: dict | None = None) -> dict:
    campaign = random_campaign(config, context_key)
    plans = []
    for index, block in enumerate(campaign["blocks"]):
        plan = deepcopy(template)
        plan.update(block, private_context_key=context_key, capture_intent="measurement_survey",
                    session_id=f"random_{campaign['campaign_id'][:12]}_{index}")
        if online_identification is not None:
            plan.update(capture_intent='online_identification', online_recognition=dict(online_identification))
        flow = plan["flow_plan"]
        flow.update(baseline_q1_ul_min=config.reference_q1, baseline_q2_ul_min=config.q2, steps=[])
        # Preserve the operator's declared bounds, budget, step limit and fill.
        plan["capture_plan"]["output_directory"] = str(output / f"capture_{index:02d}")
        required = delivery_budget(block["identification_stages"], flow.get("transaction_budget_s", 60.))
        plans.append(dict(plan=plan, required_delivery_upper_ul=list(required),
                          preflight_gaps=validate(plan) + readiness_errors(plan)))
    return dict(campaign=campaign, blocks=plans, hardware_operations=0)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--context-key", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--targets", type=float, nargs="+")
    parser.add_argument("--range", type=float, nargs=2, default=[30., 90.], dest="bounds")
    parser.add_argument("--reference", type=float, default=60.)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument('--online-identification', action='store_true')
    parser.add_argument('--channel-width-um', type=float)
    parser.add_argument('--channel-depth-um', type=float)
    args = parser.parse_args(argv)
    config = RandomSurveyConfig(seed=args.seed, q1_min=args.bounds[0], q1_max=args.bounds[1],
                                reference_q1=args.reference, targets=tuple(args.targets or ()),
                                target_count=len(args.targets) if args.targets else 7)
    identification = (dict(enabled=True, feedback_control_enabled=False, data_status='pending_review',
        channel_width_um=args.channel_width_um, channel_depth_um=args.channel_depth_um)
        if args.online_identification else None)
    result = make_plans(json.loads(args.template.read_text(encoding="utf-8")), config, args.context_key, args.output,
                        online_identification=identification)
    args.output.mkdir(parents=True, exist_ok=False)
    for index, row in enumerate(result["blocks"]):
        (args.output/f"block_{index:02d}.json").write_text(json.dumps(row["plan"], ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output/"campaign.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(campaign_id=result["campaign"]["campaign_id"], target_order=result["campaign"]["target_order"],
                          block_preflight_gaps=[r["preflight_gaps"] for r in result["blocks"]], hardware_operations=0), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
