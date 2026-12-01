"""Describe measured chip response and the shared structures fitted to it."""
from __future__ import annotations

from statistics import median

import numpy as np

from ..pid_control.model_library.models import digest


def steady_trend(nodes: list[dict]) -> dict:
    """Use increasing settings on the same axis and keep duplicate stations together."""
    axes = []
    stable = [n for n in nodes if n["steady"] and n["mean_um"] is not None]
    for axis, fixed in (("q1", "q2"), ("q2", "q1")):
        by_fixed: dict[float, dict[float, list[float]]] = {}
        for n in stable:
            settings = by_fixed.setdefault(n[fixed], {})
            settings.setdefault(n[axis], []).append(n["mean_um"])
        comparisons = []
        for fixed_flow, settings in sorted(by_fixed.items()):
            values = [(flow, median(sizes)) for flow, sizes in sorted(settings.items())]
            for left, right in zip(values, values[1:]):
                comparisons.append(dict(start_flow=left[0], end_flow=right[0], fixed_flow=fixed_flow,
                                        change_um=right[1] - left[1]))
        signs = {np.sign(c["change_um"]) for c in comparisons if c["change_um"] != 0}
        trend = ("unobserved" if not comparisons else "increase" if signs == {1} else
                 "decrease" if signs == {-1} else "mixed" if signs else "flat")
        axes.append(dict(channel=axis, direction=trend, comparisons=comparisons))
    return dict(axes=axes, stable_nodes=len(stable))


def describe_dynamic_model(model: dict, sequences: list, source_archive_id: str | None = None) -> dict:
    """Summarize the frozen private selection without using validation observations."""
    from ..pid_control.model_library.differentiated_dynamics import arrays, DynamicsSpec

    changes = []
    for sequence in sequences:
        through = model["observed_through_s"]
        inputs = [event for event in sequence.inputs if event["at_s"] <= through]
        actual = tuple(inputs[-1]["flow"]) if inputs else sequence.initial_flow
        _, observed = arrays(sequence, DynamicsSpec(), through)
        changes.append(dict(sequence_id=sequence.sequence_id, from_flows=list(sequence.initial_flow),
                            final_flows=list(actual), input_changes=len(inputs), windows=len(observed),
                            final_relative_change=(float(np.expm1(np.median(observed[-3:])))
                                                   if len(observed) >= 3 else None)))
    structures = {}
    selected = model["candidates"][model["selected_index"]]
    for candidate in [selected, *model["candidates"]]:
        structure = dict(spec=candidate["spec"], basis_taus=candidate.get("basis_taus") or [])
        key = digest(structure)
        structures.setdefault(key, dict(**structure, selection_log_rmse=candidate["adaptation_score"]**.5,
                                         historical_log_rmse=model.get("historical_structure_scores", {}).get(key)))
    directions = np.asarray(model["excited_directions"], dtype=float)
    return dict(responses=changes, input_direction_rank=int(np.linalg.matrix_rank(directions)),
                input_flows=model["private_support_flows"], source_archive_id=source_archive_id,
                source_framework_version=model.get("structure_source_version") or model["parent_version"],
                selected=next(iter(structures.values())), candidates=list(structures.values()),
                parameter_source=model.get("parameter_source"), selection=model.get("selection"),
                local_structure_advice=model.get("local_structure_advice"))
