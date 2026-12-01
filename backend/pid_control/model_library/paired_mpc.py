"""Matched offline identification, independent prediction and common MPC proposals."""
from __future__ import annotations

from collections import defaultdict
import math
from statistics import mean

import numpy as np

from . import differentiated_dynamics as dd
from .chip_specialization import _cohort, verify_model_version, verify_sequence_sources
from .trajectory_learning import RecordedSequence


def _paths(capture: RecordedSequence, through_s: float = math.inf) -> np.ndarray:
    points = [capture.initial_flow, *(event['flow'] for event in capture.inputs if event['at_s'] <= through_s)]
    return np.array([np.log([*before, *after]) for before, after in zip(points, points[1:])
                     if tuple(before) != tuple(after)]).reshape(-1, 4)


def local_structure_advice(shared: dict, calibration: list[RecordedSequence], through_s: float) -> dict:
    """Score only model families on nearby historical, held-chip changes."""
    verify_model_version(shared, dd.SHARED_SCHEMA)
    _cohort(calibration)
    if len({s.chip_group for s in calibration}) != 1:
        raise ValueError('one current chip required for local structure advice')
    history = [RecordedSequence(**row) for row in shared.get('training_sequences', [])]
    chip = calibration[0].chip_group
    if chip in shared['training_chips'] or any(s.chip_group == chip for s in history):
        raise ValueError('paired comparison requires a public framework built without the current chip')
    domain = calibration[0].measurement_domain, calibration[0].quality_scope
    evidence = dict(family_losses={}, supporting_chips=[], supporting_captures=[], source_versions={},
                    status='insufficient_compatible_local_history')
    if not history or any((s.measurement_domain, s.quality_scope) != domain for s in history):
        return evidence
    _cohort(history)
    if {s.source_session for s in history} & {s.source_session for s in calibration}:
        raise ValueError('historical and private calibration sessions must be disjoint')
    target = np.vstack([_paths(s, through_s) for s in calibration])
    if not len(target):
        return evidence

    local = defaultdict(list)
    for capture in history:
        paths = _paths(capture)
        if not len(paths):
            continue
        distance = float(np.min(np.linalg.norm(paths[:, None] - target, axis=2)))
        if distance <= .45:
            local[capture.chip_group].append((capture, math.exp(-.5 * (distance / .30)**2)))
    if len(local) < 2:
        return evidence

    verify_sequence_sources(history)
    losses = {}
    for model in shared['models']:
        config = dict(spec=model['spec'], basis_taus=model.get('basis_taus') or [])
        errors = []
        for donor, nearby in sorted(local.items()):
            training = [s for s in history if s.chip_group != donor]
            coefficients = dd._fit_shared(training, config)['mean']
            weighted = []
            for capture, weight in nearby:
                x, observed = dd.model_arrays(capture, config)
                weighted.append((float(np.mean((x @ coefficients - observed)**2)), weight))
            errors.append(sum(loss * w for loss, w in weighted) / sum(w for _, w in weighted))
        family = dd.structure_family(config)
        losses[family] = min(losses.get(family, math.inf), mean(errors))

    return dict(family_losses=losses, supporting_chips=sorted(local),
                supporting_captures=sorted(s.sequence_id for paths in local.values() for s, _ in paths),
                source_versions={s.sequence_id: s.version for s in history}, status='local_history_scored')


def compare(shared: dict, calibration: list[RecordedSequence], validation: list[RecordedSequence], *,
            through_s: float = 300., control: dict | None = None) -> dict:
    """Fit both arms once and reuse the same validation and MPC configuration."""
    _cohort(calibration)
    _cohort([*calibration, *validation])
    if not validation or any(s.chip_group != calibration[0].chip_group for s in validation):
        raise ValueError('independent validation on the same current chip is required')
    history = RecordedSequence(**control['history']) if control is not None else None
    if history is not None:
        _cohort([*calibration, *validation, history])
        if history.chip_group != calibration[0].chip_group or 'horizon_steps' not in control:
            raise ValueError('a separate current-chip planning prefix and common horizon are required')
    verify_sequence_sources([*calibration, *validation, *([history] if history is not None else [])])
    target = calibration[0]
    framework = dd.structural_transfer(shared, target.measurement_domain, target.quality_scope)
    if target.chip_group in shared['training_chips']:
        raise ValueError('paired comparison requires a public framework built without the current chip')
    advice = local_structure_advice(framework, calibration, through_s)

    arms = {}
    for arm, recommendation in (('private_only', None), ('public_structure', advice)):
        model = dd.specialize(framework, calibration, through_s=through_s, structure_advice=recommendation)
        fit = model['candidates'][model['selected_index']]
        assessment = dd.validate(model, validation)
        arms[arm] = dict(model=model, chosen=fit, independent_validation=assessment, proposal=None)

    # A paired control comparison must use the same admission checks in each arm.
    both_qualified = all(arm['independent_validation']['passed'] for arm in arms.values())
    if control is not None and both_qualified:
        context = {key: value for key, value in control.items() if key != 'history'}
        for arm in arms.values():
            arm['proposal'] = dd.propose(arm['model'], arm['independent_validation'], history, **context)

    return dict(schema='paired-private-dynamic-mpc-v1', framework_version=framework['version'],
                shared_version=shared['version'], calibration=[s.sequence_id for s in calibration],
                validation=[s.sequence_id for s in validation], structure_advice=advice, arms=arms,
                common_control_setup={k: v for k, v in control.items() if k != 'history'} if control is not None else None,
                control_status=('both_validated' if both_qualified else 'independent_response_not_validated'),
                control_authorized=False, hardware_operations=0)
