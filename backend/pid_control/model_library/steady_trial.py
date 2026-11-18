"""Explicit experimental use of a source-bound steady private candidate.

Timing is supplied as a trial assumption. This path does not grant formal
calibration or independent optical/dynamic qualification.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np

from ...vision.review_dataset import sha256
from ..predictive_feedback import PredictiveFeedbackController
from .models import digest, valid_flows
from .steady_specialization import flow_coordinate, predict


class SteadyTrialAdapter:
    def __init__(self, archive: dict, context, *, tau_s: float, delay_s: float) -> None:
        model = archive['model']
        if (model.get('schema') != 'private-steady-specialization-v1'
                or model['generation'] != digest({k: v for k, v in model.items() if k != 'generation'})
                or model['chip'] != context.chip_id or model['measurement_domain'] != context.measurement_domain
                or model.get('control_axis') != 0 or archive.get('context_key') != context.key
                or not math.isfinite(tau_s) or tau_s <= 0
                or not math.isfinite(delay_s) or delay_s < 0):
            raise ValueError('Source-bound fixed-Q2 private model and explicit timing assumptions required')
        required = {s for record in model['training_records'] for s in record['source_sha256']}
        files = archive['source_files']
        if any(s not in files or sha256(Path(files[s])) != s for s in required):
            raise ValueError('Private trial original changed or unavailable')
        self.model = copy.deepcopy(model)
        self.points = np.array([r['flow'] for r in model['training_records']], float)
        self.private_points = self.points.copy()
        self.domain = context.measurement_domain
        self.reference = self.points[-1].copy()
        self.tau, self.delay = float(tau_s), float(delay_s)
        self.quadratic = False
        self.coefficients = np.zeros(2)
        self.library_lineage = dict(context_key=context.key, chip_id=context.chip_id,
            private_version=model['generation'], shared_version=model['framework_generation'],
            match_snapshot=model['generation'], model_family=model['schema'],
            experimental_steady_prior=True, dynamics_status='explicit_unidentified_timing_assumption',
            tau_assumed_s=self.tau, delay_assumed_s=self.delay,
            independent_validation=dict(passed=False), formal_mpc_qualified=False)

    def supports(self, flow) -> bool:
        if not valid_flows(tuple(flow)):
            return False
        try:
            value = flow_coordinate(self.model, flow)
        except ValueError:
            return False
        return bool(self.points[:, 0].min() <= value <= self.points[:, 0].max())

    def bind_reference(self, flow) -> None:
        if not self.supports(flow):
            raise ValueError('Trial start outside private observed support')
        self.reference = np.asarray(flow, float)

    def support_constraints(self):
        return np.eye(2), self.points.min(axis=0), self.points.max(axis=0)

    def predict(self, anchor, flow) -> dict:
        if anchor.measurement_domain != self.domain or not self.supports(flow):
            raise ValueError('Trial prediction outside the private measurement domain')
        baseline, _ = predict(self.model, flow_coordinate(self.model, (anchor.q1, anchor.q2)))
        value, _ = predict(self.model, flow_coordinate(self.model, flow))
        length = anchor.length_px * value / baseline
        return dict(predicted_length_px=length, conditional_diameter_um=anchor.diameter(length),
            physical_scale_verified=False, control_authorized=False)


class SteadyTrialMPCController(PredictiveFeedbackController):
    def _historical_static_diameter(self, flows) -> float:
        return self.adapter.predict(self.anchor, flows)['conditional_diameter_um']

    def static_gradient(self, flows) -> np.ndarray:
        q = np.asarray(flows, float)
        low, high = self.adapter.points[:, 0].min(), self.adapter.points[:, 0].max()
        left, right = max(low, q[0] - 1e-4), min(high, q[0] + 1e-4)
        if right <= left:
            raise ValueError('Private trial requires nonzero observed input span')
        slope = (self.static_diameter((right, q[1])) - self.static_diameter((left, q[1]))) / (right - left)
        return np.array([slope, 0.])

    @property
    def evidence(self) -> dict:
        result = super().evidence
        result.pop('formula_coefficients', None)
        result.update(private_steady_model=self.adapter.model['generation'],
            static_formula='frozen private shape-preserving L/W curve anchored to fresh baseline',
            dynamics_status='explicit_unidentified_timing_assumption',
            independent_dynamic_validation=False, physical_accuracy_validated=False)
        return result
