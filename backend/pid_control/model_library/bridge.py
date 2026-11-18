"""Freeze a validated private adaptation for the existing experimental MPC."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import ConvexHull

from ..historical_adapter import HistoricalResponseAdapter, MeasurementAnchor
from .learning import adapted_model, match_models
from .storage import ModelLibrary


def _hull_constraints(points) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.unique(np.asarray(points, float), axis=0)
    center = points.mean(axis=0)
    _, singular, vectors = np.linalg.svd(points - center, full_matrices=False)
    rank = int(np.sum(singular > 1e-8))
    if rank == 2:
        equations = ConvexHull(points).equations
        return equations[:, :2], np.full(len(equations), -np.inf), -equations[:, 2]
    if rank == 1:
        axis = vectors[0]
        normal = np.array([-axis[1], axis[0]])
        projection = points @ axis
        return np.vstack((axis, normal)), np.array([projection.min(), center @ normal]), np.array([
            projection.max(), center @ normal])
    raise ValueError("nonconstant private flow support required")


class PrivateResponseAdapter(HistoricalResponseAdapter):
    def __init__(self, model, private_points, private_directions, *, reference, geometry, lineage: dict) -> None:
        super().__init__(dict(output_unit="candidate_axial_strip_px", quadratic=model.quadratic,
                              coefficients=model.coefficients, tau_s=model.tau_s, delay_s=model.delay_s),
                         model.support_points, model.measurement_domain)
        self.private_support = HistoricalResponseAdapter(dict(
            output_unit="candidate_axial_strip_px", quadratic=model.quadratic, coefficients=model.coefficients,
            tau_s=model.tau_s, delay_s=model.delay_s), private_points, model.measurement_domain)
        self.library_lineage = dict(lineage)
        self.private_points = np.asarray(private_points, float)
        self.source_model = model
        self.private_directions = np.asarray(private_directions, float)
        self.geometry = tuple(geometry)
        self.bind_reference(reference)

    def _anchor(self, anchor: MeasurementAnchor) -> None:
        super()._anchor(anchor)
        if not np.allclose((anchor.axial_um_per_px, anchor.width_um, anchor.depth_um), self.geometry,
                           rtol=0., atol=1e-10):
            raise ValueError("anchor geometry differs from private measurement context")

    def predict(self, anchor: MeasurementAnchor, q_after, elapsed_s: float | None = None) -> dict:
        result = super().predict(anchor, q_after)
        if elapsed_s is not None:
            if not math.isfinite(elapsed_s) or elapsed_s < 0:
                raise ValueError("finite nonnegative elapsed time required")
            k = -math.expm1(-max(elapsed_s - self.delay, 0.) / self.tau)
            initial = anchor.diameter(anchor.length_px)
            diameter = initial + (result["conditional_diameter_um"] - initial) * k
            result.update(conditional_diameter_um=diameter, predicted_length_px=anchor.length_for_target(diameter))
        return dict(result, elapsed_s=elapsed_s, prediction_space="conditional_diameter_fopdt")

    def bind_reference(self, reference) -> None:
        if not super().supports(reference) or not self.private_support.supports(reference):
            raise ValueError("reference flow outside shared/private observed geometry")
        self.reference = np.asarray(reference, float)

    def supports(self, q) -> bool:
        if not super().supports(q) or not self.private_support.supports(q):
            return False
        delta = np.asarray(q) - self.reference
        for directions in (np.asarray(self.source_model.excitation_vectors), self.private_directions):
            if np.linalg.norm(delta - delta @ np.linalg.pinv(directions) @ directions) > 1e-7:
                return False
        return True

    def support_constraints(self):
        shared = _hull_constraints(self.points)
        private = _hull_constraints(self.private_points)
        matrix, lower, upper = tuple(np.concatenate((a, b), axis=0) for a, b in zip(shared, private))
        for directions in (np.asarray(self.source_model.excitation_vectors), self.private_directions):
            _, singular, vectors = np.linalg.svd(directions, full_matrices=True)
            rank = int(np.sum(singular > 1e-8))
            normals = vectors[rank:]
            matrix = np.vstack((matrix, normals))
            value = normals @ self.reference
            lower = np.r_[lower, value]
            upper = np.r_[upper, value]
        # Shared hull, private hull and excitation can describe the same line.
        # SLSQP counts duplicate equalities as separate constraints, so retain
        # only an independent basis while preserving all inequalities.
        equal = np.isfinite(lower) & np.isfinite(upper) & (abs(lower - upper) < 1e-10)
        rows, values = [], []
        for row, value in zip(matrix[equal], lower[equal]):
            norm = np.linalg.norm(row)
            row, value = row / norm, value / norm
            if not rows or np.linalg.matrix_rank(np.vstack((*rows, row)), tol=1e-8) > len(rows):
                rows.append(row)
                values.append(value)
        if rows:
            return np.vstack((matrix[~equal], rows)), np.r_[lower[~equal], values], np.r_[upper[~equal], values]
        return matrix, lower, upper


def prepare_private_adapter(library: ModelLibrary, context_key: str):
    """Recompute qualification from immutable records, never trust a supplied pass flag."""
    context = library.context(context_key)
    records = library.experiments(context_key)
    models = library.models()
    report = match_models(models, context, records)
    snapshot = library.save_snapshot(context_key, report)
    if context.geometry is None:
        raise ValueError("explicit private scale and geometry required for conditional MPC")
    if report["status"] != "matched" or not report["validation"]["passed"]:
        raise ValueError(f"private model not ready: {report['status']}, {report['validation']['reason']}")
    selected = report["selected"]
    source = next(m for m in models if m.version == selected["version"])
    model = adapted_model(source, selected["scale"])
    adaptation = [r for r in records if r.record_id in report["adaptation_ids"]]
    points = np.unique(np.asarray([q for r in adaptation for q in (r.q_before, r.q_after)]), axis=0)
    directions = [np.asarray(r.q_after) - r.q_before for r in adaptation]
    adapter = PrivateResponseAdapter(model, points, directions, reference=adaptation[0].q_before,
        geometry=context.geometry, lineage=dict(
        context_key=context_key, chip_id=context.chip_id, shared_version=source.version,
        match_snapshot=snapshot, local_scale=selected["scale"],
        independent_validation=report["validation"], formal_mpc_qualified=False,
    ))
    return adapter, context, report


def create_private_controller(library: ModelLibrary, context_key: str, config, anchor: MeasurementAnchor,
                              sample_period_s: float, *, experiment_id: str,
                              experimental_authorized: bool, **kwargs):
    """No IO in the control cycle: freeze the slow model, retain the fast observer."""
    from ..predictive_feedback import PredictiveFeedbackController

    adapter, context, _ = prepare_private_adapter(library, context_key)
    adapter.bind_reference((anchor.q1, anchor.q2))
    if (anchor.measurement_domain != context.measurement_domain
            or not np.allclose((anchor.axial_um_per_px, anchor.width_um, anchor.depth_um), context.geometry,
                               rtol=0., atol=1e-10)
            or not adapter.supports((anchor.q1, anchor.q2))):
        raise ValueError("fresh anchor must match private measurement geometry and observed support")
    if any(key in kwargs for key in ("model_feedback", "enforce_model_support", "learned_residual", "response_path")):
        raise ValueError("private bridge owns model feedback/support; additional model corrections need validation")
    return PredictiveFeedbackController(
        config, adapter, anchor, sample_period_s, experiment_id=experiment_id,
        model_source=f"response-library:{adapter.library_lineage['match_snapshot']}",
        experimental_authorized=experimental_authorized, model_feedback=True,
        enforce_model_support=True, **kwargs,
    )


def promote_private_model(library: ModelLibrary, context_key: str) -> str:
    """Promote a new version; validation records stay held out and parents stay unchanged."""
    adapter, _, report = prepare_private_adapter(library, context_key)
    records = library.experiments(context_key)
    adaptation = [r for r in records if r.record_id in report["adaptation_ids"]]
    from dataclasses import replace

    parent = next(m for m in library.models() if m.version == report["selected"]["version"])
    # A promoted expert is intentionally local to the private chip's measured hull.
    model = replace(adapter.source_model, family=f"{parent.family}/private-calibrated",
                    support_points=tuple(map(tuple, np.unique(adapter.private_points, axis=0))),
                    training_ids=tuple(r.record_id for r in adaptation),
                    training_sessions=tuple(sorted({r.session_id for r in adaptation})),
                    training_chips=(library.context(context_key).chip_id,),
                    excitation_vectors=tuple(tuple(np.asarray(r.q_after) - r.q_before)
                                             for r in adaptation))
    library.add_experiments(adaptation)
    version = library.add_model(model)
    library.archive(dict(kind="private_model_promotion", version=version,
                         context_key=context_key, report_sha256=adapter.library_lineage["match_snapshot"],
                         independent_validation=report["validation"], control_authorized=False))
    return version
