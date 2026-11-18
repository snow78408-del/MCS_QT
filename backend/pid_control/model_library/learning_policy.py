"""Evidence-gated calibration and explicit reuse identities, for offline studies."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math

import numpy as np

from ..historical_adapter import flow_features
from .models import digest
from .offline_control import ORIGIN, Surrogate, calibrated_bank, initial_surrogates, update_posteriors
from .online_learning import CoefficientPosterior, LearningSettings


@dataclass(frozen=True)
class ReuseIdentity:
    chip_id: str
    setup_id: str
    fluid_batch: str
    measurement_domain: str
    geometry: tuple[float, float, float]

    def __post_init__(self) -> None:
        labels = (self.chip_id, self.setup_id, self.fluid_batch, self.measurement_domain)
        if (any(not isinstance(v, str) or not v.strip() for v in labels) or len(self.geometry) != 3
                or not all(math.isfinite(v) and v > 0 for v in self.geometry)):
            raise ValueError("explicit identity labels and positive geometry required")
        object.__setattr__(self, "geometry", tuple(float(v) for v in self.geometry))

    @property
    def reusable(self) -> bool:
        return not any(v.strip().lower() in {"unknown", "unrecorded", "unresolved"}
                       for v in (self.chip_id, self.setup_id, self.fluid_batch, self.measurement_domain))

    @property
    def key(self) -> str:
        return digest(asdict(self))


def learning_permission(curves: list[dict], *, measurement_valid: bool = True,
                        measurement_domain_matches: bool = True, input_history_known: bool = True) -> dict:
    """A curve contributes one input direction, never one per video frame."""
    if not all(type(v) is bool for v in (measurement_valid, measurement_domain_matches, input_history_known)):
        raise ValueError("explicit evidence flags required")
    if not (measurement_valid and measurement_domain_matches and input_history_known):
        return dict(mode="rejected", reason="untrusted_measurement_or_input_history", input_rank=0,
                    feature_rank=0, allow_amplitude=False, allow_independent_gains=False,
                    allow_curvature=False, timing_evidence_available=False, control_authorized=False)
    directions, features, timing = [], [], False
    identities = set()
    for curve in curves:
        key = curve.get("source_id", digest(curve))
        if not isinstance(key, str) or not key:
            raise ValueError("explicit diagnostic source identity required")
        if key in identities:
            raise ValueError("duplicate curves cannot increase learning evidence")
        identities.add(key)
        q = np.asarray(curve["q_after"], float)
        times = np.asarray(curve["times_s"], float)
        values = curve["log_lengths"]
        if (q.shape != (2,) or np.any(q <= 0) or not np.isfinite(q).all()
                or times.ndim != 1 or len(times) != len(values) or not len(times)
                or not np.isfinite(times).all() or times[0] < 0 or np.any(np.diff(times) <= 0)
                or any(v is not None and not math.isfinite(v) for v in values)):
            raise ValueError("finite ordered diagnostic curves required")
        observed = [v for v in values if v is not None]
        if not observed:
            continue
        directions.append(q - ORIGIN)
        features.append(flow_features(q, True) - flow_features(ORIGIN, True))
        timing |= len(observed) >= 3 and max(observed) - min(observed) > .02
    rank = int(np.linalg.matrix_rank(np.asarray(directions), tol=1e-8)) if directions else 0
    feature_rank = int(np.linalg.matrix_rank(np.asarray(features), tol=1e-8)) if features else 0
    linear_rank = int(np.linalg.matrix_rank(np.asarray(features)[:, :2], tol=1e-8)) if features else 0
    gains = rank == 2 and linear_rank == 2
    curvature = gains and feature_rank == 5 and len(features) >= 6
    mode = "curvature" if curvature else "linear_gains" if gains else "amplitude" if rank else "state_only"
    return dict(mode=mode, reason="observed_excitation", curves=len(features), input_rank=rank,
                feature_rank=feature_rank, allow_amplitude=rank > 0, allow_independent_gains=gains,
                allow_curvature=curvature, timing_evidence_available=bool(timing),
                timing_parameters_updated=False, control_authorized=False)


def state_learning_weights(unfinished_um: float, noise_um: float, *, valid: bool = True) -> dict:
    if (not math.isfinite(unfinished_um) or unfinished_um < 0 or not math.isfinite(noise_um) or noise_um <= 0
            or type(valid) is not bool):
        raise ValueError("finite pending response and positive observation scale required")
    if not valid:
        return dict(bias=0., transient=0., reason="measurement_unavailable")
    bias = noise_um ** 2 / (noise_um ** 2 + unfinished_um ** 2)
    return dict(bias=bias, transient=1. - bias, reason="causal_pending_response_allocation")


def gated_calibration(curves: list[dict], *, settings: LearningSettings | None = None) -> tuple[list[Surrogate], dict]:
    permission = learning_permission(curves)
    prior = initial_surrogates()
    if permission["mode"] == "state_only":
        return prior, permission
    if permission["mode"] == "amplitude":
        bank, _ = calibrated_bank(curves, "scalar", settings)
        return bank, permission
    if permission["allow_curvature"]:
        posteriors = [CoefficientPosterior(m.coefficients, settings) for m in prior]
        update_posteriors(prior, posteriors, curves)
        coefs = [p.mean for p in posteriors]
    else:
        posteriors = [CoefficientPosterior(m.coefficients[:2], settings) for m in prior]
        for curve in curves:
            delta = flow_features(curve["q_after"], True) - flow_features(ORIGIN, True)
            for model, posterior in zip(prior, posteriors):
                for elapsed, value in zip(curve["times_s"], curve["log_lengths"]):
                    if value is None:
                        continue
                    k = -math.expm1(-max(elapsed - model.delay_s, 0.) / model.tau_s)
                    remainder = float(k * delta[2:] @ model.coefficients[2:])
                    posterior.observe(k * delta[:2], value - remainder, curve_slots=len(curve["times_s"]))
        coefs = [np.r_[p.mean, m.coefficients[2:]] for p, m in zip(posteriors, prior)]
    bank = [Surrogate(tuple(c), m.tau_s, m.delay_s, m.restart_um, m.restart_tau_s) for m, c in zip(prior, coefs)]
    return bank, dict(permission, posterior_evidence=[p.evidence for p in posteriors])


class PrivateReuseCache:
    """Bounded parameter cache; observer state is intentionally never stored."""

    def __init__(self, *, capacity: int = 16) -> None:
        if type(capacity) is not int or not 1 <= capacity <= 64:
            raise ValueError("bounded private parameter-cache capacity required")
        self.capacity = capacity
        self._entries: dict[str, dict] = {}

    def get(self, identity: ReuseIdentity) -> dict | None:
        if not identity.reusable:
            return None
        entry = self._entries.get(identity.key)
        return copy.deepcopy(entry) if entry is not None and entry.get("bank") is not None else None

    def get_curves(self, identity: ReuseIdentity) -> list[dict]:
        if not identity.reusable:
            return []
        return copy.deepcopy(self._entries.get(identity.key, {}).get("curves", []))

    def record_curves(self, identity: ReuseIdentity, curves: list[dict]) -> bool:
        if not identity.reusable:
            return False
        permission = learning_permission(curves)
        if identity.key not in self._entries and len(self._entries) >= self.capacity:
            del self._entries[next(iter(self._entries))]
        self._entries[identity.key] = copy.deepcopy(dict(bank=None, curves=curves, permission=permission,
                                                        identity=asdict(identity)))
        return True

    def put(self, identity: ReuseIdentity, bank: list[Surrogate], curves: list[dict], permission: dict) -> bool:
        actual = learning_permission(curves)
        if (not identity.reusable or not permission.get("allow_independent_gains")
                or not actual["allow_independent_gains"]):
            return False
        self.record_curves(identity, curves)
        self._entries[identity.key] = copy.deepcopy(dict(bank=bank, curves=curves, permission=permission,
                                                        identity=asdict(identity)))
        return True

    def invalidate(self, identity: ReuseIdentity) -> bool:
        return self._entries.pop(identity.key, None) is not None
