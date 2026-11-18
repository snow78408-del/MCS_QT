"""Explicit provenance, measurement definitions and immutable model versions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np

from ..historical_adapter import HistoricalResponseAdapter
from ...pump_hardware.invariants import q1_is_strictly_above_q2


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def valid_flows(q: tuple[float, float]) -> bool:
    # The 2026-11-12 scan update permits 30/20. Match the current pump service's
    # encoded-flow margin when admitting observations and generating plans.
    return (len(q) == 2 and all(math.isfinite(v) and v > 0 for v in q)
            and q1_is_strictly_above_q2(*q))


@dataclass(frozen=True)
class ChipContext:
    chip_id: str
    measurement_domain: str
    conditions: dict[str, str]
    # Required only for the conditional-diameter MPC bridge, never inferred.
    geometry: tuple[float, float, float] | None = None  # axial um/px, width um, depth um

    def __post_init__(self) -> None:
        if (not self.chip_id or not self.measurement_domain or not self.conditions
                or any(not isinstance(k, str) or not k or not isinstance(v, str) or not v
                       for k, v in self.conditions.items())):
            raise ValueError("chip, measurement domain and explicit condition labels required")
        if self.geometry is not None and (len(self.geometry) != 3
                or not all(math.isfinite(v) and v > 0 for v in self.geometry)):
            raise ValueError("positive scale, width and depth required")

    @property
    def key(self) -> str:
        return digest(asdict(self))


@dataclass(frozen=True)
class ResponseExperiment:
    record_id: str
    session_id: str
    chip_id: str | None
    measurement_domain: str
    conditions: dict[str, str]
    source: str
    source_sha256: str
    pump_status: str
    quality_accepted: bool
    role: str
    q_before: tuple[float, float]
    q_after: tuple[float, float]
    baseline_length_px: float
    times_s: tuple[float, ...]
    lengths_px: tuple[float | None, ...]
    admission_evidence: str

    def __post_init__(self) -> None:
        if (not all((self.record_id, self.session_id, self.measurement_domain, self.source,
                     self.admission_evidence)) or self.chip_id == ""
                or len(self.source_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.source_sha256)
                or self.pump_status not in {"verified_post_replacement", "pre_replacement", "unknown"}
                or type(self.quality_accepted) is not bool
                or self.role not in {"adaptation", "validation", "archive"}):
            raise ValueError("explicit experiment provenance, role and admission evidence required")
        # Reuse context validation without pretending historical chip identity is known.
        ChipContext(self.chip_id or "unresolved-historical-chip", self.measurement_domain, self.conditions)
        if (not valid_flows(self.q_before) or not valid_flows(self.q_after)
                or not math.isfinite(self.baseline_length_px) or self.baseline_length_px <= 0
                or not self.times_s or len(self.times_s) != len(self.lengths_px)
                or not all(math.isfinite(t) and t >= 0 for t in self.times_s)
                or any(b <= a for a, b in zip(self.times_s, self.times_s[1:]))
                or any(v is not None and (not math.isfinite(v) or v <= 0) for v in self.lengths_px)):
            raise ValueError("ordered response times, positive lengths and valid flow pairs required")

    @property
    def eligible(self) -> bool:
        return (self.pump_status == "verified_post_replacement" and self.quality_accepted
                and self.role != "archive" and any(v is not None for v in self.lengths_px))

    @classmethod
    def from_mapping(cls, data: dict) -> ResponseExperiment:
        return cls(**{**data, **{key: tuple(data[key]) for key in
                                  ("q_before", "q_after", "times_s", "lengths_px")}})


@dataclass(frozen=True)
class ResponseModel:
    family: str
    measurement_domain: str
    conditions: dict[str, str]
    quadratic: bool
    coefficients: tuple[float, ...]
    tau_s: float
    delay_s: float
    support_points: tuple[tuple[float, float], ...]
    training_ids: tuple[str, ...]
    training_sessions: tuple[str, ...]
    training_chips: tuple[str, ...]
    excitation_vectors: tuple[tuple[float, ...], ...]
    parent_version: str | None = None

    def __post_init__(self) -> None:
        ChipContext("model", self.measurement_domain, self.conditions)
        if (not self.family or not self.training_ids or not self.training_sessions
                or any(not value for value in (*self.training_ids, *self.training_sessions, *self.training_chips))
                or len(set(self.training_ids)) != len(self.training_ids)
                or not all(valid_flows(q) for q in self.support_points)):
            raise ValueError("model family, training lineage and admissible support required")
        self.adapter()
        vectors = np.asarray(self.excitation_vectors, float)
        if (vectors.ndim != 2 or vectors.shape[1] != 2
                or not np.isfinite(vectors).all() or not len(vectors)):
            raise ValueError("explicit finite training excitation vectors required")

    @property
    def version(self) -> str:
        return digest(asdict(self))

    def adapter(self) -> HistoricalResponseAdapter:
        return HistoricalResponseAdapter(dict(
            output_unit="candidate_axial_strip_px", quadratic=self.quadratic,
            coefficients=self.coefficients, tau_s=self.tau_s, delay_s=self.delay_s,
        ), self.support_points, self.measurement_domain)

    def supports_change(self, before, after) -> bool:
        adapter = self.adapter()
        if not adapter.supports(before) or not adapter.supports(after):
            return False
        # Raw actuator directions, not nonlinear basis rank. Different baseline
        # flows must not manufacture an unexcited second input direction.
        delta = np.asarray(after, float) - np.asarray(before, float)
        vectors = np.asarray(self.excitation_vectors)
        projected = delta @ np.linalg.pinv(vectors) @ vectors
        return bool(np.linalg.norm(delta - projected) <= 1e-7 * (1 + np.linalg.norm(delta)))

    @classmethod
    def from_mapping(cls, data: dict) -> ResponseModel:
        data = dict(data)
        for key in ("coefficients", "training_ids", "training_sessions", "training_chips"):
            data[key] = tuple(data[key])
        for key in ("support_points", "excitation_vectors"):
            data[key] = tuple(tuple(row) for row in data[key])
        return cls(**data)
