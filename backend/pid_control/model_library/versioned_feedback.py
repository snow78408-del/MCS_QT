"""Validate original evidence and decide whether a successor may be promoted."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
import math
import re
from statistics import mean
from typing import Mapping, Sequence

from backend.pump_hardware.invariants import q1_is_strictly_above_q2


class EvidenceQuality(str, Enum):
    QUALIFIED_RESPONSE = "qualified_response"
    CONFIRMED_INSTABILITY = "confirmed_instability"
    MEASUREMENT_UNRESOLVED = "measurement_unresolved"


@dataclass(frozen=True)
class OriginalEvidence:
    chip_id: str
    source_sha256: str
    metrology_version: str
    flow: tuple[float, float]
    quality: EvidenceQuality
    axial_lw: float | None = None

    def __post_init__(self) -> None:
        if (not self.chip_id.strip() or not self.metrology_version.strip()
                or not re.fullmatch(r"[0-9a-f]{64}", self.source_sha256)):
            raise ValueError("A chip identity, source SHA-256 and metrology version are required")
        if (len(self.flow) != 2 or not all(math.isfinite(q) and q > 0 for q in self.flow)
                or not q1_is_strictly_above_q2(*self.flow)):
            raise ValueError("A safe readback flow pair is required")
        if not isinstance(self.quality, EvidenceQuality):
            raise ValueError("An explicit original evidence quality classification is required")
        if self.quality is EvidenceQuality.QUALIFIED_RESPONSE:
            if self.axial_lw is None or not math.isfinite(self.axial_lw) or self.axial_lw <= 0:
                raise ValueError("A qualified response needs a positive original axial measurement")
        elif self.axial_lw is not None:
            raise ValueError("Instability and unresolved evidence cannot carry a response")


def assemble_feedback(
    originals: Sequence[OriginalEvidence], *, metrology_version: str, held_out_chips: Sequence[str],
) -> list[dict]:
    """One chip contribution per flow and evidence stream, with equal chip weights."""
    seen: dict[tuple[str, str, tuple[float, float]], OriginalEvidence] = {}
    for evidence in originals:
        if type(evidence) is not OriginalEvidence:
            raise TypeError("Only original evidence is accepted")
        if evidence.chip_id in held_out_chips or evidence.metrology_version != metrology_version:
            raise ValueError("Feedback conflicts with the frozen holdout or metrology")
        key = (evidence.chip_id, evidence.source_sha256, evidence.flow)
        if seen.setdefault(key, evidence) != evidence:
            raise ValueError("Conflicting classifications for the same source")
    flows = defaultdict(lambda: defaultdict(list))
    for evidence in seen.values():
        flows[evidence.flow][evidence.chip_id].append(evidence)
    result = []
    for flow, chips in sorted(flows.items()):
        responses = []
        counts = {quality.value: [] for quality in EvidenceQuality}
        for records in chips.values():
            valid = [row.axial_lw for row in records if row.axial_lw is not None]
            if valid:
                responses.append(mean(valid))
            for quality in EvidenceQuality:
                counts[quality.value].append(sum(r.quality is quality for r in records) / len(records))
        result.append(dict(flow=flow, evidence_chips=sorted(chips), response_chips=len(responses),
                           axial_lw=mean(responses) if responses else None,
                           quality_fractions={quality: mean(parts) for quality, parts in counts.items()}))
    return result


def promotion_gate(
    *, parent_version: str, candidate_version: str, frozen_chips: Sequence[str],
    parent_losses: Mapping[str, float], candidate_losses: Mapping[str, float], tolerance: float,
) -> dict:
    """Gate every paired holdout chip using the same lower-is-better loss."""
    ids = set(frozen_chips)
    if (not parent_version or not candidate_version or parent_version == candidate_version
            or not ids or len(ids) != len(frozen_chips) or not math.isfinite(tolerance) or tolerance < 0):
        raise ValueError("Distinct versions, frozen chip identities and a valid tolerance are required")
    if set(parent_losses) != ids or set(candidate_losses) != ids:
        raise ValueError("Both versions must score every frozen group")
    if not all(math.isfinite(loss) for loss in (*parent_losses.values(), *candidate_losses.values())):
        raise ValueError("Complete finite losses must preserve missing-case penalties")
    deltas = {chip: candidate_losses[chip] - parent_losses[chip] for chip in sorted(ids)}
    regressed = [chip for chip, delta in deltas.items() if delta > tolerance + 1.e-12]
    promoted = not regressed
    return dict(parent_version=parent_version, candidate_version=candidate_version, promoted=promoted,
                active_version=candidate_version if promoted else parent_version,
                rollback_version=parent_version, tolerance=tolerance, regressed_chips=regressed,
                per_chip_loss_delta=deltas, worst_paired_delta=max(deltas.values()),
                parent_worst_loss=max(parent_losses.values()), candidate_worst_loss=max(candidate_losses.values()))
