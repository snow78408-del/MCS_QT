"""Private data feedback into a new, non-controlling shared generator version."""
from __future__ import annotations

from copy import deepcopy

from .chip_specialization import train_shared_framework, verify_model_version, verify_sequence_sources
from .controlled_dynamics import DynamicsSpec
from .models import digest
from .trajectory_learning import RecordedSequence


def evolve_framework(parent: dict, shared_sequences: list[RecordedSequence],
                     private_sequences: list[RecordedSequence], *,
                     reserved_validation_sessions: tuple[str, ...] = ()) -> dict:
    """Relearn priors and dynamics ranking, retaining chip identities and history.

    Records are admitted measurements, not the fitted private model parameters.
    Data used for a still-active independent test stays outside shared training.
    This pure function returns a new version; it never replaces running models.
    """
    if parent.get("schema") == "shared-chip-dynamic-framework-v2":
        from .differentiated_dynamics import train_framework as train
        schema = "shared-chip-dynamic-framework-v2"
    else:
        train = train_shared_framework
        schema = "shared-chip-dynamic-framework-v1"
    verify_model_version(parent, schema)
    original = {s.sequence_id: s for s in shared_sequences}
    if (len(original) != len(shared_sequences)
            or {s.sequence_id: s.version for s in shared_sequences} != parent["source_versions"]):
        raise ValueError("complete unchanged parent training records required for evolution")
    if any(not isinstance(s, str) or not s for s in reserved_validation_sessions):
        raise ValueError("explicit reserved validation session identities required")
    reserved = set(parent.get("reserved_validation_sessions", ())) | set(reserved_validation_sessions)
    if reserved & set(parent["training_sessions"]):
        raise ValueError("reserved validation already used in parent training")
    if not private_sequences:
        raise ValueError("private measurement records required for feedback")
    admitted, deferred, duplicates = [], [], []
    seen = dict(original)
    sessions = {s.source_session for s in shared_sequences}
    for sequence in private_sequences:
        if sequence.source_session in reserved:
            deferred.append(dict(sequence_id=sequence.sequence_id, reason="reserved_independent_validation"))
            continue
        if ((sequence.measurement_domain, sequence.quality_scope)
                != (parent["measurement_domain"], parent["quality_scope"])):
            deferred.append(dict(sequence_id=sequence.sequence_id, reason="different_measurement_or_quality_cohort"))
            continue
        if sequence.sequence_id in seen:
            if seen[sequence.sequence_id].version != sequence.version:
                raise ValueError("feedback record identity changed; use an explicit new source version")
            duplicates.append(sequence.sequence_id)
            continue
        if sequence.source_session in sessions:
            raise ValueError("another view of an existing capture cannot add training weight")
        admitted.append(sequence)
        seen[sequence.sequence_id] = sequence
        sessions.add(sequence.source_session)
    evidence = dict(parent_version=parent["version"], added_ids=[s.sequence_id for s in admitted],
                    deferred=deferred, duplicate_ids=duplicates,
                    training_data_kind="admitted_private_measurements_with_chip_identity",
                    existing_chip_models_modified=False, shared_direct_mpc_supported=False,
                    control_authorized=False)
    if not admitted:
        return dict(framework=deepcopy(parent), feedback=evidence, changed=False)
    combined = [*shared_sequences, *admitted]
    if schema == "shared-chip-dynamic-framework-v2":
        child = train(combined, feature_configs=[dict(spec=m['spec'],basis_taus=m.get('basis_taus',[])) for m in parent['models']])
    else:
        child = train(combined, [DynamicsSpec(**m["spec"]) for m in parent["models"]])
    child.pop("version")
    child.update(parent_version=parent["version"], generation=parent.get("generation", 0) + 1,
                 reserved_validation_sessions=sorted(reserved),
                 private_feedback_ids=[s.sequence_id for s in admitted], feedback=digest(evidence))
    child["version"] = digest(child)
    return dict(framework=child, feedback=evidence, changed=True)


def evolve_from_sources(parent: dict, shared_sequences: list[RecordedSequence],
                        private_sequences: list[RecordedSequence], **kwargs) -> dict:
    """Worker-side file verification before pure feedback/retraining."""
    verify_sequence_sources([*shared_sequences, *private_sequences])
    return evolve_framework(parent, shared_sequences, private_sequences, **kwargs)
