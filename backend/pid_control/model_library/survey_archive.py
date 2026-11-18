"""Measured survey evidence can be shared without promoting rejected diameters."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .storage import ModelLibrary


def archive_reviewed_survey(library: ModelLibrary, *, context_key: str, manifest: dict) -> str:
    library.context(context_key)
    if (
        manifest.get("schema") != "reviewed-survey-evidence-v1"
        or manifest.get("measurement_accepted") is not False
        or manifest.get("training_eligible") is not False
        or manifest.get("control_authorized") is not False
        or manifest.get("pump_status") != "verified_post_replacement"
        or manifest.get("flow_direction") not in ("right_to_left", "left_to_right")
        or not manifest.get("sources")
        or not manifest.get("sessions")
        or not manifest.get("reference_annotations")
    ):
        raise ValueError("reviewed raw evidence and explicit rejected diameter qualifications required")
    for source in manifest["sources"]:
        path = Path(source["path"])
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError("survey archive source missing or changed")
    return library.archive(
        dict(
            kind="reviewed_survey_evidence",
            context_key=context_key,
            manifest=manifest,
            training_permissions=dict(
                optical_annotation_research=True, diameter_response_models=False, formal_control=False
            ),
            measurement_accepted=False,
            training_eligible=False,
            control_authorized=False,
        )
    )
