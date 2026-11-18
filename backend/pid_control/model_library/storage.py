"""Transactional offline library; call from workers, never from the Qt control tick."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
from typing import Iterator

import numpy as np

from ...runtime_paths import user_data_dir
from .models import ChipContext, ResponseExperiment, ResponseModel, canonical, digest


class ModelLibrary:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else user_data_dir() / "models" / "response_library.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1):
                raise ValueError("unsupported response-library schema")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS contexts (key TEXT PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS experiments (
                    scope TEXT NOT NULL, id TEXT NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY(scope,id));
                CREATE TABLE IF NOT EXISTS models (version TEXT PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS archives (id TEXT PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS snapshots (
                    version TEXT PRIMARY KEY, context_key TEXT NOT NULL, payload TEXT NOT NULL);
                PRAGMA user_version=1;
            """)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10.)
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _immutable(db, table: str, key: str, payload: dict) -> None:
        # Table names are internal constants; external IDs are always parameters.
        column = "version" if table in {"models", "snapshots"} else "key" if table == "contexts" else "id"
        value = canonical(payload)
        old = db.execute(f"SELECT payload FROM {table} WHERE {column}=?", (key,)).fetchone()
        if old and old[0] != value:
            raise ValueError(f"immutable {table} identity conflict: {key}")
        if not old:
            db.execute(f"INSERT INTO {table}({column},payload) VALUES(?,?)", (key, value))

    def create_private(self, context: ChipContext) -> str:
        with self._connect() as db:
            self._immutable(db, "contexts", context.key, asdict(context))
        return context.key

    def context(self, key: str) -> ChipContext:
        with self._connect() as db:
            row = db.execute("SELECT payload FROM contexts WHERE key=?", (key,)).fetchone()
        if row is None:
            raise ValueError("unknown private context")
        data = json.loads(row[0])
        if data["geometry"] is not None:
            data["geometry"] = tuple(data["geometry"])
        return ChipContext(**data)

    def contexts(self) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT key,payload FROM contexts ORDER BY key").fetchall()
        return [dict(context_key=key, **json.loads(payload)) for key, payload in rows]

    def add_experiments(self, records: list[ResponseExperiment], *, context_key: str | None = None) -> None:
        context = self.context(context_key) if context_key else None
        scope = context_key or "shared"
        with self._connect() as db:
            for record in records:
                if context and (record.chip_id != context.chip_id
                        or record.measurement_domain != context.measurement_domain
                        or record.conditions != context.conditions):
                    raise ValueError("private experiment chip/domain/conditions mismatch")
                payload = canonical(asdict(record))
                old = db.execute("SELECT payload FROM experiments WHERE scope=? AND id=?",
                                 (scope, record.record_id)).fetchone()
                if old and old[0] != payload:
                    raise ValueError("experiment identity conflict; archive a new record version")
                db.execute("INSERT OR IGNORE INTO experiments VALUES(?,?,?)", (scope, record.record_id, payload))

    def experiments(self, context_key: str | None = None) -> list[ResponseExperiment]:
        with self._connect() as db:
            rows = db.execute("SELECT payload FROM experiments WHERE scope=? ORDER BY id",
                              (context_key or "shared",)).fetchall()
        return [ResponseExperiment.from_mapping(json.loads(row[0])) for row in rows]

    def add_model(self, model: ResponseModel) -> str:
        records = {r.record_id: r for r in self.experiments()}
        training = [records.get(uid) for uid in model.training_ids]
        if any(r is None or not r.eligible or r.role != "adaptation" for r in training):
            raise ValueError("model training must reference admitted shared adaptation records")
        if (any(r.measurement_domain != model.measurement_domain or r.conditions != model.conditions for r in training)
                or set(model.training_sessions) != {r.session_id for r in training}
                or set(model.training_chips) != {r.chip_id for r in training if r.chip_id}):
            raise ValueError("model lineage or measurement context mismatch")
        points = np.unique(np.asarray([q for r in training for q in (r.q_before, r.q_after)]), axis=0)
        declared = np.unique(np.asarray(model.support_points), axis=0)
        excitation = np.asarray([np.asarray(r.q_after) - r.q_before for r in training])
        if (points.shape != declared.shape or not np.allclose(points, declared, rtol=0., atol=1e-10)
                or excitation.shape != np.asarray(model.excitation_vectors).shape
                or not np.allclose(excitation, model.excitation_vectors, rtol=0., atol=1e-10)):
            raise ValueError("model support and excitation must come from its actual training records")
        with self._connect() as db:
            if model.parent_version is not None:
                row = db.execute("SELECT payload FROM models WHERE version=?", (model.parent_version,)).fetchone()
                if row is None:
                    raise ValueError("unknown parent model version")
                parent = ResponseModel.from_mapping(json.loads(row[0]))
                if parent.conditions != model.conditions or parent.measurement_domain != model.measurement_domain:
                    raise ValueError("parent measurement/condition mismatch")
            self._immutable(db, "models", model.version, asdict(model))
        return model.version

    def models(self) -> list[ResponseModel]:
        with self._connect() as db:
            rows = db.execute("SELECT payload FROM models ORDER BY version").fetchall()
        return [ResponseModel.from_mapping(json.loads(row[0])) for row in rows]

    def archive(self, payload: dict) -> str:
        key = digest(payload)
        with self._connect() as db:
            self._immutable(db, "archives", key, payload)
        return key

    def archives(self, context_key: str | None = None) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT id,payload FROM archives ORDER BY id").fetchall()
        values = [dict(archive_id=key, **json.loads(payload)) for key, payload in rows]
        return [row for row in values if context_key is None or row.get("context_key") == context_key]

    def save_snapshot(self, context_key: str, payload: dict) -> str:
        self.context(context_key)
        key = digest(payload)
        value = canonical(payload)
        with self._connect() as db:
            db.execute("INSERT OR IGNORE INTO snapshots VALUES(?,?,?)", (key, context_key, value))
            old = db.execute("SELECT context_key,payload FROM snapshots WHERE version=?", (key,)).fetchone()
            if old != (context_key, value):
                raise ValueError("snapshot context conflict")
        return key

    def summary(self) -> dict:
        with self._connect() as db:
            counts = {table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                      for table in ("contexts", "experiments", "models", "archives", "snapshots")}
        records = self.experiments()
        from .daily_identity import records_fingerprint
        fingerprint = records_fingerprint(records)
        archived = self.archives()
        daily = [a for a in archived if a.get("kind") == "operator_daily_chip_grouping"
                 and a.get("source_records_sha256") == fingerprint]
        sequences = [a["sequence"] for a in archived if a.get("kind") == "recorded_training_sequence"]
        return dict(counts, shared_records=len(records), shared_eligible=sum(r.eligible for r in records),
                    known_historical_chips=len({r.chip_id for r in records if r.chip_id}),
                    operator_daily_groupings=[dict(version=a["version"], policy=a["policy"], **a["summary"]) for a in daily],
                    recorded_source_sessions=sum(a.get("kind") == "recorded_session_dataset" for a in archived),
                    recorded_training_sequence_views=len(sequences),
                    recorded_training_source_sessions=len({s["source_session"] for s in sequences}),
                    recorded_research_model_versions=sum(a.get("kind") == "recorded_research_model" for a in archived),
                    recorded_static_dataset_versions=sum(a.get("kind") == "recorded_static_dataset" for a in archived),
                    reviewed_survey_evidence_versions=sum(a.get('kind') == 'reviewed_survey_evidence' for a in archived),
                    reviewed_survey_source_sessions=len({s['session'] for a in archived
                        if a.get('kind') == 'reviewed_survey_evidence' for s in a['manifest']['sessions']}),
                    counterfactual_survey_studies=sum(a.get('kind') == 'counterfactual_survey_study' for a in archived),
                    control_authorized=False)
