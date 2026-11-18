"""Immutable offline neural private snapshots with explicit reuse provenance."""
from __future__ import annotations

import copy
from dataclasses import asdict
import json
from pathlib import Path

from .learning_policy import ReuseIdentity
from .models import canonical, digest
from .neural_prior import GaussianBelief, NeuralPrior
from .physical_features import PhysicalContext
from .offline_control import MeasuredWindow, DOMAIN


class NeuralPrivateLibrary:
    def __init__(self, *, capacity: int = 16) -> None:
        if type(capacity) is not int or not 1 <= capacity <= 64:
            raise ValueError("bounded neural private cache required")
        self.capacity = capacity
        self._entries: dict[str, dict] = {}
        self.snapshots: list[dict] = []

    @staticmethod
    def key(identity: ReuseIdentity, context: PhysicalContext, prior: NeuralPrior) -> str:
        return digest(dict(identity=asdict(identity), physical_context=context.fingerprint, prior=prior.fingerprint))

    def restore(self, identity: ReuseIdentity, context: PhysicalContext, prior: NeuralPrior) -> tuple[GaussianBelief, list] | None:
        if not identity.reusable:
            return None
        item = self._entries.get(self.key(identity, context, prior))
        if item is None:
            return None
        evidence = item["posterior"]
        belief = GaussianBelief(evidence["mean"], evidence["covariance"], evidence["noise_variance"])
        belief.updates, belief.information_weight = evidence["updates"], evidence["information_weight"]
        return belief, copy.deepcopy(item["curves"])

    def remember(self, identity: ReuseIdentity, context: PhysicalContext, prior: NeuralPrior,
                 belief: GaussianBelief, curves: list[dict], *, measured_history: list[dict], changes: list[dict]) -> dict:
        source_ids = [c["source_id"] for c in curves]
        if len(set(source_ids)) != len(source_ids) or any(c["physical_context"] != context.fingerprint for c in curves):
            raise ValueError("unique curves in the same physical context required")
        for row in measured_history:
            if set(row) != {"measured", "flow", "at_s"}:
                raise ValueError("private adaptation history must contain only measured windows and committed inputs")
            MeasuredWindow(**row["measured"])
            if row["at_s"] != row["measured"]["start_s"] or not DOMAIN.contains(row["flow"]):
                raise ValueError("aligned private measurement and committed input history required")
        if len(belief.mean) != len(prior.mean):
            raise ValueError("private posterior feature dimension mismatch")
        kind = prior.payload["training_source_kind"]
        if any(c.get("source_kind") != kind or kind == "registered_experimental" and
               (c.get("post_replacement_registered") is not True or c.get("measurement_valid") is not True) for c in curves):
            raise ValueError("private curves must retain their admitted synthetic/experimental source domain")
        key = self.key(identity, context, prior)
        previous = self._entries.get(key)
        change_detected = any(c.get("kind") == "unexplained_response_change" for c in changes)
        payload = dict(schema="neural-private-v1", key=key, identity=asdict(identity), context=asdict(context),
            prior=prior.fingerprint, posterior=belief.evidence, curves=copy.deepcopy(curves),
            measured_history=copy.deepcopy(measured_history), changes=copy.deepcopy(changes),
            parent_version=previous["version"] if previous else None,
            reusable=identity.reusable and not change_detected,
            validated_for_control=False, source_kind=kind)
        payload["version"] = digest(payload)
        self.snapshots.append(copy.deepcopy(payload))
        if payload["reusable"]:
            if key not in self._entries and len(self._entries) >= self.capacity:
                del self._entries[next(iter(self._entries))]
            self._entries[key] = copy.deepcopy(payload)
        else:
            self._entries.pop(key, None)
        return payload

    def export(self, directory: Path) -> list[str]:
        directory.mkdir(parents=True, exist_ok=True)
        versions = []
        for snapshot in self.snapshots:
            destination = directory / (snapshot["version"] + ".json")
            encoded = canonical(snapshot) + "\n"
            if destination.exists():
                if destination.read_text(encoding="utf-8") != encoded:
                    raise ValueError("immutable neural private version conflict")
            else:
                with destination.open("x", encoding="utf-8") as stream:
                    stream.write(encoded)
            versions.append(snapshot["version"])
        return versions

    def import_snapshot(self, path: Path, identity: ReuseIdentity, context: PhysicalContext, prior: NeuralPrior) -> None:
        item = json.loads(path.read_text(encoding="utf-8"))
        original = dict(item)
        version = original.pop("version")
        if (item.get("schema") != "neural-private-v1" or digest(original) != version
                or item["key"] != self.key(identity, context, prior) or item["validated_for_control"] is not False
                or not identity.reusable or item["source_kind"] != prior.payload["training_source_kind"]
                or canonical(item["identity"]) != canonical(asdict(identity))
                or canonical(item["context"]) != canonical(asdict(context)) or item["prior"] != prior.fingerprint):
            raise ValueError("private identity, domain, prior or immutable version mismatch")
        evidence = item["posterior"]
        if len(evidence["mean"]) != len(prior.mean):
            raise ValueError("private posterior dimension mismatch")
        GaussianBelief(evidence["mean"], evidence["covariance"], evidence["noise_variance"])
        if item["reusable"]:
            if len(self._entries) >= self.capacity and item["key"] not in self._entries:
                del self._entries[next(iter(self._entries))]
            self._entries[item["key"]] = copy.deepcopy(item)
        self.snapshots.append(copy.deepcopy(item))
