"""Source-bound reviewed default; importing this module never loads weights."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import threading

import numpy as np

from ..runtime_paths import ensure_user_subdir, user_data_dir

_CACHE = {}
_LOCK = threading.RLock()


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def bundle_sources(path: Path):
    bundle = json.loads(path.read_text(encoding="utf-8-sig"))
    if (
        bundle.get("schema") != "reviewed-yolo-bundle-v1"
        or bundle.get("control_authorized") is not False
        or bundle.get("scope") != "shared_optical_detector"
    ):
        raise ValueError("Explicit source-bound shared YOLO recognition bundle required")
    required = {"yolo_model", "cnn_model", "dino_head", "dino_backbone"}
    components = bundle["components"]
    if not required <= set(components):
        raise ValueError("YOLO/CNN/DINO weights are required")
    sources = {str(path): _sha(path)}
    for name, component in components.items():
        source = Path(component["path"])
        if name == "dino_backbone":
            source = source / "model.safetensors"
        if _sha(source) != component["sha256"]:
            raise ValueError(f"Recognition component changed: {name}")
        sources[str(source)] = component["sha256"]
        if name == 'dino_backbone':
            auxiliary = component.get('auxiliary_sha256', {})
            if not isinstance(auxiliary, dict) or set(auxiliary) - {'config.json', 'preprocessor_config.json'}:
                raise ValueError('Unsupported DINO auxiliary source declaration')
            for filename in ('config.json', 'preprocessor_config.json'):
                path = source.parent / filename
                if filename in auxiliary and (not path.is_file() or _sha(path) != auxiliary[filename]):
                    raise ValueError('DINO auxiliary source changed')
                if path.is_file():
                    sources[str(path)] = _sha(path)
    validation = bundle.get('validation', {})
    if 'path' in validation or 'sha256' in validation:
        source = Path(validation['path'])
        if _sha(source) != validation['sha256']:
            raise ValueError('Recognition validation source changed')
        sources[str(source)] = validation['sha256']
    return bundle, sources


def load_yolo_bundle(path: Path, *, flow_direction: str | None = None):
    from .model_bundle import DinoEncoder
    from .model_review import CurrentChipCnn, DinoCandidateClassifier
    from .yolo_recognition import YoloReviewedRecognition
    import torch

    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ["YOLO_OFFLINE"] = "true"
    if "YOLO_CONFIG_DIR" not in os.environ:
        os.environ["YOLO_CONFIG_DIR"] = str(ensure_user_subdir("recognition/runtime"))
    from ultralytics import YOLO, settings

    settings.update({name: False for name in ("sync", "hub") if name in settings})
    bundle, sources = bundle_sources(path)
    requested = bundle.get("inference_device", "auto")
    if requested not in ("auto", "cpu", "cuda"):
        raise ValueError("Explicit supported recognition device required")
    device = (
        "cuda" if requested == "auto" and torch.cuda.is_available() else "cpu" if requested == "auto" else requested
    )
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA recognition is unavailable")
    components = bundle["components"]
    with np.load(components['dino_head']['path'], allow_pickle=False) as archive:
        head_metadata = json.loads(str(archive['metadata'].item()))
    encoder = DinoEncoder(Path(components["dino_backbone"]["path"]),
                          image_size=head_metadata.get('encoder_image_size', 112), device=device)
    cnn = CurrentChipCnn(components["cnn_model"]["path"], device=device)
    classifier = DinoCandidateClassifier(
        components["dino_head"]["path"], encoder, components["dino_backbone"]["sha256"]
    )
    preprocessing = dict(channel_span_px=31, row_center=True)
    if cnn.input_preprocessing != preprocessing or classifier.metadata.get("input_preprocessing") != preprocessing:
        raise ValueError("Shared CNN and DINO preprocessing differs")
    arrays = {}
    for key, shapes in (
        ("endpoint_mlp", dict(hidden=(48, 204), hidden_bias=(48,), coef=(2, 48), bias=(2,))),
        ("endpoint_ridge", dict(coef=(204, 2), intercept=(2,))),
    ):
        arrays[key] = None
        if key in components:
            with np.load(components[key]["path"], allow_pickle=False) as archive:
                values = {name: np.asarray(archive[name], float) for name in shapes}
            if any(
                values[name].shape != shape or not np.isfinite(values[name]).all() for name, shape in shapes.items()
            ):
                raise ValueError("Finite supported endpoint weights required")
            arrays[key] = values
    model = YoloReviewedRecognition(
        YOLO(components["yolo_model"]["path"]),
        cnn,
        classifier,
        parameters=bundle["parameters"],
        flow_direction=flow_direction or bundle["flow_direction"],
        device=0 if device == "cuda" else "cpu",
        mlp=arrays["endpoint_mlp"],
        ridge=arrays["endpoint_ridge"],
        generation=sources[str(path)],
    )
    if bundle.get('validation', {}).get('path'):
        evidence = json.loads(Path(bundle['validation']['path']).read_text(encoding='utf-8-sig'))
        allowance = evidence['selection']['summary'].get('p95_absolute_relative_length_error')
        if allowance is not None:
            if (not np.isfinite(allowance) or allowance < 0
                    or evidence['selection']['config'] != bundle['parameters']):
                raise ValueError('Recognition uncertainty must describe the installed selection')
            model.metadata['optical_error_model'] = dict(relative_length_allowance=allowance,
                statistic=('cross_chip_optical_p95_absolute_relative_length_error'
                    if evidence.get('schema') == 'recognition-release-assessment-v1'
                    else 'historical_validation_p95_absolute_relative_length_error'),
                source_sha256=bundle['validation']['sha256'], physical_accuracy_validated=False)
    if any(_sha(p) != expected for p, expected in sources.items()):
        raise ValueError("Weights changed while loading")
    return model, sources


def default_registry_path() -> Path:
    return user_data_dir() / "recognition/default.json"


def load_default_recognition(*, flow_direction: str):
    path = default_registry_path()
    if not path.is_file():
        raise FileNotFoundError("默认YOLO识别模型尚未安装：" + str(path))
    registry = json.loads(path.read_text(encoding="utf-8"))
    bundle = Path(registry["bundle"])
    if registry.get("schema") != "default-reviewed-recognition-v1" or _sha(bundle) != registry["sha256"]:
        raise ValueError("Default recognition registry or bundle changed")
    key = (str(bundle.resolve()), registry["sha256"], flow_direction)
    with _LOCK:
        if key not in _CACHE:
            _CACHE[key] = load_yolo_bundle(bundle, flow_direction=flow_direction)
        model, sources = _CACHE[key]
        if any(_sha(p) != expected for p, expected in sources.items()):
            raise ValueError("Default model sources changed")
        return model.new_session(), dict(sources, **{str(path): _sha(path)})


def register_default_bundle(bundle: Path) -> Path:
    metadata, _ = bundle_sources(bundle)
    if not metadata.get("validation", {}).get("completed"):
        raise ValueError("A completed source-separated optical validation is required")
    directory = ensure_user_subdir("recognition")
    path = directory / "default.json"
    if path.exists():
        (directory / "default.previous.json").write_bytes(path.read_bytes())
    temporary = directory / "default.pending.json"
    temporary.write_text(
        json.dumps(
            dict(schema="default-reviewed-recognition-v1", bundle=str(bundle.resolve()), sha256=_sha(bundle)), indent=2
        ),
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return path
