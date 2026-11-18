"""Load source-bound visual models before starting acquisition workers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .model_review import CurrentChipCnn, DinoCandidateClassifier, ReviewedEndpointModel
from .reference_endpoints import ReferenceEndpointModel


class DinoEncoder:
    def __init__(self, directory: Path, *, image_size: int = 224, device: str = 'cpu') -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.device = torch.device(device)
        if type(image_size) is not int or not 56 <= image_size <= 448:
            raise ValueError('Bounded DINO input image size required')
        self.image_size = image_size
        torch.set_num_threads(4)
        self.processor = AutoImageProcessor.from_pretrained(directory, local_files_only=True)
        self.model = AutoModel.from_pretrained(directory, local_files_only=True).to(self.device).eval()
        if image_size % self.model.config.patch_size:
            raise ValueError('DINO input size must match its patch grid')

    def __call__(self, gray: np.ndarray) -> np.ndarray:
        return self.encode_many([gray])[0]

    def encode_many(self, images: list[np.ndarray], *, batch_size: int = 4) -> np.ndarray:
        """Encode same-frame crops in bounded batches for online review."""
        from PIL import Image

        if type(batch_size) is not int or not 1 <= batch_size <= 32:
            raise ValueError('DINO crop batch size must be an integer between 1 and 32')
        if not images:
            return np.empty((0, self.model.config.hidden_size))
        features = []
        for start in range(0, len(images), batch_size):
            inputs = self.processor(
                images=[Image.fromarray(gray).convert("RGB") for gray in images[start:start + batch_size]],
                do_center_crop=False,
                size={"height": getattr(self,'image_size',224), "width": getattr(self,'image_size',224)},
                return_tensors="pt",
            )
            inputs = {key:value.to(getattr(self,'device','cpu')) for key,value in inputs.items()}
            with self.torch.inference_mode():
                features.append(self.model(**inputs).last_hidden_state[:, 0].cpu().numpy())
        return np.concatenate(features)


def load_reviewed_bundle(path: Path) -> tuple[ReviewedEndpointModel, dict[str, str]]:
    bundle = json.loads(path.read_text(encoding="utf-8"))
    if bundle.get('schema')=='reviewed-yolo-bundle-v1':
        from .default_recognition import load_yolo_bundle
        return load_yolo_bundle(path)
    if bundle.get("schema") != "reviewed-endpoint-bundle-v1" or bundle.get("control_authorized") is not False:
        raise ValueError("Explicit reviewed optical model bundle required")
    sources = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()}
    components = bundle["components"]
    for name in ("endpoint_model", "cnn_model", "dino_head"):
        component = components[name]
        source = Path(component["path"])
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual != component["sha256"]:
            raise ValueError(f"Model bundle component changed: {name}")
        sources[str(source)] = actual
    directory = Path(components["dino_backbone"]["path"])
    weights = directory / "model.safetensors"
    weights_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    if weights_sha != components["dino_backbone"]["sha256"]:
        raise ValueError("DINO backbone changed")
    for source in sorted(directory.rglob("*")):
        if source.is_file() and source.suffix in {".json", ".safetensors"} and ".cache" not in source.parts:
            sources[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    requested_device = bundle.get('inference_device','cpu')
    if requested_device not in ('cpu','cuda','auto'):
        raise ValueError('Recognition inference device must be cpu, cuda or auto')
    import torch

    device = 'cuda' if requested_device == 'auto' and torch.cuda.is_available() else 'cpu' if requested_device == 'auto' else requested_device
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('Requested CUDA recognition runtime is unavailable')
    encoder = DinoEncoder(directory,image_size=bundle.get('dino_input_size',224),device=device)
    endpoint = ReferenceEndpointModel(components["endpoint_model"]["path"])
    cnn = CurrentChipCnn(components["cnn_model"]["path"],device=device)
    classifier = DinoCandidateClassifier(components["dino_head"]["path"], encoder, weights_sha)
    if classifier.metadata.get('encoder_image_size',224) != encoder.image_size:
        raise ValueError('DINO review head and encoder input resolution differ')
    model = ReviewedEndpointModel(endpoint, cnn, classifier, feedback=bundle.get("feedback"))
    model.measurement_coordinates = bundle.get('measurement_coordinates','rectified_index')
    if model.measurement_coordinates not in ('rectified_index','source_channel_metric'):
        raise ValueError('Unsupported reviewed size coordinate convention')
    if bundle.get("flow_direction") != model.metadata.get("flow_direction"):
        raise ValueError("Model bundle and endpoint flow directions differ")
    preprocessing = bundle.get('input_preprocessing', {})
    if (not isinstance(preprocessing, dict)
            or any(preprocessing != declared for declared in (
                endpoint.metadata.get('input_preprocessing', {}), cnn.input_preprocessing,
                classifier.metadata.get('input_preprocessing', {})))):
        raise ValueError('Recognition components and model input preprocessing differ')
    if preprocessing:
        from .recognition_preprocess import PreprocessedRecognition
        model = PreprocessedRecognition(model, preprocessing)
    source_transform=bundle.get('source_view_transform',{})
    if (not isinstance(source_transform,dict) or set(source_transform)-{'flip_transverse'}
            or type(source_transform.get('flip_transverse',False)) is not bool):
        raise ValueError('Source view transform requires an explicitly reviewed transverse orientation')
    if source_transform.get('flip_transverse'):
        from .recognition_preprocess import PreprocessedRecognition
        model=PreprocessedRecognition(model,source_transform)
    if any(hashlib.sha256(Path(source).read_bytes()).hexdigest() != digest for source, digest in sources.items()):
        raise ValueError("Model files changed during loading")
    return model, sources
