"""Explicitly download optional research weights; never downloads during inference."""
from __future__ import annotations

import argparse
from pathlib import Path

MODELS = {"dinov2-small": "facebook/dinov2-small", "sam2-tiny": "facebook/sam2.1-hiera-tiny",
          "chronos-2": "amazon/chronos-2"}


def download(destination: Path, names: list[str]) -> None:
    from huggingface_hub import snapshot_download
    for name in names:
        snapshot_download(MODELS[name], local_dir=destination/name,
                          allow_patterns=["*.json", "*.safetensors"], max_workers=3)
        print("Downloaded:", name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="Model cache outside source tree")
    p.add_argument("--models", choices=list(MODELS), nargs="+", default=list(MODELS))
    a = p.parse_args()
    download(a.output, a.models)
