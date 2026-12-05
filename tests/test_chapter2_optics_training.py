from __future__ import annotations

import numpy as np
import torch

from backend.vision.learned_phase import context_mlp_to_cnn
from tools.train_chapter2_optics import phase_network, yolo_examples


def test_phase_network_recovers_detector_convolution_weights(tmp_path) -> None:
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(84, 48), torch.nn.Tanh(), torch.nn.Linear(48, 24),
        torch.nn.Tanh(), torch.nn.Linear(24, 1),
    )
    path = tmp_path / "existing.pt"
    torch.save({"state_dict": context_mlp_to_cnn(model.state_dict())}, path)
    restored, _ = phase_network(path)
    rows = torch.randn(9, 84)
    torch.testing.assert_close(restored(rows), model(rows), atol=0, rtol=0)


def test_yolo_tiles_remove_unknown_and_keep_known_filament_negative() -> None:
    view = np.zeros((31, 500), dtype=np.uint8)
    examples = list(yolo_examples(dict(
        references=[[25, 75], [85, 142], [190, 220]],
        ignored_ranges=[[181, 185]], scoring_excluded_ranges=[[180, 250], [293, 499]],
        known_connected_ranges=[[300, 499]],
    ), view))
    assert [len(anchors) for _, anchors in examples] == [0, 2]
    assert examples[1][1] == [(25, 75), (85, 142)]
