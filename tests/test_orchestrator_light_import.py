from __future__ import annotations

from pathlib import Path
import subprocess
import sys


def test_journal_import_does_not_load_control_service_or_vision_adapter():
    code = """
import sys
from backend.orchestrator.pid_database import PIDSessionRecorder
assert 'backend.orchestrator.service' not in sys.modules
assert 'backend.orchestrator.vision_adapter' not in sys.modules
recorder = PIDSessionRecorder()
assert recorder.status()['recovery'] is None
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    assert result.returncode == 0, result.stderr


def test_public_lazy_exports_preserve_existing_classes():
    import backend.orchestrator as package
    from backend.orchestrator.service import OrchestratorService
    from backend.orchestrator.vision_adapter import GenericVisionAdapter, VisionAdapterProtocol
    from backend.optimization import BayesianOptimizationConfig

    assert package.OrchestratorService is OrchestratorService
    assert package.GenericVisionAdapter is GenericVisionAdapter
    assert package.VisionAdapterProtocol is VisionAdapterProtocol
    assert package.BayesianOptimizationConfig is BayesianOptimizationConfig
