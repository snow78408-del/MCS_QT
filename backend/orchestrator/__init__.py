from .config import (
    OrchestratorConfig,
    default_control_interval_ms,
    init_timeout_s,
    max_control_interval_ms,
    min_control_interval_ms,
    pump_command_retry,
    stop_timeout_s,
)
from .models import (
    ControlSnapshot,
    FrameSnapshot,
    PumpChannelState,
    PumpRuntimeState,
    RecognitionSnapshot,
    SystemConfig,
    SystemSnapshot,
)
from .state import SystemState
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .service import OrchestratorService
    from .vision_adapter import GenericVisionAdapter, VisionAdapterProtocol
    from ..optimization import BayesianOptimizationConfig


def __getattr__(name: str):
    # Reading journals and dataset metadata must not initialize the complete
    # control/vision dependency tree, particularly in spawned audit workers.
    modules = {
        "OrchestratorService": ".service",
        "GenericVisionAdapter": ".vision_adapter",
        "VisionAdapterProtocol": ".vision_adapter",
        "BayesianOptimizationConfig": "..optimization",
    }
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value


__all__ = [
    "OrchestratorService",
    "OrchestratorConfig",
    "SystemState",
    "SystemConfig",
    "RecognitionSnapshot",
    "FrameSnapshot",
    "PumpChannelState",
    "PumpRuntimeState",
    "ControlSnapshot",
    "SystemSnapshot",
    "default_control_interval_ms",
    "min_control_interval_ms",
    "max_control_interval_ms",
    "pump_command_retry",
    "init_timeout_s",
    "stop_timeout_s",
    "VisionAdapterProtocol",
    "GenericVisionAdapter",
    "BayesianOptimizationConfig",
]
