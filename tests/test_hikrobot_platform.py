from __future__ import annotations

import ctypes
from unittest.mock import Mock

from backend.vision.cameras.adapters.hikrobot_direct import DirectHikrobotDllCamera
from backend.vision.cameras.manager import CameraManager
from backend.vision.cameras.registry import default_registry
from backend.vision.config import CameraSystemConfig


def test_hikrobot_adapter_imports_without_windows_ctypes() -> None:
    registry = default_registry()

    assert "hikrobot" in registry._adapters
    assert "hikrobot" not in registry._import_errors

    if not hasattr(ctypes, "WinDLL"):
        available, reason, dll_path = DirectHikrobotDllCamera.is_available()
        assert not available
        assert dll_path is None
        assert "requires Windows" in reason


def test_hikrobot_direct_camera_configuration_reads_exposure() -> None:
    adapter = DirectHikrobotDllCamera()
    adapter._set_enum_value = Mock()
    adapter._set_float_value = Mock()
    adapter._get_float_value = Mock(return_value=80.0)
    manager = CameraManager(config=CameraSystemConfig())

    result = manager._configure_adapter(adapter, {"exposure": 80.0})

    adapter._set_float_value.assert_called_once_with("ExposureTime", 80.0, raise_on_fail=True)
    adapter._get_float_value.assert_called_once_with("ExposureTime")
    assert result["readback"] == {"exposure": 80.0}
