"""Discover TS pumps by read-only protocol replies rather than saved COM numbers."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

from serial.tools import list_ports

from .config import SerialConfig
from .service import PumpHardwareService


@dataclass(frozen=True)
class PumpProbe:
    port: str
    ready: bool
    q1_ul_min: float | None = None
    q2_ul_min: float | None = None
    error: str = ""


class PumpDiscoveryError(RuntimeError):
    def __init__(self, message: str, probes: list[PumpProbe]) -> None:
        super().__init__(message)
        self.probes = tuple(probes)


def discover_ts_pump(
    *, preferred_port: str = "", serial_config: SerialConfig | None = None,
    logger: Callable[[str], None] | None = None,
) -> PumpProbe:
    """Require exactly one fully replying device; never start, stop or write WSP.

    A saved port only changes scan order. All candidates are checked so that
    two TS devices cannot silently select whichever happens to enumerate first.
    Every probe releases its normal device lock before returning.
    """
    ports = sorted({str(p.device).strip().upper() for p in list_ports.comports() if p.device})
    if len(ports) > 32:
        raise PumpDiscoveryError("More than 32 serial candidates; select the device explicitly", [])
    preferred = preferred_port.strip().upper()
    ports.sort(key=lambda port: port != preferred)
    probes: list[PumpProbe] = []
    template = serial_config or SerialConfig()
    for port in ports:
        pump = PumpHardwareService(serial_config=replace(template, port=port), logger=logger)
        try:
            state = pump.connect_and_probe()
            q1 = pump.flow_from_channel_params_strict(pump.last_channel_params.get(1))
            q2 = pump.flow_from_channel_params_strict(pump.last_channel_params.get(2))
            probes.append(PumpProbe(port, state.fully_ready, q1, q2, str(state.failed) if state.failed else ""))
        except Exception as exc:
            probes.append(PumpProbe(port, False, error=f"{type(exc).__name__}: {exc}"))
        finally:
            pump.disconnect()
    ready = [probe for probe in probes if probe.ready]
    if len(ready) != 1:
        raise PumpDiscoveryError(f"Expected one TS pump, found {len(ready)}", probes)
    return ready[0]
