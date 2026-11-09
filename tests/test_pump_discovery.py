from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.pump_hardware import discovery


def fake_devices(monkeypatch, states, ports=None):
    calls = []
    monkeypatch.setattr(discovery.list_ports, "comports", lambda: [SimpleNamespace(device=p) for p in (ports or states)])

    class Pump:
        def __init__(self, serial_config, logger):
            self.port = serial_config.port
            self.last_channel_params = {1: 50., 2: 20.}

        def connect_and_probe(self):
            calls.append((self.port, "read"))
            state = states[self.port]
            if isinstance(state, Exception):
                raise state
            return SimpleNamespace(fully_ready=state, failed={} if state else {"RSS": "no reply"})

        def flow_from_channel_params_strict(self, value):
            return value

        def disconnect(self):
            calls.append((self.port, "disconnect"))

    monkeypatch.setattr(discovery, "PumpHardwareService", Pump)
    return calls


def test_stale_saved_port_does_not_prevent_discovery(monkeypatch):
    calls = fake_devices(monkeypatch, {"COM12": True})
    found = discovery.discover_ts_pump(preferred_port="COM3")
    assert (found.port, found.q1_ul_min, found.q2_ul_min) == ("COM12", 50., 20.)
    assert calls == [("COM12", "read"), ("COM12", "disconnect")]


def test_saved_port_does_not_hide_multiple_pumps(monkeypatch):
    calls = fake_devices(monkeypatch, {"COM3": True, "COM12": True})
    with pytest.raises(discovery.PumpDiscoveryError, match="found 2") as caught:
        discovery.discover_ts_pump(preferred_port="COM3")
    assert len(caught.value.probes) == 2
    assert len([c for c in calls if c[1] == "disconnect"]) == 2


def test_non_ts_port_is_not_selected(monkeypatch):
    fake_devices(monkeypatch, {"COM1": False, "COM12": True})
    assert discovery.discover_ts_pump().port == "COM12"


def test_probe_exception_releases_lock(monkeypatch):
    calls = fake_devices(monkeypatch, {"COM12": OSError("read failed")})
    with pytest.raises(discovery.PumpDiscoveryError) as caught:
        discovery.discover_ts_pump()
    assert calls[-1] == ("COM12", "disconnect")
    assert "read failed" in caught.value.probes[0].error


def test_failed_port_does_not_prevent_other_protocol_probes(monkeypatch):
    calls = fake_devices(monkeypatch, {"COM1": OSError("not a TS device"), "COM12": True})
    assert discovery.discover_ts_pump().port == "COM12"
    assert ("COM1", "disconnect") in calls


def test_no_ports_never_opens_hardware(monkeypatch):
    monkeypatch.setattr(discovery.list_ports, "comports", lambda: [])
    with pytest.raises(discovery.PumpDiscoveryError, match="found 0"):
        discovery.discover_ts_pump()
