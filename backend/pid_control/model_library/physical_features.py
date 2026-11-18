"""Source-labelled SI physical features; absent measurements remain masked."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math

import numpy as np

from .models import digest


FEATURE_NAMES = ("log_q1", "log_q2", "width", "depth", "orifice", "aspect",
                 "log_viscosity_ratio", "log_capillary", "log_reynolds", "orifice_length_ratio")
FEATURE_SCHEMA = "physical-masked-v1"


@dataclass(frozen=True)
class PhysicalContext:
    measurement_domain: str
    width_um: float | None = None
    depth_um: float | None = None
    orifice_um: float | None = None
    orifice_length_um: float | None = None
    continuous_viscosity_pa_s: float | None = None
    dispersed_viscosity_pa_s: float | None = None
    interfacial_tension_n_m: float | None = None
    continuous_density_kg_m3: float | None = None
    continuous_channel: int | None = None
    sources: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.measurement_domain, str) or not self.measurement_domain.strip():
            raise ValueError("explicit measurement domain required")
        if self.continuous_channel is not None and (type(self.continuous_channel) is not int
                                                    or self.continuous_channel not in (1, 2)):
            raise ValueError("continuous phase channel must be measured, or unspecified")
        fields = set(asdict(self)) - {"sources", "measurement_domain"}
        if set(self.sources) - fields:
            raise ValueError("unrecognized physical source fields")
        for name in fields:
            value = getattr(self, name)
            if value is not None:
                if (not math.isfinite(value) or value <= 0 or name not in self.sources
                        or not isinstance(self.sources[name], str) or not self.sources[name].strip()):
                    raise ValueError("positive SI/um measurements with explicit sources required")
        object.__setattr__(self, "sources", dict(self.sources))

    @property
    def fingerprint(self) -> str:
        return digest(asdict(self))

    def describe(self, flow) -> dict:
        q = np.asarray(flow, float)
        if q.shape != (2,) or not np.isfinite(q).all() or np.any(q <= 0):
            raise ValueError("two positive finite flows in uL/min required")
        w, h, o = self.width_um, self.depth_um, self.orifice_um
        mu_c, mu_d, sigma = (self.continuous_viscosity_pa_s, self.dispersed_viscosity_pa_s,
                             self.interfacial_tension_n_m)
        velocity = (q[self.continuous_channel - 1] * 1e-9 / 60. / (w * h * 1e-12)
                    if self.continuous_channel is not None and w is not None and h is not None else None)
        ca = mu_c * velocity / sigma if None not in (mu_c, velocity, sigma) else None
        re = (self.continuous_density_kg_m3 * velocity * (2 * w * h / (w + h) * 1e-6) / mu_c
              if None not in (self.continuous_density_kg_m3, velocity, w, h, mu_c) else None)
        return dict(flow_ratio=float(q[1] / q[0]), total_flow_ul_min=float(q.sum()),
                    aspect=h / w if None not in (w, h) else None,
                    viscosity_ratio=mu_d / mu_c if None not in (mu_d, mu_c) else None,
                    continuous_velocity_m_s=velocity, capillary_number=ca, reynolds_number=re,
                    orifice_length_ratio=self.orifice_length_um / o if None not in (self.orifice_length_um, o) else None,
                    measurement_domain=self.measurement_domain, sources=dict(self.sources))

    def encode(self, flow, *, include_physics: bool = True) -> np.ndarray:
        if type(include_physics) is not bool:
            raise ValueError("explicit physical feature switch required")
        d = self.describe(flow)
        def scaled_log(value):
            return None if value is None else math.log(value) / 5.
        raw = [math.log(flow[0] / 60.), math.log(flow[1] / 22.),
               self.width_um / 100. if self.width_um else None,
               self.depth_um / 100. if self.depth_um else None,
               self.orifice_um / 100. if self.orifice_um else None, d["aspect"],
               scaled_log(d["viscosity_ratio"]), scaled_log(d["capillary_number"]),
               scaled_log(d["reynolds_number"]), d["orifice_length_ratio"]]
        if not include_physics:
            raw[2:] = [None] * (len(raw) - 2)
        mask = [float(v is not None) for v in raw]
        vector = np.asarray([0. if v is None else v for v in raw] + mask, float)
        if not np.isfinite(vector).all():
            raise ValueError("unbounded physical features")
        return vector


def context_similarity(first: PhysicalContext, second: PhysicalContext, flow) -> dict:
    if (first.measurement_domain != second.measurement_domain or
            first.continuous_channel is not None and second.continuous_channel is not None
            and first.continuous_channel != second.continuous_channel):
        return dict(compatible=False, distance=None, common_physical_features=0)
    a, b = first.encode(flow), second.encode(flow)
    n = len(FEATURE_NAMES)
    shared = (a[n:] * b[n:]).astype(bool)
    shared[:2] = False
    return dict(compatible=True, distance=float(np.linalg.norm(a[:n][shared] - b[:n][shared])) if shared.any() else None,
                common_physical_features=int(shared.sum()), physical_identity_established=False)
