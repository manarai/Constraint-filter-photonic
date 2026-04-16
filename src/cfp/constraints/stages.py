"""
stages.py
---------
Defines a single developmental Stage with a time window and parameter values.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Stage:
    """One developmental stage with fixed constraint parameters."""
    name: str
    t_start: float
    t_end: float
    curvature_bias: float = 0.0
    confinement: float = 0.0
    arrest: float = 0.0
    noise_level: float = 0.0

    def contains(self, t: float) -> bool:
        return self.t_start <= t < self.t_end

    def to_dict(self) -> dict:
        return {
            "curvature_bias": self.curvature_bias,
            "confinement": self.confinement,
            "arrest": self.arrest,
            "noise_level": self.noise_level,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Stage":
        return cls(
            name=d.get("name", "unnamed"),
            t_start=float(d["t_start"]),
            t_end=float(d["t_end"]),
            curvature_bias=float(d.get("curvature_bias", 0.0)),
            confinement=float(d.get("confinement", 0.0)),
            arrest=float(d.get("arrest", 0.0)),
            noise_level=float(d.get("noise_level", 0.0)),
        )
