"""Centralized physical and domain configuration for AeroTwin thermal models."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final


@dataclass(frozen=True)
class HeatTransferConfig:
    """Configuration for the 2D transient heat-conduction model.

    All quantities are expressed in SI units. The default values define an
    illustrative square domain for initial Physics-Informed Neural Network
    (PINN) prototyping and mathematical validation.

    Attributes:
        Lx: Domain length along the x-axis in metres (m).
        Ly: Domain length along the y-axis in metres (m).
        alpha: Thermal diffusivity in square metres per second (m^2/s).
        Tb: Homogeneous Dirichlet boundary / base temperature in Kelvin (K).
        delta_T: Peak initial temperature excess above Tb in Kelvin (K).
        t_max: Maximum simulation time in seconds (s).
    """

    Lx: float = 0.01
    Ly: float = 0.01
    alpha: float = 1e-5
    Tb: float = 300.0
    delta_T: float = 500.0
    t_max: float = 2.0

    def __post_init__(self) -> None:
        """Validate physical consistency and finiteness of configuration values."""
        positive_fields = (
            ("Lx", self.Lx, "m"),
            ("Ly", self.Ly, "m"),
            ("alpha", self.alpha, "m^2/s"),
            ("Tb", self.Tb, "K"),
            ("t_max", self.t_max, "s"),
        )
        for name, value, unit in positive_fields:
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"{name} must be a real number in {unit}, got {type(value).__name__}.")
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and strictly positive ({unit}), got {value}.")

        if not isinstance(self.delta_T, (int, float)) or isinstance(self.delta_T, bool):
            raise TypeError(f"delta_T must be a real number in K, got {type(self.delta_T).__name__}.")
        if not math.isfinite(self.delta_T):
            raise ValueError(f"delta_T must be finite (K), got {self.delta_T}.")
        if self.Tb + self.delta_T <= 0.0:
            raise ValueError(
                f"Initial peak temperature Tb + delta_T must stay strictly positive in Kelvin; "
                f"got {self.Tb + self.delta_T}."
            )


PARAMETER_METADATA: Final[dict[str, dict[str, str]]] = {
    "Lx": {"unit": "m", "description": "Spatial domain length along the x-axis"},
    "Ly": {"unit": "m", "description": "Spatial domain length along the y-axis"},
    "alpha": {"unit": "m^2/s", "description": "Thermal diffusivity of the medium"},
    "Tb": {"unit": "K", "description": "Base and homogeneous Dirichlet boundary temperature"},
    "delta_T": {"unit": "K", "description": "Peak initial temperature excess above Tb"},
    "t_max": {"unit": "s", "description": "Upper bound of the simulated time interval [0, t_max]"},
}

DEFAULT_HEAT_TRANSFER_CONFIG: Final[HeatTransferConfig] = HeatTransferConfig()
