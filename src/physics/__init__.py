"""Governing equations and physics loss module for AeroTwin."""

from __future__ import annotations

from typing import Any

from src.physics.config import (
    DEFAULT_HEAT_TRANSFER_CONFIG,
    PARAMETER_METADATA,
    HeatTransferConfig,
)
from src.physics.heat_transfer import (
    analytical_temperature,
    boundary_temperature,
    decay_rate,
    initial_temperature,
)

__all__ = [
    "DEFAULT_HEAT_TRANSFER_CONFIG",
    "PARAMETER_METADATA",
    "HeatTransferConfig",
    "TemperatureDerivatives",
    "analytical_temperature",
    "boundary_temperature",
    "compute_heat_equation_residual",
    "compute_temperature_derivatives",
    "decay_rate",
    "initial_temperature",
    "summarize_residual",
]

_AUTOGRAD_EXPORTS = {"TemperatureDerivatives", "compute_temperature_derivatives"}
_RESIDUAL_EXPORTS = {"compute_heat_equation_residual", "summarize_residual"}


def __getattr__(name: str) -> Any:
    if name in _AUTOGRAD_EXPORTS:
        from src.physics import autograd_derivatives

        return getattr(autograd_derivatives, name)
    if name in _RESIDUAL_EXPORTS:
        from src.physics import pde_residual

        return getattr(pde_residual, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
