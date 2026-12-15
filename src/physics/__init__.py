"""Governing equations and physics loss module for AeroTwin."""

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
    "analytical_temperature",
    "boundary_temperature",
    "decay_rate",
    "initial_temperature",
]
