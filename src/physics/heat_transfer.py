"""Analytical 2D transient heat-conduction reference model for AeroTwin.

Governing PDE:
    dT/dt = alpha * (d^2T/dx^2 + d^2T/dy^2)

Physical interpretation:
    - dT/dt (K/s): Local rate of temperature change with respect to time.
    - d^2T/dx^2, d^2T/dy^2 (K/m^2): Spatial curvature of temperature along x and y;
      positive curvature indicates local heat accumulation from warmer surroundings.
    - alpha (m^2/s): Thermal diffusivity (k / (rho * c_p)), controlling how rapidly
      thermal gradients smooth out relative to the medium's heat storage capacity.
    - Heat diffusion: Thermal energy flows down temperature gradients, flattening
      the central hot spot toward the fixed boundary temperature Tb over time.
"""

from __future__ import annotations

import math
from typing import Union

import numpy as np
from numpy.typing import ArrayLike

from src.physics.config import DEFAULT_HEAT_TRANSFER_CONFIG, HeatTransferConfig

TemperatureOutput = Union[float, np.ndarray]


def _validate_domain_input(
    value: ArrayLike,
    name: str,
    lower: float,
    upper: float,
    unit: str,
) -> np.ndarray:
    """Convert an input to a float64 NumPy array and validate finiteness and bounds."""
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or np.issubdtype(raw.dtype, np.complexfloating):
        raise TypeError(f"{name} must be a real numeric scalar or array ({unit}), got dtype {raw.dtype}.")

    try:
        arr = raw.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real numeric scalar or array ({unit}).") from exc

    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")

    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values ({unit}).")

    if np.any(arr < lower) or np.any(arr > upper):
        raise ValueError(
            f"{name} must lie within [{lower}, {upper}] {unit}; "
            f"received values in [{float(np.min(arr))}, {float(np.max(arr))}]."
        )

    return arr


def _format_output(result: np.ndarray) -> TemperatureOutput:
    """Return a Python float for 0-D scalar results and an ndarray otherwise."""
    if result.ndim == 0:
        return float(result)
    return result


def decay_rate(config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG) -> float:
    """Return the fundamental exponential decay rate lambda (1/s) of the 2D sine mode."""
    return float(
        config.alpha * (math.pi**2) * ((1.0 / (config.Lx**2)) + (1.0 / (config.Ly**2)))
    )


def boundary_temperature(config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG) -> float:
    """Return the homogeneous Dirichlet boundary temperature Tb in Kelvin (K).

    Boundary conditions:
        T(0, y, t) = Tb
        T(Lx, y, t) = Tb
        T(x, 0, t) = Tb
        T(x, Ly, t) = Tb
    """
    return float(config.Tb)


def initial_temperature(
    x: ArrayLike,
    y: ArrayLike,
    config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
) -> TemperatureOutput:
    """Evaluate the initial temperature distribution T(x, y, 0) in Kelvin.

    Formula:
        T(x, y, 0) = Tb + delta_T * sin(pi * x / Lx) * sin(pi * y / Ly)

    This single-mode sine product equals Tb along all four edges and attains a
    smooth single peak of Tb + delta_T at the domain center (Lx/2, Ly/2). Because
    it is an eigenfunction of the 2D Laplacian under homogeneous Dirichlet
    boundaries, it admits an exact closed-form analytical transient solution.

    Args:
        x: Spatial x-coordinate(s) in metres within [0, config.Lx].
        y: Spatial y-coordinate(s) in metres within [0, config.Ly].
        config: Centralized heat-transfer configuration.

    Returns:
        Initial temperature(s) in Kelvin (float for scalar inputs, ndarray otherwise).
    """
    x_arr = _validate_domain_input(x, "x", 0.0, config.Lx, "m")
    y_arr = _validate_domain_input(y, "y", 0.0, config.Ly, "m")

    temp = config.Tb + config.delta_T * np.sin(np.pi * x_arr / config.Lx) * np.sin(
        np.pi * y_arr / config.Ly
    )
    return _format_output(np.asarray(temp, dtype=np.float64))


def analytical_temperature(
    x: ArrayLike,
    y: ArrayLike,
    t: ArrayLike,
    config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
) -> TemperatureOutput:
    """Evaluate the analytical reference solution T(x, y, t) in Kelvin.

    Formula:
        T(x, y, t) = Tb + delta_T * sin(pi * x / Lx) * sin(pi * y / Ly)
                     * exp(-alpha * pi^2 * (1/Lx^2 + 1/Ly^2) * t)

    Supports scalar inputs, NumPy arrays, and standard NumPy broadcasting across
    x, y, and t.

    Args:
        x: Spatial x-coordinate(s) in metres within [0, config.Lx].
        y: Spatial y-coordinate(s) in metres within [0, config.Ly].
        t: Time coordinate(s) in seconds within [0, config.t_max].
        config: Centralized heat-transfer configuration.

    Returns:
        Temperature(s) in Kelvin (float for scalar inputs, ndarray otherwise).
    """
    x_arr = _validate_domain_input(x, "x", 0.0, config.Lx, "m")
    y_arr = _validate_domain_input(y, "y", 0.0, config.Ly, "m")
    t_arr = _validate_domain_input(t, "t", 0.0, config.t_max, "s")

    lam = decay_rate(config)
    spatial_mode = np.sin(np.pi * x_arr / config.Lx) * np.sin(np.pi * y_arr / config.Ly)
    temp = config.Tb + config.delta_T * spatial_mode * np.exp(-lam * t_arr)
    return _format_output(np.asarray(temp, dtype=np.float64))
