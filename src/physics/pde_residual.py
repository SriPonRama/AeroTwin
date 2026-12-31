"""2D transient heat-equation PDE residual calculation for AeroTwin.

Rearranges the governing 2D transient heat-conduction equation:
    dT/dt = alpha * (d^2T/dx^2 + d^2T/dy^2)

into residual form:
    R(x, y, t) = dT/dt - alpha * (d^2T/dx^2 + d^2T/dy^2)

Physical units (when derivatives are computed w.r.t. physical (x [m], y [m], t [s])
and T [K]):
    - dT_dt: K/s
    - d2T_dx2, d2T_dy2: K/m^2
    - alpha: m^2/s
    - R: K/s
"""

from __future__ import annotations

import math
from typing import Any

import torch

from src.physics.autograd_derivatives import TemperatureDerivatives
from src.physics.config import DEFAULT_HEAT_TRANSFER_CONFIG


def _validate_alpha(alpha: float) -> float:
    """Validate that thermal diffusivity alpha (m^2/s) is finite and strictly positive."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError(f"alpha must be a real number in m^2/s, got {type(alpha).__name__}.")
    alpha_val = float(alpha)
    if not math.isfinite(alpha_val) or alpha_val <= 0.0:
        raise ValueError(f"alpha must be finite and strictly positive (m^2/s), got {alpha}.")
    return alpha_val


def _validate_derivatives(derivatives: TemperatureDerivatives) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate TemperatureDerivatives fields, shapes, dtypes, devices, and finiteness."""
    if not isinstance(derivatives, TemperatureDerivatives):
        raise TypeError(
            f"Expected derivatives to be a TemperatureDerivatives instance, "
            f"got {type(derivatives).__name__}."
        )

    terms = (
        ("dT_dt", derivatives.dT_dt),
        ("d2T_dx2", derivatives.d2T_dx2),
        ("d2T_dy2", derivatives.d2T_dy2),
    )

    ref_shape: tuple[int, ...] | None = None
    ref_device: torch.device | None = None
    ref_dtype: torch.dtype | None = None

    for name, tensor in terms:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"derivatives.{name} must be a torch.Tensor, got {type(tensor).__name__}.")
        if not torch.is_floating_point(tensor):
            raise TypeError(f"derivatives.{name} must be floating-point, got dtype {tensor.dtype}.")
        if tensor.ndim != 2 or tensor.shape[1] != 1 or tensor.shape[0] == 0:
            raise ValueError(
                f"derivatives.{name} must have shape (batch_size, 1) with batch_size >= 1, "
                f"got {tuple(tensor.shape)}."
            )
        if not torch.all(torch.isfinite(tensor)):
            raise ValueError(f"derivatives.{name} must contain only finite values.")

        if ref_shape is None:
            ref_shape = tuple(tensor.shape)
            ref_device = tensor.device
            ref_dtype = tensor.dtype
        else:
            if tuple(tensor.shape) != ref_shape:
                raise ValueError(
                    f"Shape mismatch across derivative tensors: expected {ref_shape}, "
                    f"got {tuple(tensor.shape)} for derivatives.{name}."
                )
            if tensor.device != ref_device:
                raise ValueError(
                    f"Device mismatch across derivative tensors: expected {ref_device}, "
                    f"got {tensor.device} for derivatives.{name}."
                )
            if tensor.dtype != ref_dtype:
                raise ValueError(
                    f"Dtype mismatch across derivative tensors: expected {ref_dtype}, "
                    f"got {tensor.dtype} for derivatives.{name}."
                )

    return derivatives.dT_dt, derivatives.d2T_dx2, derivatives.d2T_dy2


def compute_heat_equation_residual(
    derivatives: TemperatureDerivatives,
    alpha: float = DEFAULT_HEAT_TRANSFER_CONFIG.alpha,
) -> torch.Tensor:
    """Compute the 2D transient heat-equation PDE residual R = T_t - alpha*(T_xx + T_yy).

    Preserves the PyTorch computation graph so downstream physics losses can
    backpropagate through the residual to model parameters.

    Args:
        derivatives: TemperatureDerivatives produced by
            ``compute_temperature_derivatives``.
        alpha: Thermal diffusivity in m^2/s (must be finite and > 0).

    Returns:
        PDE residual tensor of shape ``(batch_size, 1)`` in units of K/s.
    """
    alpha_val = _validate_alpha(alpha)
    dT_dt, d2T_dx2, d2T_dy2 = _validate_derivatives(derivatives)
    return dT_dt - alpha_val * (d2T_dx2 + d2T_dy2)


def summarize_residual(residual: torch.Tensor) -> dict[str, Any]:
    """Compute diagnostic summary statistics (K/s) without modifying the residual tensor.

    This helper is strictly for inspection/reporting and is separate from any
    training loss function.
    """
    if not isinstance(residual, torch.Tensor):
        raise TypeError(f"Expected residual to be a torch.Tensor, got {type(residual).__name__}.")
    if not torch.is_floating_point(residual):
        raise TypeError(f"Expected floating-point residual tensor, got dtype {residual.dtype}.")
    if residual.ndim != 2 or residual.shape[1] != 1 or residual.shape[0] == 0:
        raise ValueError(
            f"Expected residual shape (batch_size, 1) with batch_size >= 1, "
            f"got {tuple(residual.shape)}."
        )
    if not torch.all(torch.isfinite(residual)):
        raise ValueError("residual must contain only finite values.")

    with torch.no_grad():
        abs_res = torch.abs(residual.detach())
        return {
            "n_points": int(residual.shape[0]),
            "dtype": str(residual.dtype),
            "device": str(residual.device),
            "mean_abs_residual_K_per_s": float(torch.mean(abs_res).item()),
            "max_abs_residual_K_per_s": float(torch.max(abs_res).item()),
            "rms_residual_K_per_s": float(torch.sqrt(torch.mean(residual.detach() ** 2)).item()),
        }
