"""PyTorch Autograd derivative engine for AeroTwin temperature fields.

Computes exact first- and second-order partial derivatives of a differentiable
model's temperature prediction T(x, y, t) with respect to space-time inputs
ordered as (x, y, t) using ``torch.autograd.grad``.

Physical units (when inputs are physical (x [m], y [m], t [s]) and output is T [K]):
    - temperature: K
    - dT_dx, dT_dy: K/m
    - dT_dt: K/s
    - d2T_dx2, d2T_dy2: K/m^2

When inputs or outputs are normalized/scaled, chain-rule scaling factors must
be applied when forming dimensional PDE residuals in subsequent phases.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TemperatureDerivatives:
    """Container holding predicted temperature and its space-time derivatives.

    All tensors have shape ``(batch_size, 1)`` matching the batch dimension of
    the input coordinates ``(x, y, t)``.
    """

    temperature: torch.Tensor
    dT_dx: torch.Tensor
    dT_dy: torch.Tensor
    dT_dt: torch.Tensor
    d2T_dx2: torch.Tensor
    d2T_dy2: torch.Tensor


def _validate_coordinates(coords: torch.Tensor) -> torch.Tensor:
    """Validate coordinate tensor rank, feature dimension, dtype, and finiteness."""
    if not isinstance(coords, torch.Tensor):
        raise TypeError(f"Expected coords to be a torch.Tensor, got {type(coords).__name__}.")
    if not torch.is_floating_point(coords):
        raise TypeError(f"Expected floating-point coordinate tensor, got dtype {coords.dtype}.")
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(
            f"Expected coords of shape (batch_size, 3) ordered as (x, y, t), "
            f"got shape {tuple(coords.shape)}."
        )
    if coords.shape[0] == 0:
        raise ValueError("coords batch size must be at least 1.")
    if not torch.all(torch.isfinite(coords)):
        raise ValueError("coords must contain only finite values.")
    return coords


def compute_temperature_derivatives(
    model: Callable[[torch.Tensor], torch.Tensor],
    coords: torch.Tensor,
    *,
    create_graph: bool = True,
    retain_graph: bool = True,
) -> TemperatureDerivatives:
    """Compute T, dT/dx, dT/dy, dT/dt, d2T/dx2, and d2T/dy2 via torch.autograd.grad.

    The input tensor is cloned and detached into a fresh leaf tensor with
    ``requires_grad=True`` so the caller's original tensor is never mutated in place.
    First-order derivatives always preserve the computation graph internally so
    second-order spatial derivatives can be evaluated accurately.

    Args:
        model: Differentiable PyTorch model mapping ``(N, 3) -> (N, 1)``.
        coords: Input coordinate tensor of shape ``(N, 3)`` ordered ``(x, y, t)``.
        create_graph: Whether to retain the graph of the returned derivatives so
            downstream training losses (e.g., future PINN PDE residuals) can
            backpropagate through second-order derivatives to model weights.
        retain_graph: Whether to retain intermediate computation graphs after
            computing second-order spatial derivatives.

    Returns:
        TemperatureDerivatives dataclass containing ``temperature``, ``dT_dx``,
        ``dT_dy``, ``dT_dt``, ``d2T_dx2``, and ``d2T_dy2``, each shaped ``(N, 1)``.
    """
    if not callable(model):
        raise TypeError(f"Expected callable model, got {type(model).__name__}.")
    if not torch.is_grad_enabled():
        raise RuntimeError(
            "PyTorch gradient tracking is disabled (torch.no_grad or inference_mode active); "
            "Autograd derivatives cannot be computed."
        )

    validated = _validate_coordinates(coords)
    # Clone into an isolated leaf tensor so caller's coords tensor is never modified
    coords_grad = validated.detach().clone().requires_grad_(True)

    temperature = model(coords_grad)
    if not isinstance(temperature, torch.Tensor):
        raise TypeError(f"Model must return a torch.Tensor, got {type(temperature).__name__}.")
    if temperature.ndim != 2 or temperature.shape != (coords_grad.shape[0], 1):
        raise ValueError(
            f"Model output must have shape ({coords_grad.shape[0]}, 1), "
            f"got {tuple(temperature.shape)}."
        )
    if not torch.is_floating_point(temperature):
        raise TypeError(f"Model output must be floating-point, got dtype {temperature.dtype}.")
    if not temperature.requires_grad or temperature.grad_fn is None:
        raise RuntimeError(
            "Model output is not differentiable with respect to input coordinates "
            "(requires_grad=False or grad_fn=None)."
        )

    first_grads = torch.autograd.grad(
        outputs=temperature,
        inputs=coords_grad,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True,
        retain_graph=True,
    )[0]

    dT_dx = first_grads[:, 0:1]
    dT_dy = first_grads[:, 1:2]
    dT_dt = first_grads[:, 2:3]

    if dT_dx.requires_grad and dT_dx.grad_fn is not None:
        grad_dT_dx = torch.autograd.grad(
            outputs=dT_dx,
            inputs=coords_grad,
            grad_outputs=torch.ones_like(dT_dx),
            create_graph=create_graph,
            retain_graph=True,
            allow_unused=True,
        )[0]
        d2T_dx2 = grad_dT_dx[:, 0:1] if grad_dT_dx is not None else torch.zeros_like(dT_dx)
    else:
        d2T_dx2 = torch.zeros_like(dT_dx)

    if dT_dy.requires_grad and dT_dy.grad_fn is not None:
        grad_dT_dy = torch.autograd.grad(
            outputs=dT_dy,
            inputs=coords_grad,
            grad_outputs=torch.ones_like(dT_dy),
            create_graph=create_graph,
            retain_graph=retain_graph,
            allow_unused=True,
        )[0]
        d2T_dy2 = grad_dT_dy[:, 1:2] if grad_dT_dy is not None else torch.zeros_like(dT_dy)
    else:
        d2T_dy2 = torch.zeros_like(dT_dy)

    return TemperatureDerivatives(
        temperature=temperature,
        dT_dx=dT_dx,
        dT_dy=dT_dy,
        dT_dt=dT_dt,
        d2T_dx2=d2T_dx2,
        d2T_dy2=d2T_dy2,
    )
