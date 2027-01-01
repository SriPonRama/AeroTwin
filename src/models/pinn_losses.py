"""Physics-informed loss components for AeroTwin's 2D transient heat-transfer PINN.

All coordinates and targets operate strictly in physical SI units:
    - Coordinates: (x [m], y [m], t [s])
    - Predicted / target temperature: T [K]
    - PDE residual R: K/s -> L_PDE: K^2/s^2
    - IC, BC, and sensor data MSE losses (L_IC, L_BC, L_data): K^2

No training loop, optimizer, or model weight updates are performed here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.physics.autograd_derivatives import compute_temperature_derivatives
from src.physics.config import DEFAULT_HEAT_TRANSFER_CONFIG, HeatTransferConfig
from src.physics.heat_transfer import boundary_temperature, initial_temperature
from src.physics.pde_residual import compute_heat_equation_residual


def _validate_nonnegative_weight(value: float, name: str) -> float:
    """Validate that a loss weight is a finite, non-negative real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Weight '{name}' must be a real number, got {type(value).__name__}.")
    w = float(value)
    if not math.isfinite(w) or w < 0.0:
        raise ValueError(f"Weight '{name}' must be finite and non-negative, got {value}.")
    return w


@dataclass(frozen=True)
class PINNLossWeights:
    """Configurable scalar weights for the composite PINN objective.

    L_total = pde * L_PDE + ic * L_IC + bc * L_BC + data * L_data

    Attributes:
        pde: Weight w_f for the interior PDE residual MSE loss (L_PDE).
        ic: Weight w_i for the initial-condition MSE loss (L_IC).
        bc: Weight w_b for the boundary-condition MSE loss (L_BC).
        data: Weight w_d for the noisy sensor-observation MSE loss (L_data).
    """

    pde: float = 1.0
    ic: float = 1.0
    bc: float = 1.0
    data: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "pde", _validate_nonnegative_weight(self.pde, "pde"))
        object.__setattr__(self, "ic", _validate_nonnegative_weight(self.ic, "ic"))
        object.__setattr__(self, "bc", _validate_nonnegative_weight(self.bc, "bc"))
        object.__setattr__(self, "data", _validate_nonnegative_weight(self.data, "data"))


@dataclass(frozen=True)
class PINNLossBreakdown:
    """Differentiable scalar total loss and individual loss components.

    All loss fields remain attached PyTorch scalar tensors on the computation graph.
    """

    total_loss: torch.Tensor
    pde_loss: torch.Tensor
    ic_loss: torch.Tensor
    bc_loss: torch.Tensor
    data_loss: torch.Tensor
    weights: PINNLossWeights

    def as_float_dict(self) -> dict[str, float]:
        """Return detached scalar Python floats for logging without mutating tensors."""
        return {
            "total_loss": float(self.total_loss.detach().item()),
            "pde_loss": float(self.pde_loss.detach().item()),
            "ic_loss": float(self.ic_loss.detach().item()),
            "bc_loss": float(self.bc_loss.detach().item()),
            "data_loss": float(self.data_loss.detach().item()),
        }


def _validate_coords_tensor(coords: torch.Tensor, name: str) -> torch.Tensor:
    """Validate space-time coordinate tensor of shape (N, 3)."""
    if not isinstance(coords, torch.Tensor):
        raise TypeError(f"Expected {name} to be a torch.Tensor, got {type(coords).__name__}.")
    if not torch.is_floating_point(coords):
        raise TypeError(f"Expected floating-point tensor for {name}, got dtype {coords.dtype}.")
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(
            f"Expected {name} of shape (N, 3) ordered (x, y, t), got shape {tuple(coords.shape)}."
        )
    if coords.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one sample (got 0 rows).")
    if not torch.all(torch.isfinite(coords)):
        raise ValueError(f"{name} must contain only finite values.")
    return coords


def _validate_target_tensor(
    targets: torch.Tensor,
    coords: torch.Tensor,
    name: str,
) -> torch.Tensor:
    """Validate physical Kelvin target tensor matching coordinate batch size, dtype, and device."""
    if not isinstance(targets, torch.Tensor):
        raise TypeError(f"Expected {name} to be a torch.Tensor, got {type(targets).__name__}.")
    if not torch.is_floating_point(targets):
        raise TypeError(f"Expected floating-point tensor for {name}, got dtype {targets.dtype}.")
    if targets.ndim != 2 or targets.shape != (coords.shape[0], 1):
        raise ValueError(
            f"Expected {name} of shape ({coords.shape[0]}, 1), got shape {tuple(targets.shape)}."
        )
    if targets.dtype != coords.dtype:
        raise ValueError(
            f"Dtype mismatch: {name} has dtype {targets.dtype}, expected {coords.dtype}."
        )
    if targets.device != coords.device:
        raise ValueError(
            f"Device mismatch: {name} is on {targets.device}, expected {coords.device}."
        )
    if not torch.all(torch.isfinite(targets)):
        raise ValueError(f"{name} must contain only finite values.")
    return targets


def _validate_spatial_domain(
    coords: torch.Tensor,
    physics_config: HeatTransferConfig,
    name: str,
    check_time: bool = True,
) -> None:
    """Verify coordinates lie within the configured physical domain."""
    x = coords[:, 0]
    y = coords[:, 1]
    if torch.any(x < 0.0) or torch.any(x > physics_config.Lx):
        raise ValueError(f"{name} x-coordinates must lie within [0, {physics_config.Lx}] m.")
    if torch.any(y < 0.0) or torch.any(y > physics_config.Ly):
        raise ValueError(f"{name} y-coordinates must lie within [0, {physics_config.Ly}] m.")
    if check_time:
        t = coords[:, 2]
        if torch.any(t < 0.0) or torch.any(t > physics_config.t_max):
            raise ValueError(f"{name} time values must lie within [0, {physics_config.t_max}] s.")


def compute_pde_loss(
    model: Callable[[torch.Tensor], torch.Tensor],
    collocation_coords: torch.Tensor,
    physics_config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
) -> torch.Tensor:
    """Compute interior heat-equation PDE residual MSE loss (K^2/s^2).

    Reuses ``compute_temperature_derivatives`` and ``compute_heat_equation_residual``
    while preserving higher-order computation graphs back to PINN parameters.
    """
    coords = _validate_coords_tensor(collocation_coords, "collocation_coords")
    _validate_spatial_domain(coords, physics_config, "collocation_coords", check_time=True)

    derivatives = compute_temperature_derivatives(
        model,
        coords,
        create_graph=True,
        retain_graph=True,
    )
    residual = compute_heat_equation_residual(derivatives, alpha=physics_config.alpha)
    return torch.mean(residual.pow(2))


def compute_initial_condition_loss(
    model: Callable[[torch.Tensor], torch.Tensor],
    ic_coords: torch.Tensor,
    physics_config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
) -> torch.Tensor:
    """Compute initial-condition MSE loss at t = 0 against exact initial_temperature (K^2)."""
    coords = _validate_coords_tensor(ic_coords, "ic_coords")
    _validate_spatial_domain(coords, physics_config, "ic_coords", check_time=False)

    if not torch.allclose(coords[:, 2], torch.zeros_like(coords[:, 2]), atol=1e-12, rtol=0.0):
        raise ValueError("Initial-condition coordinates must have time t = 0.0 s.")

    t_pred = model(coords)
    if t_pred.ndim != 2 or t_pred.shape != (coords.shape[0], 1):
        raise ValueError(
            f"Model output must have shape ({coords.shape[0]}, 1), got {tuple(t_pred.shape)}."
        )

    # Evaluate exact analytical initial temperature from existing physics module
    with torch.no_grad():
        x_np = coords[:, 0].detach().cpu().numpy()
        y_np = coords[:, 1].detach().cpu().numpy()
        t_init_np = np.asarray(initial_temperature(x_np, y_np, config=physics_config), dtype=np.float64)
        t_init = torch.as_tensor(t_init_np, dtype=t_pred.dtype, device=t_pred.device).reshape(-1, 1)

    return torch.mean((t_pred - t_init).pow(2))


def compute_boundary_condition_loss(
    model: Callable[[torch.Tensor], torch.Tensor],
    bc_coords: torch.Tensor,
    physics_config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
    edge_tolerance: float = 1e-6,
) -> torch.Tensor:
    """Compute homogeneous Dirichlet boundary-condition MSE loss against Tb (K^2)."""
    coords = _validate_coords_tensor(bc_coords, "bc_coords")
    _validate_spatial_domain(coords, physics_config, "bc_coords", check_time=True)

    x = coords[:, 0]
    y = coords[:, 1]
    on_edge = (
        (torch.abs(x - 0.0) <= edge_tolerance)
        | (torch.abs(x - physics_config.Lx) <= edge_tolerance)
        | (torch.abs(y - 0.0) <= edge_tolerance)
        | (torch.abs(y - physics_config.Ly) <= edge_tolerance)
    )
    if not torch.all(on_edge):
        raise ValueError(
            f"All bc_coords must lie on one of the four domain boundaries within {edge_tolerance} m."
        )

    t_pred = model(coords)
    if t_pred.ndim != 2 or t_pred.shape != (coords.shape[0], 1):
        raise ValueError(
            f"Model output must have shape ({coords.shape[0]}, 1), got {tuple(t_pred.shape)}."
        )

    tb_target = torch.full_like(t_pred, boundary_temperature(physics_config))
    return torch.mean((t_pred - tb_target).pow(2))


def compute_sensor_data_loss(
    model: Callable[[torch.Tensor], torch.Tensor],
    sensor_coords: torch.Tensor,
    sensor_targets: torch.Tensor,
) -> torch.Tensor:
    """Compute supervised sensor MSE loss against observed noisy Kelvin targets (K^2)."""
    coords = _validate_coords_tensor(sensor_coords, "sensor_coords")
    targets = _validate_target_tensor(sensor_targets, coords, "sensor_targets")

    t_pred = model(coords)
    if t_pred.ndim != 2 or t_pred.shape != (coords.shape[0], 1):
        raise ValueError(
            f"Model output must have shape ({coords.shape[0]}, 1), got {tuple(t_pred.shape)}."
        )

    return torch.mean((t_pred - targets).pow(2))


def load_pinn_sensor_training_tensors(
    sensor_csv: Path | str = Path("data/synthetic/sensor_observations.csv"),
    split: str = "train",
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load physical sensor coordinates and noisy Kelvin targets (never exact analytical T)."""
    csv_path = Path(sensor_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Sensor observations CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = ("x", "y", "time", "temperature_noisy", "split")
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {csv_path.name}: {missing}")

    sub = df.loc[df["split"] == split]
    if sub.empty:
        raise ValueError(f"No rows found for split={split!r} in {csv_path.name}.")

    coords_np = sub[["x", "y", "time"]].to_numpy(dtype=np.float64)
    # Strictly use noisy sensor measurements, never exact analytical 'temperature'
    targets_np = sub["temperature_noisy"].to_numpy(dtype=np.float64).reshape(-1, 1)

    if not np.all(np.isfinite(coords_np)) or not np.all(np.isfinite(targets_np)):
        raise ValueError(f"Non-finite values encountered in {csv_path.name}.")

    coords = torch.tensor(coords_np, dtype=dtype, device=device)
    targets = torch.tensor(targets_np, dtype=dtype, device=device)
    return coords, targets


def compute_total_pinn_loss(
    model: Callable[[torch.Tensor], torch.Tensor],
    collocation_coords: torch.Tensor,
    ic_coords: torch.Tensor,
    bc_coords: torch.Tensor,
    sensor_coords: torch.Tensor,
    sensor_targets: torch.Tensor,
    weights: PINNLossWeights = PINNLossWeights(),
    physics_config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
) -> PINNLossBreakdown:
    """Compute weighted total PINN loss and return differentiable component breakdown."""
    if not isinstance(weights, PINNLossWeights):
        raise TypeError(f"weights must be a PINNLossWeights instance, got {type(weights).__name__}.")

    pde_loss = compute_pde_loss(model, collocation_coords, physics_config=physics_config)
    ic_loss = compute_initial_condition_loss(model, ic_coords, physics_config=physics_config)
    bc_loss = compute_boundary_condition_loss(model, bc_coords, physics_config=physics_config)
    data_loss = compute_sensor_data_loss(model, sensor_coords, sensor_targets)

    total_loss = (
        weights.pde * pde_loss
        + weights.ic * ic_loss
        + weights.bc * bc_loss
        + weights.data * data_loss
    )
    return PINNLossBreakdown(
        total_loss=total_loss,
        pde_loss=pde_loss,
        ic_loss=ic_loss,
        bc_loss=bc_loss,
        data_loss=data_loss,
        weights=weights,
    )
