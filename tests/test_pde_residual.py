"""Tests for AeroTwin's 2D transient heat-equation PDE residual module."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from src.physics import (
    DEFAULT_HEAT_TRANSFER_CONFIG,
    HeatTransferConfig,
    TemperatureDerivatives,
    compute_heat_equation_residual,
    compute_temperature_derivatives,
    decay_rate,
    summarize_residual,
)


class AnalyticalHeatTorchModel(nn.Module):
    """Test-only differentiable analytical heat-transfer model in physical units."""

    def __init__(self, config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG) -> None:
        super().__init__()
        self.config = config
        self.lam = decay_rate(config)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        x = coords[:, 0:1]
        y = coords[:, 1:2]
        t = coords[:, 2:3]
        spatial = torch.sin(math.pi * x / self.config.Lx) * torch.sin(math.pi * y / self.config.Ly)
        return self.config.Tb + self.config.delta_T * spatial * torch.exp(-self.lam * t)


class NonPhysicalHeatModel(nn.Module):
    """Deliberately non-physical test model that violates the 2D heat equation."""

    def __init__(self, config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG) -> None:
        super().__init__()
        self.config = config
        # Uses wrong decay rate (0.5 * lam) so dT/dt != alpha * (d2T/dx2 + d2T/dy2)
        self.wrong_lam = 0.5 * decay_rate(config)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        x = coords[:, 0:1]
        y = coords[:, 1:2]
        t = coords[:, 2:3]
        spatial = torch.sin(math.pi * x / self.config.Lx) * torch.sin(math.pi * y / self.config.Ly)
        return self.config.Tb + self.config.delta_T * spatial * torch.exp(-self.wrong_lam * t)


def _sample_interior_coords(
    n_points: int = 100,
    dtype: torch.dtype = torch.float64,
    config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
) -> torch.Tensor:
    torch.manual_seed(42)
    coords = torch.rand(n_points, 3, dtype=dtype, device="cpu")
    coords[:, 0] = (0.05 + 0.90 * coords[:, 0]) * config.Lx
    coords[:, 1] = (0.05 + 0.90 * coords[:, 1]) * config.Ly
    coords[:, 2] = coords[:, 2] * config.t_max
    return coords


def test_analytical_solution_residual_near_zero_float64() -> None:
    """Checks 1, 2, 3 & 8: Analytical solution satisfies PDE with near-zero residual on CPU."""
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    model = AnalyticalHeatTorchModel(cfg)
    coords = _sample_interior_coords(n_points=100, dtype=torch.float64, config=cfg)

    derivs = compute_temperature_derivatives(model, coords)
    residual = compute_heat_equation_residual(derivs, alpha=cfg.alpha)

    assert residual.shape == (100, 1)
    assert residual.dtype == torch.float64
    assert residual.device.type == "cpu"
    assert torch.all(torch.isfinite(residual))

    stats = summarize_residual(residual)
    assert stats["n_points"] == 100
    assert stats["dtype"] == "torch.float64"
    # Second derivatives are O(1e7 K/m^2) * alpha(1e-5) = O(1e2 K/s), so float64 precision ~1e-13 K/s
    assert stats["max_abs_residual_K_per_s"] < 1e-11
    assert stats["mean_abs_residual_K_per_s"] < 1e-12
    assert stats["rms_residual_K_per_s"] < 1e-12


def test_non_physical_model_produces_meaningfully_nonzero_residual() -> None:
    """Check 4: Deliberately wrong PDE decay rate produces large nonzero residual."""
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    model = NonPhysicalHeatModel(cfg)
    coords = _sample_interior_coords(n_points=64, dtype=torch.float64, config=cfg)

    derivs = compute_temperature_derivatives(model, coords)
    residual = compute_heat_equation_residual(derivs, alpha=cfg.alpha)

    stats = summarize_residual(residual)
    assert stats["max_abs_residual_K_per_s"] > 50.0
    assert stats["mean_abs_residual_K_per_s"] > 10.0
    assert stats["rms_residual_K_per_s"] > 10.0


def test_computation_graph_preserved_through_residual() -> None:
    """Checks 7 & 8: Residual preserves autograd graph back to trainable weights on CPU."""
    torch.manual_seed(7)
    smooth_net = nn.Sequential(
        nn.Linear(3, 16),
        nn.Tanh(),
        nn.Linear(16, 16),
        nn.Tanh(),
        nn.Linear(16, 1),
    )
    coords = _sample_interior_coords(n_points=16, dtype=torch.float32)

    derivs = compute_temperature_derivatives(smooth_net, coords, create_graph=True)
    residual = compute_heat_equation_residual(derivs, alpha=DEFAULT_HEAT_TRANSFER_CONFIG.alpha)

    assert residual.requires_grad is True
    assert residual.grad_fn is not None

    # Verify backpropagation through residual reaches all derivative-coupled parameters
    # (final output bias '4.bias' is an additive constant annihilated by d/dt and d2/dx2)
    proxy_scalar = residual.pow(2).mean()
    proxy_scalar.backward()

    for name, param in smooth_net.named_parameters():
        if name == "4.bias":
            assert param.grad is None
        else:
            assert param.grad is not None, f"Missing gradient for {name}"
            assert torch.all(torch.isfinite(param.grad)), f"Non-finite gradient for {name}"
            assert torch.any(param.grad != 0.0), f"Zero gradient for {name}"


def test_invalid_alpha_and_invalid_derivatives_rejected() -> None:
    """Checks 5 & 6: Non-positive/non-finite alpha and bad derivative inputs fail clearly."""
    valid_t = torch.ones(4, 1, dtype=torch.float64)
    valid_derivs = TemperatureDerivatives(
        temperature=valid_t,
        dT_dx=valid_t,
        dT_dy=valid_t,
        dT_dt=valid_t,
        d2T_dx2=valid_t,
        d2T_dy2=valid_t,
    )

    for bad_alpha in (0.0, -1e-5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            compute_heat_equation_residual(valid_derivs, alpha=bad_alpha)

    with pytest.raises(TypeError):
        compute_heat_equation_residual(valid_derivs, alpha=True)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        compute_heat_equation_residual("not_derivatives", alpha=1e-5)  # type: ignore[arg-type]

    # Shape mismatch across derivative tensors
    bad_shape_derivs = TemperatureDerivatives(
        temperature=valid_t,
        dT_dx=valid_t,
        dT_dy=valid_t,
        dT_dt=valid_t,
        d2T_dx2=torch.ones(5, 1, dtype=torch.float64),
        d2T_dy2=valid_t,
    )
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_heat_equation_residual(bad_shape_derivs, alpha=1e-5)

    # Dtype mismatch across derivative tensors
    bad_dtype_derivs = TemperatureDerivatives(
        temperature=valid_t,
        dT_dx=valid_t,
        dT_dy=valid_t,
        dT_dt=valid_t,
        d2T_dx2=torch.ones(4, 1, dtype=torch.float32),
        d2T_dy2=valid_t,
    )
    with pytest.raises(ValueError, match="Dtype mismatch"):
        compute_heat_equation_residual(bad_dtype_derivs, alpha=1e-5)

    # Non-finite derivative tensor
    nan_t = valid_t.clone()
    nan_t[0, 0] = float("nan")
    bad_nan_derivs = TemperatureDerivatives(
        temperature=valid_t,
        dT_dx=valid_t,
        dT_dy=valid_t,
        dT_dt=nan_t,
        d2T_dx2=valid_t,
        d2T_dy2=valid_t,
    )
    with pytest.raises(ValueError, match="finite"):
        compute_heat_equation_residual(bad_nan_derivs, alpha=1e-5)
