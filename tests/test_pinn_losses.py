"""Unit and integration tests for AeroTwin's physics-informed loss components."""

from __future__ import annotations

import math

import pandas as pd
import pytest
import torch
from torch import nn

from src.models import (
    PINNLossBreakdown,
    PINNLossWeights,
    PINNModel,
    compute_boundary_condition_loss,
    compute_initial_condition_loss,
    compute_pde_loss,
    compute_sensor_data_loss,
    compute_total_pinn_loss,
    load_pinn_sensor_training_tensors,
)
from src.physics import DEFAULT_HEAT_TRANSFER_CONFIG, HeatTransferConfig, decay_rate


class AnalyticalHeatTorchModel(nn.Module):
    """Test-only differentiable analytical heat-transfer solution in physical units."""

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
    """Deliberately wrong decay-rate test model violating the heat PDE."""

    def __init__(self, config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG) -> None:
        super().__init__()
        self.config = config
        self.wrong_lam = 0.5 * decay_rate(config)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        x = coords[:, 0:1]
        y = coords[:, 1:2]
        t = coords[:, 2:3]
        spatial = torch.sin(math.pi * x / self.config.Lx) * torch.sin(math.pi * y / self.config.Ly)
        return self.config.Tb + self.config.delta_T * spatial * torch.exp(-self.wrong_lam * t)


def _make_sample_batches(
    dtype: torch.dtype = torch.float64,
    config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(42)

    colloc = torch.rand(32, 3, dtype=dtype)
    colloc[:, 0] = (0.05 + 0.90 * colloc[:, 0]) * config.Lx
    colloc[:, 1] = (0.05 + 0.90 * colloc[:, 1]) * config.Ly
    colloc[:, 2] *= config.t_max

    ic = torch.rand(16, 3, dtype=dtype)
    ic[:, 0] *= config.Lx
    ic[:, 1] *= config.Ly
    ic[:, 2] = 0.0

    # Points on all four edges (left, right, bottom, top)
    bc = torch.tensor(
        [
            [0.0, 0.002, 0.2],
            [0.0, 0.007, 1.1],
            [config.Lx, 0.003, 0.4],
            [config.Lx, 0.008, 1.6],
            [0.002, 0.0, 0.3],
            [0.008, 0.0, 1.4],
            [0.004, config.Ly, 0.7],
            [0.009, config.Ly, 1.9],
        ],
        dtype=dtype,
    )

    sensor_coords = torch.rand(20, 3, dtype=dtype)
    sensor_coords[:, 0] *= config.Lx
    sensor_coords[:, 1] *= config.Ly
    sensor_coords[:, 2] *= config.t_max

    with torch.no_grad():
        exact = AnalyticalHeatTorchModel(config)(sensor_coords)
        noise = 2.0 * torch.randn_like(exact)
        sensor_targets = exact + noise

    return colloc, ic, bc, sensor_coords, sensor_targets


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_analytical_model_losses_near_zero(dtype: torch.dtype) -> None:
    """Checks 1, 3, 4, 9 & 10: Analytical model gives ~0 PDE, IC, and BC scalar losses."""
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    model = AnalyticalHeatTorchModel(cfg)
    colloc, ic, bc, _, _ = _make_sample_batches(dtype=dtype, config=cfg)

    pde_loss = compute_pde_loss(model, colloc, physics_config=cfg)
    ic_loss = compute_initial_condition_loss(model, ic, physics_config=cfg)
    bc_loss = compute_boundary_condition_loss(model, bc, physics_config=cfg)

    for loss_tensor in (pde_loss, ic_loss, bc_loss):
        assert loss_tensor.shape == ()
        assert loss_tensor.dtype == dtype
        assert torch.isfinite(loss_tensor)

    if dtype == torch.float64:
        assert float(pde_loss.item()) < 1e-22
        assert float(ic_loss.item()) < 1e-24
        assert float(bc_loss.item()) < 1e-24
    else:
        assert float(pde_loss.item()) < 1e-7
        assert float(ic_loss.item()) < 1e-8
        assert float(bc_loss.item()) < 1e-8


def test_non_physical_model_produces_large_pde_loss() -> None:
    """Check 2: Non-physical PDE violation produces clearly nonzero PDE loss."""
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    model = NonPhysicalHeatModel(cfg)
    colloc, _, _, _, _ = _make_sample_batches(dtype=torch.float64, config=cfg)

    pde_loss = compute_pde_loss(model, colloc, physics_config=cfg)
    assert pde_loss.shape == ()
    assert float(pde_loss.item()) > 1e3


def test_sensor_loss_uses_noisy_observations_not_exact_analytical() -> None:
    """Check 5: Loader selects temperature_noisy for train split and loss matches noisy MSE."""
    coords, targets = load_pinn_sensor_training_tensors(
        "data/synthetic/sensor_observations.csv",
        split="train",
        dtype=torch.float64,
    )
    assert coords.shape == (500, 3)
    assert targets.shape == (500, 1)

    raw_df = pd.read_csv("data/synthetic/sensor_observations.csv")
    train_df = raw_df.loc[raw_df["split"] == "train"]
    noisy_expected = torch.tensor(
        train_df["temperature_noisy"].to_numpy(), dtype=torch.float64
    ).reshape(-1, 1)
    exact_temp = torch.tensor(
        train_df["temperature"].to_numpy(), dtype=torch.float64
    ).reshape(-1, 1)

    torch.testing.assert_close(targets, noisy_expected, rtol=1e-12, atol=1e-12)
    assert not torch.allclose(targets, exact_temp)

    # Analytical model vs noisy sensors should match variance of sensor noise (~4 K^2), not 0
    model = AnalyticalHeatTorchModel()
    data_loss = compute_sensor_data_loss(model, coords, targets)
    expected_noise_mse = float(torch.mean((exact_temp - noisy_expected).pow(2)).item())
    assert float(data_loss.item()) == pytest.approx(expected_noise_mse, rel=1e-12, abs=1e-12)
    assert float(data_loss.item()) > 1.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_weighted_total_loss_and_gradient_flow_on_pinn(dtype: torch.dtype) -> None:
    """Checks 6, 9, 10, 11 & 12: Weighted sum exact, graph preserved, finite grads reach PINN."""
    torch.manual_seed(7)
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    model = PINNModel().to(dtype=dtype)
    colloc, ic, bc, sensor_coords, sensor_targets = _make_sample_batches(dtype=dtype, config=cfg)

    weights = PINNLossWeights(pde=1e-4, ic=2.5, bc=3.0, data=0.5)
    breakdown = compute_total_pinn_loss(
        model=model,
        collocation_coords=colloc,
        ic_coords=ic,
        bc_coords=bc,
        sensor_coords=sensor_coords,
        sensor_targets=sensor_targets,
        weights=weights,
        physics_config=cfg,
    )
    assert isinstance(breakdown, PINNLossBreakdown)

    for tensor in (
        breakdown.total_loss,
        breakdown.pde_loss,
        breakdown.ic_loss,
        breakdown.bc_loss,
        breakdown.data_loss,
    ):
        assert tensor.shape == ()
        assert tensor.dtype == dtype
        assert torch.isfinite(tensor)
        assert tensor.requires_grad is True
        assert tensor.grad_fn is not None

    independent_sum = (
        weights.pde * breakdown.pde_loss.item()
        + weights.ic * breakdown.ic_loss.item()
        + weights.bc * breakdown.bc_loss.item()
        + weights.data * breakdown.data_loss.item()
    )
    assert float(breakdown.total_loss.item()) == pytest.approx(independent_sum, rel=1e-6, abs=1e-6)

    # Backpropagate composite objective (no optimizer step / training performed)
    breakdown.total_loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.all(torch.isfinite(param.grad)), f"Non-finite gradient for {name}"
        assert torch.any(param.grad != 0.0), f"Zero gradient for {name}"


def test_invalid_weights_and_inputs_rejected() -> None:
    """Checks 7 & 8: Negative/non-finite weights and empty/invalid tensors fail clearly."""
    for bad_w in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            PINNLossWeights(pde=bad_w)
    with pytest.raises(TypeError):
        PINNLossWeights(bc=True)  # type: ignore[arg-type]

    model = PINNModel()
    colloc, ic, bc, sensor_coords, sensor_targets = _make_sample_batches(dtype=torch.float32)

    # Empty tensors
    with pytest.raises(ValueError, match="at least one sample"):
        compute_pde_loss(model, torch.empty(0, 3, dtype=torch.float32))
    with pytest.raises(ValueError, match="at least one sample"):
        compute_sensor_data_loss(model, torch.empty(0, 3, dtype=torch.float32), torch.empty(0, 1))

    # Wrong shapes
    with pytest.raises(ValueError, match="shape"):
        compute_initial_condition_loss(model, torch.zeros(4, 2, dtype=torch.float32))
    with pytest.raises(ValueError, match="shape"):
        compute_sensor_data_loss(model, sensor_coords, torch.zeros(20, dtype=torch.float32))

    # Non-zero time in IC
    bad_ic = ic.clone()
    bad_ic[0, 2] = 0.1
    with pytest.raises(ValueError, match="time t = 0.0"):
        compute_initial_condition_loss(model, bad_ic)

    # Interior point mistakenly passed to BC loss
    bad_bc = bc.clone()
    bad_bc[0, 0] = 0.005
    bad_bc[0, 1] = 0.005
    with pytest.raises(ValueError, match="four domain boundaries"):
        compute_boundary_condition_loss(model, bad_bc)

    # Out-of-domain coordinate
    bad_colloc = colloc.clone()
    bad_colloc[0, 0] = 0.02
    with pytest.raises(ValueError, match="x-coordinates"):
        compute_pde_loss(model, bad_colloc)

    # Wrong target dtype
    with pytest.raises(ValueError, match="Dtype mismatch"):
        compute_sensor_data_loss(model, sensor_coords, sensor_targets.double())
