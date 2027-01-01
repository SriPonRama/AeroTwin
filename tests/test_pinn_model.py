"""Unit and Autograd-compatibility tests for AeroTwin's PINNModel."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from src.models import PINNModel, PINNModelConfig
from src.physics import (
    DEFAULT_HEAT_TRANSFER_CONFIG,
    TemperatureDerivatives,
    compute_temperature_derivatives,
)


def test_default_pinn_architecture_and_parameter_count() -> None:
    """Checks 1 & 3: Default 3 -> 64 -> 64 -> 64 -> 1 with Tanh activations and 8,641 params."""
    model = PINNModel()
    assert model.input_dim == 3
    assert model.hidden_dims == (64, 64, 64)
    assert model.output_dim == 1
    assert model.count_parameters() == 8641
    assert model.count_parameters(trainable_only=False) == 8641

    activations = [m for m in model.network if isinstance(m, nn.Tanh)]
    linears = [m for m in model.network if isinstance(m, nn.Linear)]
    assert len(activations) == 3
    assert len(linears) == 4
    assert not isinstance(model.network[-1], nn.Tanh)


def test_configurable_hidden_dims_and_from_config() -> None:
    """Checks 2 & 3: Custom hidden layers and PINNModelConfig construction."""
    cfg = PINNModelConfig(input_dim=3, hidden_dims=(32, 16), output_dim=1)
    model = PINNModel.from_config(cfg)
    assert model.hidden_dims == (32, 16)
    # (3*32+32) + (32*16+16) + (16*1+1) = 128 + 528 + 17 = 673
    assert model.count_parameters() == 673


@pytest.mark.parametrize("batch_size", [1, 16, 64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_forward_shapes_finiteness_and_dtypes(batch_size: int, dtype: torch.dtype) -> None:
    """Checks 4, 5 & 6: Forward pass handles batch sizes and float32/float64 cleanly."""
    torch.manual_seed(42)
    model = PINNModel().to(dtype=dtype)
    coords = torch.rand(batch_size, 3, dtype=dtype, device="cpu")
    coords[:, 0] *= DEFAULT_HEAT_TRANSFER_CONFIG.Lx
    coords[:, 1] *= DEFAULT_HEAT_TRANSFER_CONFIG.Ly
    coords[:, 2] *= DEFAULT_HEAT_TRANSFER_CONFIG.t_max

    out = model(coords)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (batch_size, 1)
    assert out.dtype == dtype
    assert torch.all(torch.isfinite(out))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_first_and_second_order_autograd_compatibility(dtype: torch.dtype) -> None:
    """Checks 6, 7 & 8: compute_temperature_derivatives yields non-zero finite 1st & 2nd derivs."""
    torch.manual_seed(123)
    model = PINNModel().to(dtype=dtype)
    coords = torch.rand(20, 3, dtype=dtype, device="cpu")
    coords[:, 0] *= DEFAULT_HEAT_TRANSFER_CONFIG.Lx
    coords[:, 1] *= DEFAULT_HEAT_TRANSFER_CONFIG.Ly
    coords[:, 2] *= DEFAULT_HEAT_TRANSFER_CONFIG.t_max

    derivs = compute_temperature_derivatives(model, coords, create_graph=True)
    assert isinstance(derivs, TemperatureDerivatives)

    for tensor in (
        derivs.temperature,
        derivs.dT_dx,
        derivs.dT_dy,
        derivs.dT_dt,
        derivs.d2T_dx2,
        derivs.d2T_dy2,
    ):
        assert tensor.shape == (20, 1)
        assert tensor.dtype == dtype
        assert torch.all(torch.isfinite(tensor))

    # Tanh produces genuinely non-vanishing first and second spatial derivatives
    assert torch.any(derivs.dT_dx != 0.0)
    assert torch.any(derivs.dT_dy != 0.0)
    assert torch.any(derivs.dT_dt != 0.0)
    assert torch.any(derivs.d2T_dx2 != 0.0)
    assert torch.any(derivs.d2T_dy2 != 0.0)


def test_gradient_propagation_to_trainable_parameters() -> None:
    """Check 9: Differentiable test objective propagates finite non-zero gradients to all weights."""
    torch.manual_seed(7)
    model = PINNModel()
    coords = torch.rand(12, 3, dtype=torch.float32, device="cpu")
    coords[:, 0] *= DEFAULT_HEAT_TRANSFER_CONFIG.Lx
    coords[:, 1] *= DEFAULT_HEAT_TRANSFER_CONFIG.Ly
    coords[:, 2] *= DEFAULT_HEAT_TRANSFER_CONFIG.t_max

    derivs = compute_temperature_derivatives(model, coords, create_graph=True)
    test_objective = (
        derivs.temperature.pow(2).mean()
        + derivs.dT_dt.pow(2).mean()
        + derivs.d2T_dx2.pow(2).mean()
        + derivs.d2T_dy2.pow(2).mean()
    )
    test_objective.backward()

    for name, param in model.named_parameters():
        assert param.requires_grad
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.all(torch.isfinite(param.grad)), f"Non-finite gradient for {name}"
        assert torch.any(param.grad != 0.0), f"Zero gradient for {name}"


def test_invalid_configurations_and_inputs_rejected() -> None:
    """Check 10: Invalid configs and malformed forward inputs fail with clear errors."""
    with pytest.raises(ValueError):
        PINNModel(input_dim=0)
    with pytest.raises(ValueError):
        PINNModel(output_dim=-2)
    with pytest.raises(ValueError):
        PINNModel(hidden_dims=())
    with pytest.raises(ValueError):
        PINNModel(hidden_dims=(64, 0))
    with pytest.raises(TypeError):
        PINNModelConfig(input_dim=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        PINNModel.from_config("bad_config")  # type: ignore[arg-type]

    model = PINNModel()
    with pytest.raises(TypeError, match="torch.Tensor"):
        model([[0.005, 0.005, 0.5]])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="floating-point"):
        model(torch.ones(4, 3, dtype=torch.int64))
    for bad_shape in ((3,), (4, 2), (4, 4), (2, 2, 3), (0, 3)):
        with pytest.raises(ValueError):
            model(torch.zeros(bad_shape, dtype=torch.float32))
