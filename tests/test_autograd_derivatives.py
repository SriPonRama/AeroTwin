"""Tests for AeroTwin's PyTorch Autograd temperature derivative engine."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from src.physics import (
    DEFAULT_HEAT_TRANSFER_CONFIG,
    HeatTransferConfig,
    TemperatureDerivatives,
    compute_temperature_derivatives,
    decay_rate,
)


class AnalyticalHeatTorchModel(nn.Module):
    """Test-only differentiable PyTorch implementation of the analytical heat solution."""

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


def _exact_analytical_derivatives(
    coords: torch.Tensor,
    config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
) -> dict[str, torch.Tensor]:
    """Closed-form analytical reference derivatives for (x, y, t) coordinates."""
    x = coords[:, 0:1]
    y = coords[:, 1:2]
    t = coords[:, 2:3]
    lam = decay_rate(config)

    sin_x = torch.sin(math.pi * x / config.Lx)
    cos_x = torch.cos(math.pi * x / config.Lx)
    sin_y = torch.sin(math.pi * y / config.Ly)
    cos_y = torch.cos(math.pi * y / config.Ly)
    exp_t = torch.exp(-lam * t)

    excess = config.delta_T * sin_x * sin_y * exp_t
    temp = config.Tb + excess
    dT_dx = config.delta_T * (math.pi / config.Lx) * cos_x * sin_y * exp_t
    dT_dy = config.delta_T * (math.pi / config.Ly) * sin_x * cos_y * exp_t
    dT_dt = -lam * excess
    d2T_dx2 = -((math.pi / config.Lx) ** 2) * excess
    d2T_dy2 = -((math.pi / config.Ly) ** 2) * excess

    return {
        "temperature": temp,
        "dT_dx": dT_dx,
        "dT_dy": dT_dy,
        "dT_dt": dT_dt,
        "d2T_dx2": d2T_dx2,
        "d2T_dy2": d2T_dy2,
    }


@pytest.mark.parametrize("batch_size", [1, 25])
def test_output_shapes_finiteness_and_non_mutation(batch_size: int) -> None:
    """Checks 1, 4, 5 & 9: Batch shapes (N, 1), finiteness, CPU execution, no caller mutation."""
    torch.manual_seed(42)
    model = AnalyticalHeatTorchModel()
    coords = torch.rand(batch_size, 3, dtype=torch.float64, device="cpu")
    coords[:, 0] *= DEFAULT_HEAT_TRANSFER_CONFIG.Lx
    coords[:, 1] *= DEFAULT_HEAT_TRANSFER_CONFIG.Ly
    coords[:, 2] *= DEFAULT_HEAT_TRANSFER_CONFIG.t_max
    assert coords.requires_grad is False

    derivs = compute_temperature_derivatives(model, coords)
    assert isinstance(derivs, TemperatureDerivatives)
    assert coords.requires_grad is False  # caller tensor unchanged

    for field in (
        derivs.temperature,
        derivs.dT_dx,
        derivs.dT_dy,
        derivs.dT_dt,
        derivs.d2T_dx2,
        derivs.d2T_dy2,
    ):
        assert field.shape == (batch_size, 1)
        assert field.device.type == "cpu"
        assert torch.all(torch.isfinite(field))


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_first_and_second_order_derivatives_match_analytical(dtype: torch.dtype) -> None:
    """Checks 2, 3, 4 & 9: Exact first- and second-order Autograd accuracy on CPU."""
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    model = AnalyticalHeatTorchModel(cfg)

    torch.manual_seed(123)
    coords = torch.rand(32, 3, dtype=dtype, device="cpu")
    coords[:, 0] = (0.05 + 0.90 * coords[:, 0]) * cfg.Lx
    coords[:, 1] = (0.05 + 0.90 * coords[:, 1]) * cfg.Ly
    coords[:, 2] = coords[:, 2] * cfg.t_max

    derivs = compute_temperature_derivatives(model, coords)
    exact = _exact_analytical_derivatives(coords, cfg)

    rtol = 1e-12 if dtype == torch.float64 else 1e-5
    atol = 1e-9 if dtype == torch.float64 else 1e-2

    torch.testing.assert_close(derivs.temperature, exact["temperature"], rtol=rtol, atol=atol)
    torch.testing.assert_close(derivs.dT_dx, exact["dT_dx"], rtol=rtol, atol=atol)
    torch.testing.assert_close(derivs.dT_dy, exact["dT_dy"], rtol=rtol, atol=atol)
    torch.testing.assert_close(derivs.dT_dt, exact["dT_dt"], rtol=rtol, atol=atol)
    torch.testing.assert_close(derivs.d2T_dx2, exact["d2T_dx2"], rtol=rtol, atol=atol)
    torch.testing.assert_close(derivs.d2T_dy2, exact["d2T_dy2"], rtol=rtol, atol=atol)


def test_computation_graph_preserved_for_trainable_parameters() -> None:
    """Check 8: Downstream training loss through second derivatives updates model parameters."""
    torch.manual_seed(7)
    smooth_net = nn.Sequential(
        nn.Linear(3, 16),
        nn.Tanh(),
        nn.Linear(16, 16),
        nn.Tanh(),
        nn.Linear(16, 1),
    )
    coords = torch.rand(12, 3, dtype=torch.float32, device="cpu")

    derivs = compute_temperature_derivatives(smooth_net, coords, create_graph=True)
    # Test backprop through temperature + first and second derivatives without training
    combined_proxy = (
        derivs.temperature.pow(2).mean()
        + derivs.dT_dt.pow(2).mean()
        + derivs.dT_dx.pow(2).mean()
        + derivs.dT_dy.pow(2).mean()
        + derivs.d2T_dx2.pow(2).mean()
        + derivs.d2T_dy2.pow(2).mean()
    )
    combined_proxy.backward()

    for name, param in smooth_net.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.all(torch.isfinite(param.grad)), f"Non-finite gradient for {name}"
        assert torch.any(param.grad != 0.0), f"Unexpected zero gradient for {name}"


def test_invalid_inputs_and_model_outputs_raise_clear_errors() -> None:
    """Checks 6 & 7: Bad coordinate shapes/dtypes/values and bad model outputs rejected."""
    model = AnalyticalHeatTorchModel()

    with pytest.raises(TypeError, match="torch.Tensor"):
        compute_temperature_derivatives(model, [[0.005, 0.005, 0.5]])  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="floating-point"):
        compute_temperature_derivatives(model, torch.ones(4, 3, dtype=torch.int64))

    for bad_shape in ((3,), (4, 2), (4, 4), (2, 2, 3), (0, 3)):
        with pytest.raises(ValueError):
            compute_temperature_derivatives(model, torch.zeros(bad_shape, dtype=torch.float32))

    bad_nan = torch.tensor([[0.005, float("nan"), 0.5]], dtype=torch.float32)
    with pytest.raises(ValueError, match="finite"):
        compute_temperature_derivatives(model, bad_nan)

    coords = torch.rand(4, 3, dtype=torch.float32)

    # Wrong model output shape
    bad_shape_model = lambda c: c[:, 0]  # (4,) instead of (4, 1)
    with pytest.raises(ValueError, match="shape"):
        compute_temperature_derivatives(bad_shape_model, coords)

    # Non-differentiable detached model output
    detached_model = lambda c: c[:, 0:1].detach()
    with pytest.raises(RuntimeError, match="not differentiable"):
        compute_temperature_derivatives(detached_model, coords)

    # Gradient mode disabled externally
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="disabled"):
            compute_temperature_derivatives(model, coords)
