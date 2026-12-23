"""Unit tests for AeroTwin conventional baseline FNN architecture."""

from __future__ import annotations

import pytest
import torch

from src.models import BaselineFNN, BaselineModelConfig


def test_model_initializes_with_default_architecture() -> None:
    """Check 1 & 10: Default 3 -> 64 -> 64 -> 64 -> 1 initializes with 8,641 params."""
    model = BaselineFNN()
    assert model.input_dim == 3
    assert model.hidden_dims == (64, 64, 64)
    assert model.output_dim == 1

    # (3*64+64) + (64*64+64) + (64*64+64) + (64*1+1) = 256 + 4160 + 4160 + 65 = 8641
    assert model.count_parameters() == 8641
    assert model.count_parameters(trainable_only=False) == 8641


@pytest.mark.parametrize("batch_size", [1, 16, 128])
def test_forward_pass_shapes_and_finiteness(batch_size: int) -> None:
    """Checks 2, 3, 4, 5 & 6: Forward pass handles batch_size 1 and larger batches."""
    torch.manual_seed(42)
    model = BaselineFNN()
    x = torch.randn(batch_size, 3, dtype=torch.float32)

    out = model(x)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (batch_size, 1)
    assert out.dtype == torch.float32
    assert torch.all(torch.isfinite(out))


def test_gradients_flow_through_all_parameters() -> None:
    """Check 7: Backpropagation produces finite non-None gradients on all parameters."""
    torch.manual_seed(42)
    model = BaselineFNN()
    x = torch.randn(8, 3, dtype=torch.float32)

    out = model(x)
    loss = out.pow(2).mean()
    loss.backward()

    for name, param in model.named_parameters():
        assert param.requires_grad
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.all(torch.isfinite(param.grad)), f"Non-finite gradient for {name}"


def test_configurable_hidden_dimensions_and_parameter_count() -> None:
    """Checks 8 & 10: Custom hidden layer widths build and report exact param count."""
    model = BaselineFNN(input_dim=3, hidden_dims=(32, 16), output_dim=1)
    assert model.hidden_dims == (32, 16)

    # (3*32+32) + (32*16+16) + (16*1+1) = 128 + 528 + 17 = 673
    assert model.count_parameters() == 673

    x = torch.randn(5, 3, dtype=torch.float32)
    out = model(x)
    assert out.shape == (5, 1)
    assert torch.all(torch.isfinite(out))


@pytest.mark.parametrize(
    "bad_tensor",
    [
        torch.randn(3),
        torch.randn(4, 2),
        torch.randn(4, 4),
        torch.randn(2, 4, 3),
    ],
)
def test_invalid_input_dimensions_raise_value_error(bad_tensor: torch.Tensor) -> None:
    """Check 9: Invalid input ranks or feature dimensions raise clear ValueError."""
    model = BaselineFNN()
    with pytest.raises(ValueError):
        model(bad_tensor)


def test_invalid_architecture_configurations_rejected() -> None:
    """Verify invalid model dimensions and non-tensor inputs fail clearly."""
    with pytest.raises(ValueError):
        BaselineFNN(input_dim=0)

    with pytest.raises(ValueError):
        BaselineFNN(output_dim=-1)

    with pytest.raises(ValueError):
        BaselineFNN(hidden_dims=())

    with pytest.raises(ValueError):
        BaselineFNN(hidden_dims=(64, 0))

    with pytest.raises(TypeError):
        BaselineModelConfig(input_dim=True)  # type: ignore[arg-type]

    model = BaselineFNN()
    with pytest.raises(TypeError):
        model([[0.1, 0.2, 0.3]])  # type: ignore[arg-type]
