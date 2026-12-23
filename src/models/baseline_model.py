"""Conventional Feedforward Neural Network (FNN) baseline for AeroTwin."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class BaselineModelConfig:
    """Configuration for the conventional data-driven baseline MLP.

    Attributes:
        input_dim: Number of input features (default 3: x_scaled, y_scaled, time_scaled).
        hidden_dims: Widths of consecutive hidden layers (default: 64, 64, 64).
        output_dim: Number of output targets (default 1: temperature_scaled).
    """

    input_dim: int = 3
    hidden_dims: tuple[int, ...] = (64, 64, 64)
    output_dim: int = 1

    def __post_init__(self) -> None:
        """Validate layer dimensions."""
        _validate_positive_int(self.input_dim, "input_dim")
        _validate_positive_int(self.output_dim, "output_dim")
        validated_hidden = _validate_hidden_dims(self.hidden_dims)
        object.__setattr__(self, "hidden_dims", validated_hidden)


def _validate_positive_int(value: int, name: str) -> int:
    """Ensure a dimension argument is a strictly positive integer (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    if value <= 0:
        raise ValueError(f"{name} must be strictly positive, got {value}.")
    return value


def _validate_hidden_dims(hidden_dims: Sequence[int]) -> tuple[int, ...]:
    """Validate and normalize hidden layer dimensions into a tuple of positive ints."""
    if isinstance(hidden_dims, (str, bytes)) or not isinstance(hidden_dims, Sequence):
        raise TypeError("hidden_dims must be a sequence of positive integers.")
    if len(hidden_dims) == 0:
        raise ValueError("hidden_dims must contain at least one hidden layer width.")
    return tuple(_validate_positive_int(width, f"hidden_dims[{idx}]") for idx, width in enumerate(hidden_dims))


class BaselineFNN(nn.Module):
    """Conventional data-driven Feedforward Neural Network baseline.

    Maps normalized coordinates ``(x_scaled, y_scaled, time_scaled)`` to normalized
    temperature ``temperature_scaled`` using fully connected linear layers with
    ReLU activations between hidden layers and a linear output layer.

    This baseline intentionally excludes physics residuals, boundary losses, or
    initial-condition constraints so it can serve as a clean data-only benchmark
    against future Physics-Informed Neural Networks (PINNs).
    """

    def __init__(
        self,
        input_dim: int = 3,
        hidden_dims: Sequence[int] = (64, 64, 64),
        output_dim: int = 1,
    ) -> None:
        super().__init__()
        config = BaselineModelConfig(
            input_dim=input_dim,
            hidden_dims=tuple(hidden_dims) if isinstance(hidden_dims, Sequence) and not isinstance(hidden_dims, (str, bytes)) else hidden_dims,  # type: ignore[arg-type]
            output_dim=output_dim,
        )
        self.input_dim: int = config.input_dim
        self.hidden_dims: tuple[int, ...] = config.hidden_dims
        self.output_dim: int = config.output_dim

        layers: list[nn.Module] = []
        in_features = self.input_dim
        for hidden_width in self.hidden_dims:
            layers.append(nn.Linear(in_features, hidden_width))
            layers.append(nn.ReLU())
            in_features = hidden_width
        layers.append(nn.Linear(in_features, self.output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute forward pass from scaled coordinates to scaled temperature.

        Args:
            x: Input tensor of shape ``(batch_size, input_dim)``.

        Returns:
            Output tensor of shape ``(batch_size, output_dim)``.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Expected input to be a torch.Tensor, got {type(x).__name__}.")
        if x.ndim != 2:
            raise ValueError(
                f"Expected 2D input tensor of shape (batch_size, {self.input_dim}), "
                f"got {x.ndim}D tensor with shape {tuple(x.shape)}."
            )
        if x.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected input feature dimension {self.input_dim}, "
                f"got {x.shape[1]} (shape {tuple(x.shape)})."
            )
        return self.network(x)

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return total number of parameters (trainable only by default)."""
        if trainable_only:
            return sum(param.numel() for param in self.parameters() if param.requires_grad)
        return sum(param.numel() for param in self.parameters())
