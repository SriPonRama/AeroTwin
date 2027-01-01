"""Physics-Informed Neural Network (PINN) architecture for AeroTwin."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from src.models.baseline_model import _validate_hidden_dims, _validate_positive_int


@dataclass(frozen=True)
class PINNModelConfig:
    """Configuration for AeroTwin's Physics-Informed Neural Network architecture.

    Unlike ``BaselineModelConfig`` (which operates on normalized coordinates and
    z-score temperature targets), ``PINNModelConfig`` defines a network taking
    physical space-time coordinates ``(x [m], y [m], t [s])`` and outputting
    physical temperature ``T [K]`` directly so the Autograd derivative engine
    and PDE residual operate in physical units without hidden scaling.

    Attributes:
        input_dim: Number of physical input coordinates (default 3: x, y, t).
        hidden_dims: Widths of consecutive tanh-activated hidden layers.
        output_dim: Number of physical temperature outputs (default 1: T in K).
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


class PINNModel(nn.Module):
    """Physics-Informed Neural Network for 2D transient heat conduction.

    Maps physical coordinates ``(x [m], y [m], t [s])`` of shape
    ``(batch_size, 3)`` directly to physical temperature ``T [K]`` of shape
    ``(batch_size, 1)`` using fully connected linear layers with smooth
    ``tanh`` hidden activations and an unconstrained linear output layer.

    Smooth ``tanh`` activations are used instead of ``ReLU`` so that second-order
    spatial derivatives (``d^2T/dx^2`` and ``d^2T/dy^2``) computed via PyTorch
    Autograd are continuous and non-vanishing across the domain.
    """

    def __init__(
        self,
        input_dim: int = 3,
        hidden_dims: Sequence[int] = (64, 64, 64),
        output_dim: int = 1,
    ) -> None:
        super().__init__()
        if isinstance(hidden_dims, Sequence) and not isinstance(hidden_dims, (str, bytes)):
            normalized_hidden: Sequence[int] = tuple(hidden_dims)
        else:
            normalized_hidden = hidden_dims

        config = PINNModelConfig(
            input_dim=input_dim,
            hidden_dims=normalized_hidden,  # type: ignore[arg-type]
            output_dim=output_dim,
        )
        self.config: PINNModelConfig = config
        self.input_dim: int = config.input_dim
        self.hidden_dims: tuple[int, ...] = config.hidden_dims
        self.output_dim: int = config.output_dim

        layers: list[nn.Module] = []
        in_features = self.input_dim
        for hidden_width in self.hidden_dims:
            layers.append(nn.Linear(in_features, hidden_width))
            layers.append(nn.Tanh())
            in_features = hidden_width
        layers.append(nn.Linear(in_features, self.output_dim))

        self.network = nn.Sequential(*layers)

    @classmethod
    def from_config(cls, config: PINNModelConfig) -> PINNModel:
        """Construct a PINNModel from an existing PINNModelConfig instance."""
        if not isinstance(config, PINNModelConfig):
            raise TypeError(f"Expected PINNModelConfig, got {type(config).__name__}.")
        return cls(
            input_dim=config.input_dim,
            hidden_dims=config.hidden_dims,
            output_dim=config.output_dim,
        )

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Predict physical temperature T (K) from physical coordinates (x, y, t).

        Args:
            coords: Floating-point tensor of shape ``(batch_size, input_dim)``
                ordered as ``(x [m], y [m], t [s])``.

        Returns:
            Predicted temperature tensor of shape ``(batch_size, output_dim)`` in K.
        """
        if not isinstance(coords, torch.Tensor):
            raise TypeError(f"Expected coords to be a torch.Tensor, got {type(coords).__name__}.")
        if not torch.is_floating_point(coords):
            raise TypeError(f"Expected floating-point coords tensor, got dtype {coords.dtype}.")
        if coords.ndim != 2:
            raise ValueError(
                f"Expected 2D input tensor of shape (batch_size, {self.input_dim}), "
                f"got {coords.ndim}D tensor with shape {tuple(coords.shape)}."
            )
        if coords.shape[0] == 0:
            raise ValueError("coords batch size must be at least 1.")
        if coords.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected input feature dimension {self.input_dim}, "
                f"got {coords.shape[1]} (shape {tuple(coords.shape)})."
            )
        return self.network(coords)

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return total number of parameters (trainable only by default)."""
        if trainable_only:
            return sum(param.numel() for param in self.parameters() if param.requires_grad)
        return sum(param.numel() for param in self.parameters())
