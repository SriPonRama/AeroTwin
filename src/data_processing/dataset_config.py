"""Centralized configuration for AeroTwin synthetic thermal dataset generation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final

from src.physics.config import HeatTransferConfig


@dataclass(frozen=True)
class SyntheticDatasetConfig:
    """Reproducible sampling and grid configuration for synthetic PINN datasets.

    Physical parameters remain separated in :class:`src.physics.config.HeatTransferConfig`.

    Attributes:
        dataset_name: Human-readable dataset collection name.
        version: Semantic version of the dataset generation schema.
        random_seed: Seed passed to NumPy's deterministic random generator.
        n_train_sensors: Number of noisy sensor observations in the training split.
        n_val_sensors: Number of noisy sensor observations in the validation split.
        n_collocation: Number of interior space-time PDE collocation points.
        n_boundary: Number of points distributed across the four spatial boundaries.
        n_initial: Number of spatial points sampled at t = 0.
        n_ref_x: Number of structured reference grid points along x.
        n_ref_y: Number of structured reference grid points along y.
        ref_times: Reference time snapshots in seconds (s).
        noise_mean: Mean of additive Gaussian sensor noise in Kelvin (K).
        noise_std: Standard deviation of additive Gaussian sensor noise in Kelvin (K).
        boundary_margin_fraction: Small relative inset used to keep strictly interior
            collocation points and open-edge boundary points away from corners/edges.
    """

    dataset_name: str = "AeroTwin 2D Transient Heat Conduction Synthetic Dataset"
    version: str = "1.0.0"
    random_seed: int = 42
    n_train_sensors: int = 500
    n_val_sensors: int = 100
    n_collocation: int = 10_000
    n_boundary: int = 1_000
    n_initial: int = 1_000
    n_ref_x: int = 101
    n_ref_y: int = 101
    ref_times: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0)
    noise_mean: float = 0.0
    noise_std: float = 2.0
    boundary_margin_fraction: float = 1e-9

    def __post_init__(self) -> None:
        """Validate dataset counts, noise parameters, and grid dimensions."""
        int_counts = (
            ("n_train_sensors", self.n_train_sensors, 1),
            ("n_val_sensors", self.n_val_sensors, 1),
            ("n_collocation", self.n_collocation, 1),
            ("n_boundary", self.n_boundary, 4),
            ("n_initial", self.n_initial, 1),
            ("n_ref_x", self.n_ref_x, 2),
            ("n_ref_y", self.n_ref_y, 2),
        )
        for name, value, min_val in int_counts:
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
            if value < min_val:
                raise ValueError(f"{name} must be at least {min_val}, got {value}.")

        if not isinstance(self.random_seed, int) or isinstance(self.random_seed, bool) or self.random_seed < 0:
            raise ValueError(f"random_seed must be a non-negative integer, got {self.random_seed}.")

        if not math.isfinite(self.noise_mean):
            raise ValueError(f"noise_mean must be finite (K), got {self.noise_mean}.")
        if not math.isfinite(self.noise_std) or self.noise_std < 0.0:
            raise ValueError(f"noise_std must be finite and non-negative (K), got {self.noise_std}.")

        if not (0.0 < self.boundary_margin_fraction < 0.1):
            raise ValueError(
                f"boundary_margin_fraction must lie in (0, 0.1), got {self.boundary_margin_fraction}."
            )

        if len(self.ref_times) == 0:
            raise ValueError("ref_times must contain at least one time snapshot.")
        if any(not math.isfinite(t) for t in self.ref_times):
            raise ValueError("ref_times must contain only finite numbers.")

    @property
    def n_total_sensors(self) -> int:
        """Total number of sensor observations across training and validation splits."""
        return self.n_train_sensors + self.n_val_sensors

    def validate_against_physics(self, physics_config: HeatTransferConfig) -> None:
        """Verify that reference time snapshots fall within [0, physics_config.t_max]."""
        for t in self.ref_times:
            if t < 0.0 or t > physics_config.t_max:
                raise ValueError(
                    f"Reference time snapshot {t} s lies outside [0, {physics_config.t_max}] s."
                )


DEFAULT_DATASET_CONFIG: Final[SyntheticDatasetConfig] = SyntheticDatasetConfig()
