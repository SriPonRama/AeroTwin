"""Reproducible synthetic thermal dataset generation for AeroTwin."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_processing.dataset_config import DEFAULT_DATASET_CONFIG, SyntheticDatasetConfig
from src.physics.config import DEFAULT_HEAT_TRANSFER_CONFIG, PARAMETER_METADATA, HeatTransferConfig
from src.physics.heat_transfer import analytical_temperature


def _validate_unique_coordinates(df: pd.DataFrame, cols: list[str], name: str) -> None:
    """Ensure sampled coordinate tuples contain no accidental duplicates."""
    if df.duplicated(subset=cols).any():
        raise ValueError(f"Duplicate coordinate rows detected in {name}.")


def sample_sensor_observations(
    physics_config: HeatTransferConfig,
    dataset_config: SyntheticDatasetConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate noisy synthetic sensor observations with a deterministic train/val split.

    All spatial coordinates and times are sampled uniformly over the domain. Exact
    temperatures are computed from the analytical reference solution, and Gaussian
    measurement noise is added only to ``temperature_noisy``. The split column
    randomly permutes 500 ``train`` and 100 ``validation`` labels using the seeded RNG.
    """
    n_total = dataset_config.n_total_sensors
    x = rng.uniform(0.0, physics_config.Lx, size=n_total)
    y = rng.uniform(0.0, physics_config.Ly, size=n_total)
    time = rng.uniform(0.0, physics_config.t_max, size=n_total)

    temperature = analytical_temperature(x, y, time, config=physics_config)
    epsilon = rng.normal(
        loc=dataset_config.noise_mean,
        scale=dataset_config.noise_std,
        size=n_total,
    )
    temperature_noisy = temperature + epsilon

    split_labels = np.array(
        ["train"] * dataset_config.n_train_sensors
        + ["validation"] * dataset_config.n_val_sensors
    )
    split = rng.permutation(split_labels)

    df = pd.DataFrame(
        {
            "x": x,
            "y": y,
            "time": time,
            "temperature": temperature,
            "temperature_noisy": temperature_noisy,
            "split": split,
        }
    )
    _validate_unique_coordinates(df, ["x", "y", "time"], "sensor_observations")
    return df


def sample_collocation_points(
    physics_config: HeatTransferConfig,
    dataset_config: SyntheticDatasetConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Sample strictly interior space-time collocation points for PDE residual evaluation."""
    margin_x = dataset_config.boundary_margin_fraction * physics_config.Lx
    margin_y = dataset_config.boundary_margin_fraction * physics_config.Ly

    x = rng.uniform(margin_x, physics_config.Lx - margin_x, size=dataset_config.n_collocation)
    y = rng.uniform(margin_y, physics_config.Ly - margin_y, size=dataset_config.n_collocation)
    time = rng.uniform(0.0, physics_config.t_max, size=dataset_config.n_collocation)

    df = pd.DataFrame({"x": x, "y": y, "time": time})
    _validate_unique_coordinates(df, ["x", "y", "time"], "collocation_points")
    return df


def sample_boundary_points(
    physics_config: HeatTransferConfig,
    dataset_config: SyntheticDatasetConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Sample points evenly across all four spatial edges, excluding duplicate corners."""
    edges = ("left", "right", "bottom", "top")
    base_count, remainder = divmod(dataset_config.n_boundary, len(edges))
    counts = [base_count + (1 if idx < remainder else 0) for idx in range(len(edges))]

    margin_x = dataset_config.boundary_margin_fraction * physics_config.Lx
    margin_y = dataset_config.boundary_margin_fraction * physics_config.Ly

    frames: list[pd.DataFrame] = []
    for edge, count in zip(edges, counts):
        time = rng.uniform(0.0, physics_config.t_max, size=count)
        if edge in ("left", "right"):
            x_val = 0.0 if edge == "left" else physics_config.Lx
            x = np.full(count, x_val, dtype=np.float64)
            y = rng.uniform(margin_y, physics_config.Ly - margin_y, size=count)
        else:
            y_val = 0.0 if edge == "bottom" else physics_config.Ly
            x = rng.uniform(margin_x, physics_config.Lx - margin_x, size=count)
            y = np.full(count, y_val, dtype=np.float64)

        temperature = analytical_temperature(x, y, time, config=physics_config)
        frames.append(
            pd.DataFrame(
                {
                    "x": x,
                    "y": y,
                    "time": time,
                    "temperature": temperature,
                    "boundary": edge,
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)
    perm = rng.permutation(len(df))
    return df.iloc[perm].reset_index(drop=True)


def sample_initial_conditions(
    physics_config: HeatTransferConfig,
    dataset_config: SyntheticDatasetConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Sample spatial points at t = 0 with exact analytical initial temperatures."""
    n = dataset_config.n_initial
    x = rng.uniform(0.0, physics_config.Lx, size=n)
    y = rng.uniform(0.0, physics_config.Ly, size=n)
    time = np.zeros(n, dtype=np.float64)
    temperature = analytical_temperature(x, y, time, config=physics_config)

    df = pd.DataFrame({"x": x, "y": y, "time": time, "temperature": temperature})
    _validate_unique_coordinates(df, ["x", "y", "time"], "initial_conditions")
    return df


def generate_reference_solution(
    physics_config: HeatTransferConfig,
    dataset_config: SyntheticDatasetConfig,
) -> pd.DataFrame:
    """Evaluate the analytical reference solution on a structured space-time grid."""
    dataset_config.validate_against_physics(physics_config)

    x_axis = np.linspace(0.0, physics_config.Lx, dataset_config.n_ref_x)
    y_axis = np.linspace(0.0, physics_config.Ly, dataset_config.n_ref_y)
    t_axis = np.asarray(dataset_config.ref_times, dtype=np.float64)

    tt, xx, yy = np.meshgrid(t_axis, x_axis, y_axis, indexing="ij")
    x_flat = xx.ravel()
    y_flat = yy.ravel()
    t_flat = tt.ravel()
    temperature = analytical_temperature(x_flat, y_flat, t_flat, config=physics_config)

    return pd.DataFrame(
        {
            "x": x_flat,
            "y": y_flat,
            "time": t_flat,
            "temperature": temperature,
        }
    )


def build_dataset_metadata(
    physics_config: HeatTransferConfig,
    dataset_config: SyntheticDatasetConfig,
    datasets: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Build structured JSON metadata documenting parameters, splits, and columns."""
    sensor_df = datasets["sensor_observations"]
    split_counts = sensor_df["split"].value_counts().to_dict()

    return {
        "dataset_name": dataset_config.dataset_name,
        "dataset_generation_version": dataset_config.version,
        "random_seed": dataset_config.random_seed,
        "data_origin_notice": (
            "Synthetic analytical data generated from the 2D transient heat-conduction "
            "reference model in src/physics/heat_transfer.py; not independent "
            "experimental turbine data."
        ),
        "reproducibility_note": (
            "Deterministic output generated using numpy.random.SeedSequence with fixed "
            f"seed {dataset_config.random_seed}. Re-running with identical configuration "
            "produces byte-identical CSV and JSON outputs."
        ),
        "physical_parameters": {
            "Lx": {"value": physics_config.Lx, **PARAMETER_METADATA["Lx"]},
            "Ly": {"value": physics_config.Ly, **PARAMETER_METADATA["Ly"]},
            "alpha": {"value": physics_config.alpha, **PARAMETER_METADATA["alpha"]},
            "Tb": {"value": physics_config.Tb, **PARAMETER_METADATA["Tb"]},
            "delta_T": {"value": physics_config.delta_T, **PARAMETER_METADATA["delta_T"]},
            "t_max": {"value": physics_config.t_max, **PARAMETER_METADATA["t_max"]},
        },
        "spatial_domain": {
            "x_min_m": 0.0,
            "x_max_m": physics_config.Lx,
            "y_min_m": 0.0,
            "y_max_m": physics_config.Ly,
        },
        "time_domain": {
            "t_min_s": 0.0,
            "t_max_s": physics_config.t_max,
        },
        "reference_grid": {
            "n_x": dataset_config.n_ref_x,
            "n_y": dataset_config.n_ref_y,
            "time_snapshots_s": list(dataset_config.ref_times),
        },
        "sensor_noise": {
            "distribution": "Normal(mean, std^2)",
            "mean_K": dataset_config.noise_mean,
            "std_K": dataset_config.noise_std,
        },
        "sensor_splits": {
            "train": int(split_counts.get("train", 0)),
            "validation": int(split_counts.get("validation", 0)),
        },
        "row_counts": {name: int(len(df)) for name, df in datasets.items()},
        "columns": {
            "x": {"unit": "m", "description": "Spatial coordinate along the x-axis"},
            "y": {"unit": "m", "description": "Spatial coordinate along the y-axis"},
            "time": {"unit": "s", "description": "Elapsed simulation time"},
            "temperature": {"unit": "K", "description": "Exact analytical temperature"},
            "temperature_noisy": {
                "unit": "K",
                "description": "Analytical temperature perturbed by zero-mean Gaussian sensor noise",
            },
            "split": {"unit": "categorical", "description": "Sensor split label (train or validation)"},
            "boundary": {
                "unit": "categorical",
                "description": "Domain boundary identifier (left, right, bottom, or top)",
            },
        },
    }


def save_datasets(
    datasets: dict[str, pd.DataFrame],
    metadata: dict[str, Any],
    output_dir: Path | str,
) -> dict[str, Path]:
    """Write all generated CSV datasets and dataset_config.json to output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    saved_paths: dict[str, Path] = {}
    for name, df in datasets.items():
        csv_path = out_path / f"{name}.csv"
        df.to_csv(csv_path, index=False)
        saved_paths[name] = csv_path

    metadata_path = out_path / "dataset_config.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    saved_paths["dataset_config"] = metadata_path
    return saved_paths


def generate_all_datasets(
    output_dir: Path | str = Path("data/synthetic"),
    physics_config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
    dataset_config: SyntheticDatasetConfig = DEFAULT_DATASET_CONFIG,
) -> dict[str, int]:
    """Generate, validate, and persist all five synthetic thermal datasets and metadata.

    Args:
        output_dir: Destination directory for generated CSV and JSON files.
        physics_config: Centralized physical parameters from src/physics/config.py.
        dataset_config: Centralized sampling, split, and noise configuration.

    Returns:
        Mapping from dataset name to generated row count.
    """
    child_seeds = np.random.SeedSequence(dataset_config.random_seed).spawn(4)
    sensor_rng, collocation_rng, boundary_rng, initial_rng = (
        np.random.default_rng(seed) for seed in child_seeds
    )

    datasets = {
        "sensor_observations": sample_sensor_observations(physics_config, dataset_config, sensor_rng),
        "collocation_points": sample_collocation_points(physics_config, dataset_config, collocation_rng),
        "boundary_points": sample_boundary_points(physics_config, dataset_config, boundary_rng),
        "initial_conditions": sample_initial_conditions(physics_config, dataset_config, initial_rng),
        "reference_solution": generate_reference_solution(physics_config, dataset_config),
    }

    metadata = build_dataset_metadata(physics_config, dataset_config, datasets)
    save_datasets(datasets, metadata, output_dir)

    return {name: len(df) for name, df in datasets.items()}


if __name__ == "__main__":
    counts = generate_all_datasets()
    for dataset_name, row_count in counts.items():
        print(f"{dataset_name}: {row_count} rows")
