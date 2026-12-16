"""Exploratory data analysis and scientific validation utilities for AeroTwin."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.data_processing.dataset_config import DEFAULT_DATASET_CONFIG, SyntheticDatasetConfig
from src.physics.config import DEFAULT_HEAT_TRANSFER_CONFIG, HeatTransferConfig
from src.physics.heat_transfer import analytical_temperature, initial_temperature

DATASET_FILENAMES: tuple[str, ...] = (
    "sensor_observations",
    "collocation_points",
    "boundary_points",
    "initial_conditions",
    "reference_solution",
)


def load_synthetic_datasets(
    data_dir: Path | str = Path("data/synthetic"),
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Load all synthetic CSV datasets and dataset_config.json in read-only mode."""
    base = Path(data_dir)
    datasets: dict[str, pd.DataFrame] = {}
    for name in DATASET_FILENAMES:
        csv_path = base / f"{name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Expected synthetic dataset not found: {csv_path}")
        datasets[name] = pd.read_csv(csv_path)

    config_path = base / "dataset_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Expected dataset metadata not found: {config_path}")
    metadata = json.loads(config_path.read_text(encoding="utf-8"))
    return datasets, metadata


def inspect_dataset_integrity(
    name: str,
    df: pd.DataFrame,
    physics_config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
) -> dict[str, Any]:
    """Compute structural integrity, finiteness, duplicates, and summary statistics."""
    numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
    missing_per_col = {col: int(df[col].isna().sum()) for col in df.columns}
    inf_per_col = {col: int(np.isinf(df[col].to_numpy()).sum()) for col in numeric_cols}

    coord_cols = [c for c in ("x", "y", "time") if c in df.columns]
    numeric_stats: dict[str, dict[str, float]] = {}
    for col in numeric_cols:
        series = df[col]
        numeric_stats[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "std": float(series.std(ddof=1)) if len(series) > 1 else 0.0,
        }

    domain_checks: dict[str, bool] = {}
    if "x" in df.columns:
        domain_checks["x_within_domain"] = bool(((df["x"] >= 0.0) & (df["x"] <= physics_config.Lx)).all())
    if "y" in df.columns:
        domain_checks["y_within_domain"] = bool(((df["y"] >= 0.0) & (df["y"] <= physics_config.Ly)).all())
    if "time" in df.columns:
        domain_checks["time_within_domain"] = bool(((df["time"] >= 0.0) & (df["time"] <= physics_config.t_max)).all())

    return {
        "dataset": name,
        "n_rows": int(len(df)),
        "n_cols": int(len(df.columns)),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "total_missing": int(sum(missing_per_col.values())),
        "missing_per_column": missing_per_col,
        "total_infinite": int(sum(inf_per_col.values())),
        "infinite_per_column": inf_per_col,
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_coordinates": int(df.duplicated(subset=coord_cols).sum()) if coord_cols else 0,
        "numeric_stats": numeric_stats,
        "domain_checks": domain_checks,
        "all_domain_checks_passed": bool(all(domain_checks.values())),
    }


def _quadrant_counts(df: pd.DataFrame, physics_config: HeatTransferConfig) -> dict[str, int]:
    """Count samples across the four spatial quadrants for coverage assessment."""
    x_mid = 0.5 * physics_config.Lx
    y_mid = 0.5 * physics_config.Ly
    return {
        "bottom_left": int(((df["x"] < x_mid) & (df["y"] < y_mid)).sum()),
        "bottom_right": int(((df["x"] >= x_mid) & (df["y"] < y_mid)).sum()),
        "top_left": int(((df["x"] < x_mid) & (df["y"] >= y_mid)).sum()),
        "top_right": int(((df["x"] >= x_mid) & (df["y"] >= y_mid)).sum()),
    }


def analyze_sensor_observations(
    df: pd.DataFrame,
    physics_config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
    dataset_config: SyntheticDatasetConfig = DEFAULT_DATASET_CONFIG,
) -> dict[str, Any]:
    """Explore sensor splits, domain coverage, analytical agreement, and noise statistics."""
    split_counts = {str(k): int(v) for k, v in df["split"].value_counts().to_dict().items()}
    exact_expected = analytical_temperature(
        df["x"].to_numpy(),
        df["y"].to_numpy(),
        df["time"].to_numpy(),
        config=physics_config,
    )
    max_analytical_error = float(np.max(np.abs(df["temperature"].to_numpy() - exact_expected)))

    noise = df["temperature_noisy"].to_numpy() - df["temperature"].to_numpy()
    ks_stat, ks_pvalue = stats.kstest(
        noise,
        "norm",
        args=(dataset_config.noise_mean, dataset_config.noise_std),
    )

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "validation"]

    time_edges = np.linspace(0.0, physics_config.t_max, 5)
    train_time_bins = np.histogram(train_df["time"], bins=time_edges)[0].tolist()
    val_time_bins = np.histogram(val_df["time"], bins=time_edges)[0].tolist()

    return {
        "total_rows": int(len(df)),
        "split_counts": split_counts,
        "expected_split_counts": {
            "train": dataset_config.n_train_sensors,
            "validation": dataset_config.n_val_sensors,
        },
        "max_analytical_error_K": max_analytical_error,
        "exact_temperature_summary_K": {
            "min": float(df["temperature"].min()),
            "max": float(df["temperature"].max()),
            "mean": float(df["temperature"].mean()),
            "std": float(df["temperature"].std(ddof=1)),
        },
        "noisy_temperature_summary_K": {
            "min": float(df["temperature_noisy"].min()),
            "max": float(df["temperature_noisy"].max()),
            "mean": float(df["temperature_noisy"].mean()),
            "std": float(df["temperature_noisy"].std(ddof=1)),
        },
        "noise_summary_K": {
            "mean": float(np.mean(noise)),
            "std": float(np.std(noise, ddof=1)),
            "median": float(np.median(noise)),
            "min": float(np.min(noise)),
            "max": float(np.max(noise)),
            "ks_statistic": float(ks_stat),
            "ks_pvalue": float(ks_pvalue),
        },
        "coverage": {
            "train_spatial_quadrants": _quadrant_counts(train_df, physics_config),
            "validation_spatial_quadrants": _quadrant_counts(val_df, physics_config),
            "train_time_quartile_bins": train_time_bins,
            "validation_time_quartile_bins": val_time_bins,
        },
    }


def analyze_collocation_points(
    df: pd.DataFrame,
    physics_config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
    dataset_config: SyntheticDatasetConfig = DEFAULT_DATASET_CONFIG,
) -> dict[str, Any]:
    """Validate strict interior sampling and space-time coverage of collocation points."""
    strictly_interior = bool(
        (df["x"] > 0.0).all()
        and (df["x"] < physics_config.Lx).all()
        and (df["y"] > 0.0).all()
        and (df["y"] < physics_config.Ly).all()
    )
    time_edges = np.linspace(0.0, physics_config.t_max, 5)
    time_bins = np.histogram(df["time"], bins=time_edges)[0].tolist()

    return {
        "total_rows": int(len(df)),
        "expected_rows": dataset_config.n_collocation,
        "strictly_interior": strictly_interior,
        "min_distance_to_boundary_m": float(
            min(
                df["x"].min(),
                physics_config.Lx - df["x"].max(),
                df["y"].min(),
                physics_config.Ly - df["y"].max(),
            )
        ),
        "spatial_quadrants": _quadrant_counts(df, physics_config),
        "time_quartile_bins": time_bins,
    }


def analyze_boundary_points(
    df: pd.DataFrame,
    physics_config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
    dataset_config: SyntheticDatasetConfig = DEFAULT_DATASET_CONFIG,
) -> dict[str, Any]:
    """Validate boundary labels, edge coordinates, and Tb temperature targets."""
    counts = {str(k): int(v) for k, v in df["boundary"].value_counts().to_dict().items()}
    edge_errors = {
        "left_max_x_err_m": float(np.max(np.abs(df.loc[df["boundary"] == "left", "x"] - 0.0))),
        "right_max_x_err_m": float(np.max(np.abs(df.loc[df["boundary"] == "right", "x"] - physics_config.Lx))),
        "bottom_max_y_err_m": float(np.max(np.abs(df.loc[df["boundary"] == "bottom", "y"] - 0.0))),
        "top_max_y_err_m": float(np.max(np.abs(df.loc[df["boundary"] == "top", "y"] - physics_config.Ly))),
    }
    max_tb_error = float(np.max(np.abs(df["temperature"].to_numpy() - physics_config.Tb)))

    return {
        "total_rows": int(len(df)),
        "expected_rows": dataset_config.n_boundary,
        "boundary_counts": counts,
        "edge_coordinate_errors": edge_errors,
        "max_temperature_error_from_Tb_K": max_tb_error,
    }


def analyze_initial_conditions(
    df: pd.DataFrame,
    physics_config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
    dataset_config: SyntheticDatasetConfig = DEFAULT_DATASET_CONFIG,
) -> dict[str, Any]:
    """Validate t = 0 timestamps, analytical initial condition agreement, and profile."""
    expected = initial_temperature(df["x"].to_numpy(), df["y"].to_numpy(), config=physics_config)
    max_ic_error = float(np.max(np.abs(df["temperature"].to_numpy() - expected)))

    dx_center = np.hypot(df["x"] - 0.5 * physics_config.Lx, df["y"] - 0.5 * physics_config.Ly)
    core_mask = dx_center <= 0.2 * physics_config.Lx
    outer_mask = dx_center >= 0.4 * physics_config.Lx

    return {
        "total_rows": int(len(df)),
        "expected_rows": dataset_config.n_initial,
        "all_times_zero": bool((df["time"] == 0.0).all()),
        "max_initial_condition_error_K": max_ic_error,
        "min_temperature_K": float(df["temperature"].min()),
        "max_temperature_K": float(df["temperature"].max()),
        "core_mean_temperature_K": float(df.loc[core_mask, "temperature"].mean()),
        "outer_mean_temperature_K": float(df.loc[outer_mask, "temperature"].mean()),
    }


def analyze_reference_solution(
    df: pd.DataFrame,
    physics_config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
    dataset_config: SyntheticDatasetConfig = DEFAULT_DATASET_CONFIG,
) -> dict[str, Any]:
    """Analyze structured analytical reference grid and per-snapshot cooling metrics."""
    expected = analytical_temperature(
        df["x"].to_numpy(),
        df["y"].to_numpy(),
        df["time"].to_numpy(),
        config=physics_config,
    )
    max_ref_error = float(np.max(np.abs(df["temperature"].to_numpy() - expected)))

    x_center = 0.5 * physics_config.Lx
    y_center = 0.5 * physics_config.Ly
    snapshots: list[dict[str, Any]] = []

    for t_val in sorted(df["time"].unique()):
        sub = df[np.isclose(df["time"], t_val, atol=1e-12)]
        center_row = sub[
            np.isclose(sub["x"], x_center, atol=1e-12)
            & np.isclose(sub["y"], y_center, atol=1e-12)
        ]
        if center_row.empty:
            raise ValueError(f"Center grid node ({x_center}, {y_center}) missing at t={t_val}.")
        snapshots.append(
            {
                "time_s": float(t_val),
                "n_points": int(len(sub)),
                "min_temp_K": float(sub["temperature"].min()),
                "max_temp_K": float(sub["temperature"].max()),
                "mean_temp_K": float(sub["temperature"].mean()),
                "center_temp_K": float(center_row["temperature"].iloc[0]),
            }
        )

    center_temps = [s["center_temp_K"] for s in snapshots]
    return {
        "total_rows": int(len(df)),
        "expected_rows": dataset_config.n_ref_x * dataset_config.n_ref_y * len(dataset_config.ref_times),
        "unique_x": int(df["x"].nunique()),
        "unique_y": int(df["y"].nunique()),
        "unique_time": int(df["time"].nunique()),
        "max_analytical_error_K": max_ref_error,
        "center_strictly_decreasing": bool(len(center_temps) > 1 and np.all(np.diff(center_temps) < 0.0)),
        "snapshots": snapshots,
    }


def run_full_eda(
    data_dir: Path | str = Path("data/synthetic"),
    physics_config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
    dataset_config: SyntheticDatasetConfig = DEFAULT_DATASET_CONFIG,
) -> dict[str, Any]:
    """Execute complete integrity checks and exploratory analyses on all datasets."""
    datasets, metadata = load_synthetic_datasets(data_dir)
    integrity = {
        name: inspect_dataset_integrity(name, df, physics_config=physics_config)
        for name, df in datasets.items()
    }
    return {
        "metadata_version": metadata.get("dataset_generation_version"),
        "random_seed": metadata.get("random_seed"),
        "integrity": integrity,
        "sensor_observations": analyze_sensor_observations(
            datasets["sensor_observations"], physics_config, dataset_config
        ),
        "collocation_points": analyze_collocation_points(
            datasets["collocation_points"], physics_config, dataset_config
        ),
        "boundary_points": analyze_boundary_points(
            datasets["boundary_points"], physics_config, dataset_config
        ),
        "initial_conditions": analyze_initial_conditions(
            datasets["initial_conditions"], physics_config, dataset_config
        ),
        "reference_solution": analyze_reference_solution(
            datasets["reference_solution"], physics_config, dataset_config
        ),
    }


if __name__ == "__main__":
    report = run_full_eda()
    print(json.dumps(report, indent=2))
