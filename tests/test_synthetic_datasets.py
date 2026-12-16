"""Automated validation tests for AeroTwin synthetic thermal datasets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_processing import DEFAULT_DATASET_CONFIG, generate_all_datasets
from src.physics import DEFAULT_HEAT_TRANSFER_CONFIG, analytical_temperature
from src.visualization import plot_analytical_snapshots


@pytest.fixture(scope="module")
def generated_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate synthetic datasets into an isolated temporary directory."""
    out_dir = tmp_path_factory.mktemp("synthetic_data")
    counts = generate_all_datasets(output_dir=out_dir)
    assert counts["sensor_observations"] == 600
    return out_dir


def test_sensor_observations_counts_splits_and_columns(generated_dir: Path) -> None:
    """Checks 1, 2, 3, 13, 14, 15, 16: Sensor observations, splits, noise, and exact targets."""
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    df = pd.read_csv(generated_dir / "sensor_observations.csv")

    assert list(df.columns) == ["x", "y", "time", "temperature", "temperature_noisy", "split"]
    assert len(df) == 600
    assert (df["split"] == "train").sum() == 500
    assert (df["split"] == "validation").sum() == 100
    assert set(df["split"].unique()) == {"train", "validation"}

    numeric = df[["x", "y", "time", "temperature", "temperature_noisy"]].to_numpy()
    assert np.all(np.isfinite(numeric))
    assert np.all((df["x"] >= 0.0) & (df["x"] <= cfg.Lx))
    assert np.all((df["y"] >= 0.0) & (df["y"] <= cfg.Ly))
    assert np.all((df["time"] >= 0.0) & (df["time"] <= cfg.t_max))

    expected_temp = analytical_temperature(df["x"].to_numpy(), df["y"].to_numpy(), df["time"].to_numpy(), config=cfg)
    np.testing.assert_allclose(df["temperature"].to_numpy(), expected_temp, rtol=1e-12, atol=1e-12)

    noise = df["temperature_noisy"].to_numpy() - df["temperature"].to_numpy()
    assert not np.allclose(noise, 0.0)
    assert abs(float(np.mean(noise))) < 0.4
    assert 1.6 < float(np.std(noise, ddof=1)) < 2.4


def test_collocation_points_strictly_interior(generated_dir: Path) -> None:
    """Checks 4, 5, 13, 14: Collocation count, strict interior domain, and time range."""
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    df = pd.read_csv(generated_dir / "collocation_points.csv")

    assert list(df.columns) == ["x", "y", "time"]
    assert len(df) == 10_000
    assert np.all(np.isfinite(df.to_numpy()))

    assert np.all((df["x"] > 0.0) & (df["x"] < cfg.Lx))
    assert np.all((df["y"] > 0.0) & (df["y"] < cfg.Ly))
    assert np.all((df["time"] >= 0.0) & (df["time"] <= cfg.t_max))
    assert np.any(df["time"] > 0.0)


def test_boundary_points_labels_and_temperatures(generated_dir: Path) -> None:
    """Checks 6, 7, 8, 13, 14: Boundary count, edge labels, coordinates, and Tb targets."""
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    df = pd.read_csv(generated_dir / "boundary_points.csv")

    assert list(df.columns) == ["x", "y", "time", "temperature", "boundary"]
    assert len(df) == 1_000
    assert set(df["boundary"].unique()) == {"left", "right", "bottom", "top"}
    assert df["boundary"].value_counts().to_dict() == {
        "left": 250,
        "right": 250,
        "bottom": 250,
        "top": 250,
    }

    numeric = df[["x", "y", "time", "temperature"]].to_numpy()
    assert np.all(np.isfinite(numeric))
    assert np.all((df["x"] >= 0.0) & (df["x"] <= cfg.Lx))
    assert np.all((df["y"] >= 0.0) & (df["y"] <= cfg.Ly))
    assert np.all((df["time"] >= 0.0) & (df["time"] <= cfg.t_max))
    np.testing.assert_allclose(df["temperature"].to_numpy(), cfg.Tb, rtol=1e-12, atol=1e-12)

    assert np.allclose(df.loc[df["boundary"] == "left", "x"], 0.0)
    assert np.allclose(df.loc[df["boundary"] == "right", "x"], cfg.Lx)
    assert np.allclose(df.loc[df["boundary"] == "bottom", "y"], 0.0)
    assert np.allclose(df.loc[df["boundary"] == "top", "y"], cfg.Ly)


def test_initial_conditions_at_t_zero(generated_dir: Path) -> None:
    """Checks 9, 10, 13, 14: Initial-condition count, t=0, domain, and targets."""
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    df = pd.read_csv(generated_dir / "initial_conditions.csv")

    assert list(df.columns) == ["x", "y", "time", "temperature"]
    assert len(df) == 1_000
    assert np.all(np.isfinite(df.to_numpy()))
    assert np.all(df["time"] == 0.0)
    assert np.all((df["x"] >= 0.0) & (df["x"] <= cfg.Lx))
    assert np.all((df["y"] >= 0.0) & (df["y"] <= cfg.Ly))

    expected = analytical_temperature(df["x"].to_numpy(), df["y"].to_numpy(), 0.0, config=cfg)
    np.testing.assert_allclose(df["temperature"].to_numpy(), expected, rtol=1e-12, atol=1e-12)


def test_reference_solution_grid_and_metadata(generated_dir: Path) -> None:
    """Checks 11, 12, 13, 14: Reference grid dimensions, values, and dataset_config.json."""
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    ds_cfg = DEFAULT_DATASET_CONFIG
    df = pd.read_csv(generated_dir / "reference_solution.csv")

    assert list(df.columns) == ["x", "y", "time", "temperature"]
    assert len(df) == 51_005
    assert df["x"].nunique() == 101
    assert df["y"].nunique() == 101
    assert df["time"].nunique() == 5
    assert np.all(np.isfinite(df.to_numpy()))
    assert np.all((df["x"] >= 0.0) & (df["x"] <= cfg.Lx))
    assert np.all((df["y"] >= 0.0) & (df["y"] <= cfg.Ly))
    assert np.all((df["time"] >= 0.0) & (df["time"] <= cfg.t_max))

    metadata = json.loads((generated_dir / "dataset_config.json").read_text(encoding="utf-8"))
    assert metadata["random_seed"] == ds_cfg.random_seed
    assert metadata["row_counts"] == {
        "sensor_observations": 600,
        "collocation_points": 10_000,
        "boundary_points": 1_000,
        "initial_conditions": 1_000,
        "reference_solution": 51_005,
    }
    assert metadata["sensor_splits"] == {"train": 500, "validation": 100}


def test_reproducibility_with_same_seed(tmp_path: Path) -> None:
    """Check 17: Repeated generation with the same seed produces identical files."""
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    generate_all_datasets(output_dir=dir_a)
    generate_all_datasets(output_dir=dir_b)

    expected_files = (
        "sensor_observations.csv",
        "collocation_points.csv",
        "boundary_points.csv",
        "initial_conditions.csv",
        "reference_solution.csv",
        "dataset_config.json",
    )
    for filename in expected_files:
        assert (dir_a / filename).read_text(encoding="utf-8") == (dir_b / filename).read_text(
            encoding="utf-8"
        )


def test_diagnostic_visualization_saves_figure(generated_dir: Path, tmp_path: Path) -> None:
    """Verify diagnostic snapshot plotting reads reference CSV and writes PNG output."""
    out_img = tmp_path / "snapshots.png"
    saved = plot_analytical_snapshots(
        reference_csv=generated_dir / "reference_solution.csv",
        output_path=out_img,
    )
    assert saved.exists()
    assert saved.stat().st_size > 0
