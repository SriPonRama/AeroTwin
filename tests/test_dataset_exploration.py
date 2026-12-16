"""Tests for dataset exploration, scientific validation, and EDA plotting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_processing import (
    generate_all_datasets,
    inspect_dataset_integrity,
    run_full_eda,
)
from src.visualization import generate_all_eda_plots


@pytest.fixture(scope="module")
def eda_workspace(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Create isolated synthetic datasets and EDA plots inside a temp directory."""
    base = tmp_path_factory.mktemp("eda_suite")
    data_dir = base / "synthetic"
    plots_dir = base / "eda_plots"
    generate_all_datasets(output_dir=data_dir)
    return data_dir, plots_dir


def test_run_full_eda_passes_all_scientific_checks(eda_workspace: tuple[Path, Path]) -> None:
    """Verify full EDA report metrics on generated synthetic datasets."""
    data_dir, _ = eda_workspace
    report = run_full_eda(data_dir=data_dir)

    assert report["random_seed"] == 42
    for name, info in report["integrity"].items():
        assert info["total_missing"] == 0, f"Unexpected missing values in {name}"
        assert info["total_infinite"] == 0, f"Unexpected infinite values in {name}"
        assert info["duplicate_rows"] == 0, f"Unexpected duplicate rows in {name}"
        assert info["duplicate_coordinates"] == 0, f"Unexpected duplicate coords in {name}"
        assert info["all_domain_checks_passed"] is True

    sensor = report["sensor_observations"]
    assert sensor["split_counts"] == {"train": 500, "validation": 100}
    assert sensor["max_analytical_error_K"] < 1e-12
    assert abs(sensor["noise_summary_K"]["mean"]) < 0.4
    assert 1.6 < sensor["noise_summary_K"]["std"] < 2.4

    colloc = report["collocation_points"]
    assert colloc["total_rows"] == 10_000
    assert colloc["strictly_interior"] is True
    assert colloc["min_distance_to_boundary_m"] > 0.0

    boundary = report["boundary_points"]
    assert boundary["total_rows"] == 1_000
    assert boundary["boundary_counts"] == {"left": 250, "right": 250, "bottom": 250, "top": 250}
    assert boundary["max_temperature_error_from_Tb_K"] < 1e-12

    ic = report["initial_conditions"]
    assert ic["total_rows"] == 1_000
    assert ic["all_times_zero"] is True
    assert ic["max_initial_condition_error_K"] < 1e-12
    assert ic["core_mean_temperature_K"] > ic["outer_mean_temperature_K"]

    ref = report["reference_solution"]
    assert ref["total_rows"] == 51_005
    assert (ref["unique_x"], ref["unique_y"], ref["unique_time"]) == (101, 101, 5)
    assert ref["center_strictly_decreasing"] is True
    assert ref["max_analytical_error_K"] < 1e-12


def test_generate_all_eda_plots_creates_ten_figures(eda_workspace: tuple[Path, Path]) -> None:
    """Verify all 10 required EDA PNG visualizations are generated cleanly."""
    data_dir, plots_dir = eda_workspace
    paths = generate_all_eda_plots(data_dir=data_dir, output_dir=plots_dir)

    assert len(paths) == 10
    for path in paths:
        assert path.exists()
        assert path.suffix == ".png"
        assert path.stat().st_size > 0


def test_integrity_inspector_detects_missing_inf_duplicates_and_oob() -> None:
    """Verify inspect_dataset_integrity catches synthetic data anomalies."""
    bad_df = pd.DataFrame(
        {
            "x": [0.005, 0.005, 0.02, np.nan],
            "y": [0.005, 0.005, 0.005, 0.005],
            "time": [0.5, 0.5, 0.5, np.inf],
        }
    )
    info = inspect_dataset_integrity("synthetic_bad", bad_df)

    assert info["total_missing"] == 1
    assert info["total_infinite"] == 1
    assert info["duplicate_rows"] == 1
    assert info["duplicate_coordinates"] == 1
    assert info["domain_checks"]["x_within_domain"] is False
    assert info["domain_checks"]["time_within_domain"] is False
    assert info["all_domain_checks_passed"] is False
