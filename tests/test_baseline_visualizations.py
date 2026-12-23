"""Unit and integration tests for AeroTwin's baseline visualization suite."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.visualization import BaselineVisualizationConfig, generate_all_baseline_visualizations
from src.visualization.baseline_evaluation_plots import (
    _extract_grid,
    _load_and_validate_csv,
    _snapshot_filename,
)


def _create_small_visualization_fixtures(base_dir: Path) -> BaselineVisualizationConfig:
    """Create minimal deterministic prediction, timewise, and training history fixtures."""
    rows = []
    for t_val in (0.0, 0.5, 1.0, 1.5, 2.0):
        for x_val in (0.0, 0.005, 0.01):
            for y_val in (0.0, 0.005, 0.01):
                true_k = 300.0 + 100.0 * np.sin(np.pi * x_val / 0.01) * np.sin(np.pi * y_val / 0.01) * np.exp(-t_val)
                pred_k = true_k + 2.0 - t_val
                signed = pred_k - true_k
                rows.append(
                    {
                        "sample_index": len(rows),
                        "x": x_val,
                        "y": y_val,
                        "time": t_val,
                        "temperature_analytical_K": float(true_k),
                        "temperature_predicted_K": float(pred_k),
                        "absolute_error_K": float(abs(signed)),
                        "signed_error_K": float(signed),
                    }
                )

    pred_csv = base_dir / "reference_predictions.csv"
    pd.DataFrame(rows).to_csv(pred_csv, index=False)

    timewise_rows = [
        {
            "time_s": t_val,
            "n_points": 9,
            "mae_K": abs(2.0 - t_val),
            "rmse_K": abs(2.0 - t_val),
            "max_abs_error_K": abs(2.0 - t_val),
            "mean_signed_error_K": 2.0 - t_val,
        }
        for t_val in (0.0, 0.5, 1.0, 1.5, 2.0)
    ]
    timewise_csv = base_dir / "timewise_error_metrics.csv"
    pd.DataFrame(timewise_rows).to_csv(timewise_csv, index=False)

    history_df = pd.DataFrame(
        {
            "epoch": [1, 2, 3, 4],
            "train_loss": [1.0, 0.5, 0.25, 0.15],
            "val_loss": [1.2, 0.6, 0.30, 0.32],
        }
    )
    history_csv = base_dir / "training_history.csv"
    history_df.to_csv(history_csv, index=False)

    history_json = base_dir / "training_history.json"
    history_json.write_text(json.dumps({"metrics": {"best_epoch": 3}}), encoding="utf-8")

    return BaselineVisualizationConfig(
        predictions_csv=pred_csv,
        timewise_csv=timewise_csv,
        history_csv=history_csv,
        history_json=history_json,
        output_dir=base_dir / "plots",
    )


def test_snapshot_filename_and_grid_extraction() -> None:
    """Verify deterministic snapshot filenames and exact mm grid coordinate mapping."""
    assert _snapshot_filename(0.0) == "temperature_field_comparison_t0.png"
    assert _snapshot_filename(0.5) == "temperature_field_comparison_t0_5.png"
    assert _snapshot_filename(1.0) == "temperature_field_comparison_t1.png"
    assert _snapshot_filename(1.5) == "temperature_field_comparison_t1_5.png"
    assert _snapshot_filename(2.0) == "temperature_field_comparison_t2.png"

    df = pd.DataFrame(
        {
            "x": [0.0, 0.01, 0.0, 0.01],
            "y": [0.0, 0.0, 0.01, 0.01],
            "temperature_analytical_K": [300.0, 300.0, 300.0, 400.0],
        }
    )
    x_mm, y_mm, grid = _extract_grid(df, "temperature_analytical_K")
    np.testing.assert_allclose(x_mm, [0.0, 10.0])
    np.testing.assert_allclose(y_mm, [0.0, 10.0])
    assert grid.shape == (2, 2)
    assert grid[1, 1] == pytest.approx(400.0)


def test_generate_all_baseline_visualizations_on_fixture(tmp_path: Path) -> None:
    """Verify all 10 PNG plots are created cleanly from fixture artifacts."""
    cfg = _create_small_visualization_fixtures(tmp_path)
    summary = generate_all_baseline_visualizations(cfg)

    expected_names = {
        "temperature_field_comparison_t0.png",
        "temperature_field_comparison_t0_5.png",
        "temperature_field_comparison_t1.png",
        "temperature_field_comparison_t1_5.png",
        "temperature_field_comparison_t2.png",
        "spatial_error_heatmaps.png",
        "timewise_error_metrics.png",
        "temperature_distribution_comparison.png",
        "analytical_vs_predicted_scatter.png",
        "training_validation_loss.png",
    }
    assert summary["n_figures_generated"] == 10
    generated_paths = [Path(p) for p in summary["figures"]]
    assert {p.name for p in generated_paths} == expected_names
    for p in generated_paths:
        assert p.exists()
        assert p.stat().st_size > 0


def test_invalid_and_missing_visualization_inputs_rejected(tmp_path: Path) -> None:
    """Verify missing files, missing columns, and non-finite inputs fail cleanly."""
    with pytest.raises(FileNotFoundError):
        _load_and_validate_csv(tmp_path / "missing.csv", ("epoch",))

    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"epoch": [1, 2], "train_loss": [0.5, np.nan], "val_loss": [0.6, 0.4]}).to_csv(
        bad_csv, index=False
    )
    with pytest.raises(ValueError, match="NaN"):
        _load_and_validate_csv(bad_csv, ("epoch", "train_loss", "val_loss"))

    inf_csv = tmp_path / "inf.csv"
    pd.DataFrame({"epoch": [1, 2], "train_loss": [0.5, np.inf], "val_loss": [0.6, 0.4]}).to_csv(
        inf_csv, index=False
    )
    with pytest.raises(ValueError, match="infinite"):
        _load_and_validate_csv(inf_csv, ("epoch", "train_loss", "val_loss"))
