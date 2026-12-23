"""Unit and integration tests for AeroTwin's analytical reference evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data_processing.preprocessor import ThermalDataPreprocessor
from src.models import (
    AnalyticalReferenceEvalConfig,
    BaselineFNN,
    classify_boundary_points,
    evaluate_against_analytical_reference,
    load_and_validate_reference_dataset,
    load_baseline_checkpoint,
)
from src.physics import DEFAULT_HEAT_TRANSFER_CONFIG, analytical_temperature


def _create_analytical_eval_fixture(
    base_dir: Path,
) -> tuple[Path, Path, Path, dict[str, torch.Tensor]]:
    """Create minimal deterministic checkpoint, metadata, and reference CSV fixtures."""
    processed_dir = base_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.DataFrame(
        {
            "x": [0.001, 0.004, 0.007, 0.009],
            "y": [0.002, 0.005, 0.006, 0.008],
            "time": [0.1, 0.5, 1.2, 1.8],
            "temperature": [350.0, 500.0, 400.0, 320.0],
            "temperature_noisy": [352.0, 498.0, 402.0, 318.0],
            "split": ["train", "train", "train", "train"],
        }
    )
    prep = ThermalDataPreprocessor().fit(train_df)
    meta_path = prep.save_metadata(processed_dir / "preprocessing_metadata.json")

    # Small 2-snapshot reference fixture with both boundary and interior points
    rows = []
    for t_val in (0.0, 1.0):
        for x_val in (0.0, 0.005, 0.01):
            for y_val in (0.0, 0.005, 0.01):
                temp_k = float(analytical_temperature(x_val, y_val, t_val))
                rows.append({"x": x_val, "y": y_val, "time": t_val, "temperature": temp_k})
    ref_csv = base_dir / "reference_solution.csv"
    pd.DataFrame(rows).to_csv(ref_csv, index=False)

    torch.manual_seed(11)
    model = BaselineFNN(input_dim=3, hidden_dims=(8,), output_dim=1)
    model.eval()
    saved_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    ckpt_path = base_dir / "baseline_model.pt"
    torch.save(
        {
            "model_state_dict": saved_state,
            "best_model_state_dict": saved_state,
            "model_config": {"input_dim": 3, "hidden_dims": [8], "output_dim": 1},
            "data_columns": {
                "feature_columns": ["x_scaled", "y_scaled", "time_scaled"],
                "target_column": "temperature_scaled",
            },
            "metrics": {"best_epoch": 5, "epochs_completed": 5},
        },
        ckpt_path,
    )
    return ckpt_path, meta_path, ref_csv, saved_state


def test_load_and_validate_reference_dataset_and_invalid_inputs(tmp_path: Path) -> None:
    """Checks 1, 2 & 13: Valid loading, missing/NaN/Inf/OOB/duplicate rejection."""
    _, _, ref_csv, _ = _create_analytical_eval_fixture(tmp_path)
    df, integrity = load_and_validate_reference_dataset(ref_csv)
    assert len(df) == 18
    assert integrity["n_rows"] == 18
    assert integrity["unique_time"] == 2

    with pytest.raises(FileNotFoundError):
        load_and_validate_reference_dataset(tmp_path / "does_not_exist.csv")

    bad_schema = tmp_path / "bad_schema.csv"
    df.drop(columns=["temperature"]).to_csv(bad_schema, index=False)
    with pytest.raises(ValueError, match="Missing required columns"):
        load_and_validate_reference_dataset(bad_schema)

    nan_csv = tmp_path / "nan_ref.csv"
    df_nan = df.copy()
    df_nan.loc[0, "temperature"] = np.nan
    df_nan.to_csv(nan_csv, index=False)
    with pytest.raises(ValueError, match="NaN or infinite"):
        load_and_validate_reference_dataset(nan_csv)

    inf_csv = tmp_path / "inf_ref.csv"
    df_inf = df.copy()
    df_inf.loc[0, "x"] = np.inf
    df_inf.to_csv(inf_csv, index=False)
    with pytest.raises(ValueError, match="NaN or infinite"):
        load_and_validate_reference_dataset(inf_csv)

    oob_csv = tmp_path / "oob_ref.csv"
    df_oob = df.copy()
    df_oob.loc[0, "x"] = 0.02
    df_oob.to_csv(oob_csv, index=False)
    with pytest.raises(ValueError, match="outside"):
        load_and_validate_reference_dataset(oob_csv)

    dup_csv = tmp_path / "dup_ref.csv"
    pd.concat([df, df.iloc[[0]]], ignore_index=True).to_csv(dup_csv, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_and_validate_reference_dataset(dup_csv)


def test_boundary_and_interior_classification() -> None:
    """Check 8: Boundary mask identifies all four domain edges and excludes interior."""
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    x = np.array([0.0, cfg.Lx, 0.005, 0.005, 0.005])
    y = np.array([0.005, 0.005, 0.0, cfg.Ly, 0.005])
    mask = classify_boundary_points(x, y, physics_config=cfg)
    assert mask.tolist() == [True, True, True, True, False]


def test_analytical_reference_evaluation_end_to_end_fixture(tmp_path: Path) -> None:
    """Checks 3-12: Scaling, inverse scaling, metrics, grouping, order, finiteness, and frozen weights."""
    ckpt_path, meta_path, ref_csv, saved_state = _create_analytical_eval_fixture(tmp_path)
    out_dir = tmp_path / "analytical_out"

    summary = evaluate_against_analytical_reference(
        AnalyticalReferenceEvalConfig(
            checkpoint_path=ckpt_path,
            metadata_path=meta_path,
            reference_csv=ref_csv,
            output_dir=out_dir,
            device="cpu",
            batch_size=5,
        )
    )

    assert summary["n_evaluated_points"] == 18
    assert summary["checkpoint"]["epoch"] == 5

    # Input scaling must NOT clip points outside training bounds (x=0.0 < train x_min=0.001)
    assert summary["input_scaler"]["clip_applied"] is False
    assert summary["input_scaler"]["scaled_reference_ranges"]["x_scaled"]["min"] < 0.0
    assert summary["input_scaler"]["scaled_reference_ranges"]["x_scaled"]["max"] > 1.0

    preds_df = pd.read_csv(out_dir / "reference_predictions.csv")
    timewise_df = pd.read_csv(out_dir / "timewise_error_metrics.csv")
    metrics_json = json.loads((out_dir / "analytical_reference_metrics.json").read_text(encoding="utf-8"))

    # Sample order and finiteness
    assert len(preds_df) == 18
    assert preds_df["sample_index"].tolist() == list(range(18))
    assert np.all(np.isfinite(preds_df.to_numpy()))

    # Verify signed_error = predicted - analytical and absolute_error = |signed_error|
    diff = preds_df["temperature_predicted_K"] - preds_df["temperature_analytical_K"]
    np.testing.assert_allclose(preds_df["signed_error_K"], diff, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(preds_df["absolute_error_K"], np.abs(diff), rtol=1e-12, atol=1e-12)

    # Verify global metrics match independently computed values
    expected_mae = float(np.mean(np.abs(diff)))
    expected_rmse = float(np.sqrt(np.mean(diff**2)))
    expected_bias = float(np.mean(diff))
    assert metrics_json["global_kelvin_metrics"]["mae_K"] == pytest.approx(expected_mae, abs=1e-12)
    assert metrics_json["global_kelvin_metrics"]["rmse_K"] == pytest.approx(expected_rmse, abs=1e-12)
    assert metrics_json["global_kelvin_metrics"]["mean_signed_error_K"] == pytest.approx(expected_bias, abs=1e-12)

    # Verify timewise grouping (2 snapshots x 9 grid points each)
    assert len(timewise_df) == 2
    assert timewise_df["time_s"].tolist() == [0.0, 1.0]
    assert timewise_df["n_points"].tolist() == [9, 9]

    # Verify boundary vs interior split (only (0.005, 0.005) is interior -> 2 points; 16 boundary points)
    assert summary["boundary_vs_interior"]["boundary"]["n_points"] == 16
    assert summary["boundary_vs_interior"]["interior"]["n_points"] == 2
    assert summary["boundary_vs_interior"]["boundary"]["r2_status"] == "undefined_zero_target_variance"

    # Verify checkpoint weights remained untouched
    reloaded, _ = load_baseline_checkpoint(ckpt_path, device="cpu", use_best_weights=True)
    for k, v in reloaded.state_dict().items():
        assert torch.equal(v, saved_state[k])
