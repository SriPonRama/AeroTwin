"""Unit and integration tests for AeroTwin's baseline evaluation pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data_processing.preprocessor import ThermalDataPreprocessor
from src.models import (
    BaselineEvaluationConfig,
    BaselineFNN,
    compute_regression_metrics,
    evaluate_baseline_model,
    load_baseline_checkpoint,
)


def _create_small_eval_fixture(base_dir: Path) -> tuple[Path, Path, dict[str, torch.Tensor]]:
    """Create a minimal deterministic processed dataset and checkpoint fixture."""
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
    val_df = pd.DataFrame(
        {
            "x": [0.002, 0.005, 0.008],
            "y": [0.003, 0.005, 0.007],
            "time": [0.2, 0.8, 1.5],
            "temperature": [420.0, 460.0, 340.0],
            "temperature_noisy": [421.0, 459.0, 341.0],
            "split": ["validation", "validation", "validation"],
        }
    )

    prep = ThermalDataPreprocessor().fit(train_df)
    prep.set_validation_count(len(val_df))
    prep.transform(train_df).to_csv(processed_dir / "train_processed.csv", index=False)
    prep.transform(val_df).to_csv(processed_dir / "validation_processed.csv", index=False)
    prep.save_metadata(processed_dir / "preprocessing_metadata.json")

    torch.manual_seed(7)
    model = BaselineFNN(input_dim=3, hidden_dims=(8,), output_dim=1)
    model.eval()
    saved_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    ckpt_path = base_dir / "fixture_model.pt"
    torch.save(
        {
            "model_state_dict": saved_state,
            "best_model_state_dict": saved_state,
            "model_config": {"input_dim": 3, "hidden_dims": [8], "output_dim": 1},
            "data_columns": {
                "feature_columns": ["x_scaled", "y_scaled", "time_scaled"],
                "target_column": "temperature_scaled",
            },
            "metrics": {"best_epoch": 1, "epochs_completed": 1},
        },
        ckpt_path,
    )
    return ckpt_path, processed_dir, saved_state


def test_compute_regression_metrics_known_arrays_and_zero_variance() -> None:
    """Verify MSE, RMSE, MAE, R^2 on known arrays and safe handling when target is constant."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.0, 3.0, 2.0, 5.0])
    # Errors: [0, -1, 1, -1] -> MSE = 3/4 = 0.75, RMSE = sqrt(0.75), MAE = 0.75
    # ss_res = 3.0, mean = 2.5, ss_tot = 2.25 + 0.25 + 0.25 + 2.25 = 5.0 -> R^2 = 1 - 3/5 = 0.4
    metrics = compute_regression_metrics(y_true, y_pred)
    assert metrics["mse"] == pytest.approx(0.75, abs=1e-12)
    assert metrics["rmse"] == pytest.approx(np.sqrt(0.75), abs=1e-12)
    assert metrics["mae"] == pytest.approx(0.75, abs=1e-12)
    assert metrics["r2"] == pytest.approx(0.4, abs=1e-12)
    assert metrics["r2_status"] == "defined"

    const_metrics = compute_regression_metrics(np.array([5.0, 5.0, 5.0]), np.array([4.0, 5.0, 6.0]))
    assert const_metrics["r2"] is None
    assert const_metrics["r2_status"] == "undefined_zero_target_variance"


def test_evaluation_pipeline_on_deterministic_fixture(tmp_path: Path) -> None:
    """Verify checkpoint loading, shape, inverse transform, abs error, sample order, and frozen weights."""
    ckpt_path, processed_dir, original_state = _create_small_eval_fixture(tmp_path)
    out_dir = tmp_path / "eval_out"

    summary = evaluate_baseline_model(
        BaselineEvaluationConfig(
            checkpoint_path=ckpt_path,
            processed_dir=processed_dir,
            output_dir=out_dir,
            device="cpu",
            use_best_weights=True,
        )
    )

    assert summary["n_validation_samples"] == 3
    assert summary["checkpoint"]["epoch"] == 1
    assert summary["device_used"] == "cpu"

    preds_df = pd.read_csv(out_dir / "validation_predictions.csv")
    metrics_json = json.loads((out_dir / "validation_metrics.json").read_text(encoding="utf-8"))

    assert len(preds_df) == 3
    assert preds_df["sample_index"].tolist() == [0, 1, 2]
    assert np.all(np.isfinite(preds_df.to_numpy()))

    # Verify inverse scaling and absolute error calculation row-by-row
    mean_k = metrics_json["target_scaler"]["mean_K"]
    std_k = metrics_json["target_scaler"]["std_K"]
    expected_actual_k = preds_df["y_true_scaled"].to_numpy() * std_k + mean_k
    expected_pred_k = preds_df["y_pred_scaled"].to_numpy() * std_k + mean_k
    expected_abs_err = np.abs(expected_actual_k - expected_pred_k)

    np.testing.assert_allclose(preds_df["actual_temperature_K"], expected_actual_k, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(preds_df["predicted_temperature_K"], expected_pred_k, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(preds_df["abs_error_K"], expected_abs_err, rtol=1e-12, atol=1e-12)

    # Confirm model weights saved in checkpoint remain completely unmodified
    reloaded_model, _ = load_baseline_checkpoint(ckpt_path, device="cpu", use_best_weights=True)
    for name, tensor in reloaded_model.state_dict().items():
        assert torch.equal(tensor, original_state[name])


def test_real_checkpoint_and_validation_set_compatibility() -> None:
    """Verify real saved checkpoint loads and produces finite (100, 1) predictions without mutating weights."""
    ckpt = Path("results/baseline/baseline_model.pt")
    if not ckpt.exists():
        pytest.skip("Pre-trained baseline checkpoint not present.")

    model, payload = load_baseline_checkpoint(ckpt, device="cpu", use_best_weights=True)
    assert payload["metrics"]["best_epoch"] == 197
    weights_before = {k: v.detach().clone() for k, v in model.state_dict().items()}

    from src.data_processing import load_model_ready_data

    data = load_model_ready_data("data/processed")
    x_val = data.as_torch_tensors("cpu")["X_val"]
    with torch.no_grad():
        preds = model(x_val)

    assert preds.shape == (100, 1)
    assert torch.all(torch.isfinite(preds))
    for k, v in model.state_dict().items():
        assert torch.equal(v, weights_before[k])


def test_invalid_inputs_and_checkpoint_errors(tmp_path: Path) -> None:
    """Verify missing checkpoints, mismatched checkpoint schemas, and bad metric arrays fail clearly."""
    with pytest.raises(ValueError, match="must not be empty"):
        compute_regression_metrics(np.array([]), np.array([]))

    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_regression_metrics(np.array([1.0, 2.0]), np.array([1.0]))

    with pytest.raises(ValueError, match="finite values"):
        compute_regression_metrics(np.array([1.0, np.nan]), np.array([1.0, 2.0]))

    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        evaluate_baseline_model(
            BaselineEvaluationConfig(
                checkpoint_path=tmp_path / "missing.pt",
                output_dir=tmp_path / "out",
            )
        )

    ckpt_path, processed_dir, _ = _create_small_eval_fixture(tmp_path)
    bad_payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    bad_payload["data_columns"]["feature_columns"] = ["x_scaled", "y_scaled", "temperature"]
    bad_ckpt = tmp_path / "bad_cols.pt"
    torch.save(bad_payload, bad_ckpt)

    with pytest.raises(ValueError, match="Checkpoint feature columns"):
        evaluate_baseline_model(
            BaselineEvaluationConfig(
                checkpoint_path=bad_ckpt,
                processed_dir=processed_dir,
                output_dir=tmp_path / "out_bad",
            )
        )
