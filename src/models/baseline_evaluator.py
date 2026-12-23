"""Baseline model inference and regression evaluation on validation sensor data."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data_processing.data_loader import load_model_ready_data
from src.models.baseline_trainer import load_baseline_checkpoint, resolve_device


@dataclass(frozen=True)
class BaselineEvaluationConfig:
    """Configuration for evaluating a trained BaselineFNN checkpoint on validation data.

    Attributes:
        checkpoint_path: Path to the saved PyTorch checkpoint (.pt).
        processed_dir: Directory containing processed splits and preprocessing_metadata.json.
        output_dir: Directory where validation_predictions.csv and validation_metrics.json are saved.
        device: Target device string (defaults to ``"cpu"``).
        use_best_weights: Whether to load ``best_model_state_dict`` (best validation epoch).
        predictions_filename: Output CSV filename under ``output_dir``.
        metrics_filename: Output JSON filename under ``output_dir``.
    """

    checkpoint_path: Path | str = Path("results/baseline/baseline_model.pt")
    processed_dir: Path | str = Path("data/processed")
    output_dir: Path | str = Path("results/baseline/evaluation")
    device: str = "cpu"
    use_best_weights: bool = True
    predictions_filename: str = "validation_predictions.csv"
    metrics_filename: str = "validation_metrics.json"

    def __post_init__(self) -> None:
        object.__setattr__(self, "checkpoint_path", Path(self.checkpoint_path))
        object.__setattr__(self, "processed_dir", Path(self.processed_dir))
        object.__setattr__(self, "output_dir", Path(self.output_dir))


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute MSE, RMSE, MAE, and safe R^2 for 1D or (N, 1) prediction arrays."""
    true_arr = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred_arr = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    if true_arr.size == 0 or pred_arr.size == 0:
        raise ValueError("y_true and y_pred must not be empty.")
    if true_arr.shape != pred_arr.shape:
        raise ValueError(f"Shape mismatch: y_true {true_arr.shape} vs y_pred {pred_arr.shape}.")
    if not np.all(np.isfinite(true_arr)) or not np.all(np.isfinite(pred_arr)):
        raise ValueError("y_true and y_pred must contain only finite values.")

    diff = true_arr - pred_arr
    mse = float(np.mean(diff**2))
    rmse = float(math.sqrt(mse))
    mae = float(np.mean(np.abs(diff)))

    ss_res = float(np.sum(diff**2))
    ss_tot = float(np.sum((true_arr - np.mean(true_arr)) ** 2))
    if ss_tot <= 0.0:
        r2: float | None = None
        r2_status = "undefined_zero_target_variance"
    else:
        r2 = float(1.0 - (ss_res / ss_tot))
        r2_status = "defined"

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "r2_status": r2_status,
    }


def _recover_physical_coordinates(
    x_scaled: np.ndarray,
    feature_columns: tuple[str, ...],
    feature_min: dict[str, float],
    feature_max: dict[str, float],
) -> dict[str, np.ndarray]:
    """Invert training-fitted Min-Max scaling back to physical coordinates for reporting."""
    recovered: dict[str, np.ndarray] = {}
    for idx, scaled_col in enumerate(feature_columns):
        raw_name = scaled_col.removesuffix("_scaled")
        f_min = feature_min[raw_name]
        f_max = feature_max[raw_name]
        recovered[raw_name] = x_scaled[:, idx].astype(np.float64) * (f_max - f_min) + f_min
    return recovered


def evaluate_baseline_model(
    config: BaselineEvaluationConfig = BaselineEvaluationConfig(),
) -> dict[str, Any]:
    """Load a trained BaselineFNN checkpoint and evaluate on validation sensor data."""
    target_device = resolve_device(config.device)
    model, payload = load_baseline_checkpoint(
        config.checkpoint_path,
        device=str(target_device),
        use_best_weights=config.use_best_weights,
    )
    model.eval()

    data = load_model_ready_data(config.processed_dir)
    expected_features = ["x_scaled", "y_scaled", "time_scaled"]
    if list(data.feature_columns) != expected_features:
        raise ValueError(f"Unexpected feature columns {data.feature_columns}; expected {expected_features}.")

    ckpt_data_cols = payload.get("data_columns", {})
    if ckpt_data_cols:
        if ckpt_data_cols.get("feature_columns") != expected_features:
            raise ValueError(
                f"Checkpoint feature columns {ckpt_data_cols.get('feature_columns')} "
                f"do not match loader features {expected_features}."
            )
        if ckpt_data_cols.get("target_column") != data.target_column:
            raise ValueError(
                f"Checkpoint target column {ckpt_data_cols.get('target_column')} "
                f"does not match loader target {data.target_column}."
            )

    val_tensors = data.as_torch_tensors(device=str(target_device))
    x_val_tensor: torch.Tensor = val_tensors["X_val"]

    with torch.no_grad():
        preds_tensor = model(x_val_tensor)

    if preds_tensor.shape != tuple(data.y_val.shape):
        raise ValueError(
            f"Expected prediction shape {tuple(data.y_val.shape)}, got {tuple(preds_tensor.shape)}."
        )

    preds_norm_2d = preds_tensor.detach().cpu().numpy().astype(np.float64)
    if not np.all(np.isfinite(preds_norm_2d)):
        raise RuntimeError("Model produced non-finite validation predictions.")

    y_true_norm = data.y_val.reshape(-1).astype(np.float64)
    y_pred_norm = preds_norm_2d.reshape(-1)

    normalized_metrics = compute_regression_metrics(y_true_norm, y_pred_norm)

    # Verify loaded checkpoint matches recorded best/final validation MSE when present
    ckpt_metrics = payload.get("metrics", {})
    ckpt_best_epoch = ckpt_metrics.get("best_epoch")
    ckpt_ref_loss = (
        ckpt_metrics.get("best_val_loss")
        if config.use_best_weights
        else ckpt_metrics.get("final_val_loss")
    )
    checkpoint_loss_verified = False
    if ckpt_ref_loss is not None:
        if not math.isclose(normalized_metrics["mse"], float(ckpt_ref_loss), rel_tol=1e-4, abs_tol=1e-6):
            raise RuntimeError(
                f"Evaluated normalized MSE ({normalized_metrics['mse']}) does not match "
                f"checkpoint reference loss ({ckpt_ref_loss})."
            )
        checkpoint_loss_verified = True

    # Apply the exact same training-fitted inverse transformation to predictions and targets
    y_true_kelvin = np.asarray(data.preprocessor.inverse_transform_target(y_true_norm), dtype=np.float64)
    y_pred_kelvin = np.asarray(data.preprocessor.inverse_transform_target(y_pred_norm), dtype=np.float64)
    abs_error_kelvin = np.abs(y_true_kelvin - y_pred_kelvin)

    kelvin_raw = compute_regression_metrics(y_true_kelvin, y_pred_kelvin)
    kelvin_metrics = {
        "mse_K2": kelvin_raw["mse"],
        "rmse_K": kelvin_raw["rmse"],
        "mae_K": kelvin_raw["mae"],
        "r2": kelvin_raw["r2"],
        "r2_status": kelvin_raw["r2_status"],
    }

    assert data.preprocessor.feature_min_ is not None and data.preprocessor.feature_max_ is not None
    coords = _recover_physical_coordinates(
        data.X_val,
        data.feature_columns,
        data.preprocessor.feature_min_,
        data.preprocessor.feature_max_,
    )

    predictions_df = pd.DataFrame(
        {
            "sample_index": np.arange(len(y_true_norm), dtype=np.int64),
            "x": coords["x"],
            "y": coords["y"],
            "time": coords["time"],
            "y_true_scaled": y_true_norm,
            "y_pred_scaled": y_pred_norm,
            "actual_temperature_K": y_true_kelvin,
            "predicted_temperature_K": y_pred_kelvin,
            "abs_error_K": abs_error_kelvin,
        }
    )

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = out_dir / config.predictions_filename
    metrics_path = out_dir / config.metrics_filename
    predictions_df.to_csv(predictions_path, index=False)

    metrics_payload: dict[str, Any] = {
        "evaluation_scope": (
            "Validation-set evaluation against noisy sensor targets (temperature_noisy / "
            "temperature_scaled). Because the validation split was used for best-epoch "
            "checkpoint selection, these metrics are not independent test-set results and do "
            "not evaluate against the analytical reference grid."
        ),
        "n_validation_samples": int(len(y_true_norm)),
        "checkpoint": {
            "path": str(config.checkpoint_path),
            "used_best_weights": bool(config.use_best_weights),
            "epoch": int(ckpt_best_epoch) if config.use_best_weights and ckpt_best_epoch is not None else ckpt_metrics.get("epochs_completed"),
            "best_epoch": ckpt_best_epoch,
            "recorded_reference_val_mse": ckpt_ref_loss,
            "checkpoint_loss_verified": checkpoint_loss_verified,
        },
        "model_architecture": {
            "class": "BaselineFNN",
            **payload["model_config"],
            "trainable_parameters": model.count_parameters(),
        },
        "device_used": str(target_device),
        "target_scaler": {
            "method": "z_score_standardization",
            "mean_K": data.preprocessor.target_mean_,
            "std_K": data.preprocessor.target_std_,
            "ddof": 0,
        },
        "normalized_metrics": normalized_metrics,
        "kelvin_metrics": kelvin_metrics,
        "error_summary_K": {
            "min_abs_error_K": float(np.min(abs_error_kelvin)),
            "median_abs_error_K": float(np.median(abs_error_kelvin)),
            "mean_abs_error_K": float(np.mean(abs_error_kelvin)),
            "max_abs_error_K": float(np.max(abs_error_kelvin)),
        },
        "artifacts": {
            "predictions_csv": str(predictions_path),
            "metrics_json": str(metrics_path),
        },
    }

    metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")
    return metrics_payload


if __name__ == "__main__":
    summary = evaluate_baseline_model()
    print(json.dumps(summary, indent=2))
