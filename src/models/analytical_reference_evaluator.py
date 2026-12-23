"""Evaluate trained BaselineFNN against the full analytical reference solution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data_processing.preprocessor import FEATURE_COLUMNS, ThermalDataPreprocessor
from src.models.baseline_evaluator import compute_regression_metrics
from src.models.baseline_trainer import load_baseline_checkpoint, resolve_device
from src.physics.config import DEFAULT_HEAT_TRANSFER_CONFIG, HeatTransferConfig

REQUIRED_REFERENCE_COLUMNS: tuple[str, ...] = ("x", "y", "time", "temperature")


@dataclass(frozen=True)
class AnalyticalReferenceEvalConfig:
    """Configuration for analytical reference evaluation of BaselineFNN.

    Attributes:
        checkpoint_path: Path to the trained PyTorch checkpoint (.pt).
        metadata_path: Path to training-fitted preprocessing_metadata.json.
        reference_csv: Path to data/synthetic/reference_solution.csv.
        output_dir: Destination directory for evaluation outputs.
        device: Target compute device (defaults to ``"cpu"``).
        use_best_weights: Whether to evaluate ``best_model_state_dict`` (best val epoch).
        batch_size: Mini-batch size for memory-efficient inference.
        boundary_tolerance: Spatial tolerance (m) for classifying physical edge points.
        predictions_filename: Output CSV filename for per-point predictions.
        timewise_filename: Output CSV filename for per-snapshot error metrics.
        metrics_filename: Output JSON filename for complete evaluation summary.
    """

    checkpoint_path: Path | str = Path("results/baseline/baseline_model.pt")
    metadata_path: Path | str = Path("data/processed/preprocessing_metadata.json")
    reference_csv: Path | str = Path("data/synthetic/reference_solution.csv")
    output_dir: Path | str = Path("results/baseline/evaluation/analytical_reference")
    device: str = "cpu"
    use_best_weights: bool = True
    batch_size: int = 4096
    boundary_tolerance: float = 1e-12
    predictions_filename: str = "reference_predictions.csv"
    timewise_filename: str = "timewise_error_metrics.csv"
    metrics_filename: str = "analytical_reference_metrics.json"

    def __post_init__(self) -> None:
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {self.batch_size}.")
        if not math.isfinite(self.boundary_tolerance) or self.boundary_tolerance < 0.0:
            raise ValueError(f"boundary_tolerance must be finite and non-negative, got {self.boundary_tolerance}.")

        object.__setattr__(self, "checkpoint_path", Path(self.checkpoint_path))
        object.__setattr__(self, "metadata_path", Path(self.metadata_path))
        object.__setattr__(self, "reference_csv", Path(self.reference_csv))
        object.__setattr__(self, "output_dir", Path(self.output_dir))


def load_and_validate_reference_dataset(
    reference_csv: Path | str,
    physics_config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load analytical reference CSV read-only and validate schema, finiteness, and bounds."""
    csv_path = Path(reference_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Analytical reference dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_REFERENCE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {csv_path.name}: {missing}")
    if df.empty:
        raise ValueError(f"Analytical reference dataset {csv_path.name} must not be empty.")

    for col in REQUIRED_REFERENCE_COLUMNS:
        try:
            vals = df[col].to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Column '{col}' in {csv_path.name} must be numeric.") from exc
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Column '{col}' in {csv_path.name} contains NaN or infinite values.")

    dup_coords = int(df.duplicated(subset=["x", "y", "time"]).sum())
    if dup_coords > 0:
        raise ValueError(f"Found {dup_coords} duplicate (x, y, time) rows in {csv_path.name}.")

    x_vals = df["x"].to_numpy(dtype=np.float64)
    y_vals = df["y"].to_numpy(dtype=np.float64)
    t_vals = df["time"].to_numpy(dtype=np.float64)
    if np.any((x_vals < 0.0) | (x_vals > physics_config.Lx)):
        raise ValueError(f"Reference x coordinates lie outside [0, {physics_config.Lx}] m.")
    if np.any((y_vals < 0.0) | (y_vals > physics_config.Ly)):
        raise ValueError(f"Reference y coordinates lie outside [0, {physics_config.Ly}] m.")
    if np.any((t_vals < 0.0) | (t_vals > physics_config.t_max)):
        raise ValueError(f"Reference time values lie outside [0, {physics_config.t_max}] s.")

    snapshot_counts = {float(k): int(v) for k, v in df["time"].value_counts().sort_index().items()}
    integrity = {
        "n_rows": int(len(df)),
        "n_cols": int(len(df.columns)),
        "columns": list(df.columns),
        "missing_values": 0,
        "infinite_values": 0,
        "duplicate_coordinates": dup_coords,
        "unique_x": int(df["x"].nunique()),
        "unique_y": int(df["y"].nunique()),
        "unique_time": int(df["time"].nunique()),
        "snapshot_counts": snapshot_counts,
        "x_range_m": [float(np.min(x_vals)), float(np.max(x_vals))],
        "y_range_m": [float(np.min(y_vals)), float(np.max(y_vals))],
        "time_range_s": [float(np.min(t_vals)), float(np.max(t_vals))],
        "temperature_range_K": [
            float(df["temperature"].min()),
            float(df["temperature"].max()),
        ],
    }
    return df, integrity


def classify_boundary_points(
    x: np.ndarray,
    y: np.ndarray,
    physics_config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
    tolerance: float = 1e-12,
) -> np.ndarray:
    """Return boolean mask identifying points on the four physical domain edges."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    on_left = np.abs(x_arr - 0.0) <= tolerance
    on_right = np.abs(x_arr - physics_config.Lx) <= tolerance
    on_bottom = np.abs(y_arr - 0.0) <= tolerance
    on_top = np.abs(y_arr - physics_config.Ly) <= tolerance
    return on_left | on_right | on_bottom | on_top


def _detailed_kelvin_metrics(y_true_k: np.ndarray, y_pred_k: np.ndarray) -> dict[str, Any]:
    """Compute Kelvin regression metrics including bias, max, and median absolute error."""
    base = compute_regression_metrics(y_true_k, y_pred_k)
    r2 = base["r2"]
    r2_status = base["r2_status"]
    if float(np.ptp(y_true_k)) <= 1e-11:
        r2 = None
        r2_status = "undefined_zero_target_variance"
    signed_err = y_pred_k - y_true_k  # positive indicates overprediction
    abs_err = np.abs(signed_err)
    return {
        "n_points": int(len(y_true_k)),
        "mae_K": base["mae"],
        "rmse_K": base["rmse"],
        "mse_K2": base["mse"],
        "r2": r2,
        "r2_status": r2_status,
        "max_abs_error_K": float(np.max(abs_err)),
        "median_abs_error_K": float(np.median(abs_err)),
        "mean_signed_error_K": float(np.mean(signed_err)),
    }


def _batched_inference(
    model: torch.nn.Module,
    x_scaled_f32: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Run batched forward passes in eval/no_grad mode while preserving row order."""
    model.eval()
    outputs: list[np.ndarray] = []
    n_rows = int(x_scaled_f32.shape[0])

    with torch.no_grad():
        for start in range(0, n_rows, batch_size):
            end = min(start + batch_size, n_rows)
            batch_tensor = torch.from_numpy(np.ascontiguousarray(x_scaled_f32[start:end])).to(device)
            preds = model(batch_tensor)
            outputs.append(preds.detach().cpu().numpy())

    combined = np.vstack(outputs).astype(np.float64)
    if combined.shape != (n_rows, 1):
        raise ValueError(f"Expected prediction shape ({n_rows}, 1), got {combined.shape}.")
    if not np.all(np.isfinite(combined)):
        raise RuntimeError("Model produced non-finite predictions on analytical reference inputs.")
    return combined


def evaluate_against_analytical_reference(
    config: AnalyticalReferenceEvalConfig = AnalyticalReferenceEvalConfig(),
    physics_config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
) -> dict[str, Any]:
    """Evaluate trained BaselineFNN against the complete analytical reference dataset."""
    target_device = resolve_device(config.device)
    model, payload = load_baseline_checkpoint(
        config.checkpoint_path,
        device=str(target_device),
        use_best_weights=config.use_best_weights,
    )
    model.eval()

    if not config.metadata_path.exists():
        raise FileNotFoundError(f"Preprocessing metadata not found: {config.metadata_path}")
    preprocessor = ThermalDataPreprocessor.load_metadata(config.metadata_path)

    expected_features = ["x_scaled", "y_scaled", "time_scaled"]
    ckpt_cols = payload.get("data_columns", {})
    if ckpt_cols and ckpt_cols.get("feature_columns") != expected_features:
        raise ValueError(
            f"Checkpoint feature columns {ckpt_cols.get('feature_columns')} "
            f"do not match expected {expected_features}."
        )
    if list(preprocessor.feature_columns) != list(FEATURE_COLUMNS):
        raise ValueError(
            f"Preprocessor feature columns {preprocessor.feature_columns} do not match {FEATURE_COLUMNS}."
        )

    ref_df, ref_integrity = load_and_validate_reference_dataset(
        config.reference_csv,
        physics_config=physics_config,
    )

    # Transform inputs using training-fitted Min-Max bounds without clipping
    x_scaled_f64 = preprocessor.transform_features(ref_df)
    if not np.all(np.isfinite(x_scaled_f64)):
        raise RuntimeError("Scaled reference features contain non-finite values.")
    x_scaled_f32 = x_scaled_f64.astype(np.float32)

    scaled_input_ranges = {
        f"{col}_scaled": {
            "min": float(np.min(x_scaled_f32[:, idx])),
            "max": float(np.max(x_scaled_f32[:, idx])),
        }
        for idx, col in enumerate(FEATURE_COLUMNS)
    }

    preds_norm_2d = _batched_inference(
        model=model,
        x_scaled_f32=x_scaled_f32,
        device=target_device,
        batch_size=config.batch_size,
    )
    preds_norm = preds_norm_2d.reshape(-1)

    y_analytical_k = ref_df["temperature"].to_numpy(dtype=np.float64)
    y_analytical_norm = np.asarray(preprocessor.transform_target(y_analytical_k), dtype=np.float64)
    y_predicted_k = np.asarray(preprocessor.inverse_transform_target(preds_norm), dtype=np.float64)

    signed_error_k = y_predicted_k - y_analytical_k
    abs_error_k = np.abs(signed_error_k)

    global_kelvin_metrics = _detailed_kelvin_metrics(y_analytical_k, y_predicted_k)
    global_normalized_metrics = compute_regression_metrics(y_analytical_norm, preds_norm)

    # Per-time snapshot analysis
    timewise_rows: list[dict[str, Any]] = []
    for t_val in sorted(ref_df["time"].unique()):
        mask = np.isclose(ref_df["time"].to_numpy(dtype=np.float64), float(t_val), atol=1e-12)
        t_true = y_analytical_k[mask]
        t_pred = y_predicted_k[mask]
        t_metrics = _detailed_kelvin_metrics(t_true, t_pred)
        timewise_rows.append(
            {
                "time_s": float(t_val),
                **t_metrics,
                "analytical_min_K": float(np.min(t_true)),
                "analytical_max_K": float(np.max(t_true)),
                "analytical_mean_K": float(np.mean(t_true)),
                "predicted_min_K": float(np.min(t_pred)),
                "predicted_max_K": float(np.max(t_pred)),
                "predicted_mean_K": float(np.mean(t_pred)),
            }
        )

    # Spatial & error distribution analysis
    max_idx = int(np.argmax(abs_error_k))
    max_error_location = {
        "sample_index": max_idx,
        "x_m": float(ref_df["x"].iloc[max_idx]),
        "y_m": float(ref_df["y"].iloc[max_idx]),
        "time_s": float(ref_df["time"].iloc[max_idx]),
        "temperature_analytical_K": float(y_analytical_k[max_idx]),
        "temperature_predicted_K": float(y_predicted_k[max_idx]),
        "absolute_error_K": float(abs_error_k[max_idx]),
        "signed_error_K": float(signed_error_k[max_idx]),
    }

    error_distribution = {
        "min_abs_error_K": float(np.min(abs_error_k)),
        "p50_abs_error_K": float(np.percentile(abs_error_k, 50.0)),
        "p90_abs_error_K": float(np.percentile(abs_error_k, 90.0)),
        "p95_abs_error_K": float(np.percentile(abs_error_k, 95.0)),
        "p99_abs_error_K": float(np.percentile(abs_error_k, 99.0)),
        "max_abs_error_K": float(np.max(abs_error_k)),
        "mean_abs_error_K": float(np.mean(abs_error_k)),
        "std_abs_error_K": float(np.std(abs_error_k, ddof=1)) if len(abs_error_k) > 1 else 0.0,
        "mean_signed_error_K": float(np.mean(signed_error_k)),
    }

    boundary_mask = classify_boundary_points(
        ref_df["x"].to_numpy(dtype=np.float64),
        ref_df["y"].to_numpy(dtype=np.float64),
        physics_config=physics_config,
        tolerance=config.boundary_tolerance,
    )
    interior_mask = ~boundary_mask

    boundary_metrics = (
        _detailed_kelvin_metrics(y_analytical_k[boundary_mask], y_predicted_k[boundary_mask])
        if np.any(boundary_mask)
        else None
    )
    interior_metrics = (
        _detailed_kelvin_metrics(y_analytical_k[interior_mask], y_predicted_k[interior_mask])
        if np.any(interior_mask)
        else None
    )

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / config.predictions_filename
    timewise_path = out_dir / config.timewise_filename
    metrics_path = out_dir / config.metrics_filename

    predictions_df = pd.DataFrame(
        {
            "sample_index": np.arange(len(ref_df), dtype=np.int64),
            "x": ref_df["x"].to_numpy(dtype=np.float64),
            "y": ref_df["y"].to_numpy(dtype=np.float64),
            "time": ref_df["time"].to_numpy(dtype=np.float64),
            "temperature_analytical_K": y_analytical_k,
            "temperature_predicted_K": y_predicted_k,
            "absolute_error_K": abs_error_k,
            "signed_error_K": signed_error_k,
        }
    )
    predictions_df.to_csv(predictions_path, index=False)

    pd.DataFrame(timewise_rows).to_csv(timewise_path, index=False)

    ckpt_metrics = payload.get("metrics", {})
    ckpt_epoch = (
        int(ckpt_metrics["best_epoch"])
        if config.use_best_weights and ckpt_metrics.get("best_epoch") is not None
        else ckpt_metrics.get("epochs_completed")
    )

    assert preprocessor.feature_min_ is not None and preprocessor.feature_max_ is not None
    metrics_summary: dict[str, Any] = {
        "evaluation_scope": (
            "Synthetic benchmark evaluation of trained BaselineFNN against the complete "
            "analytical 2D transient heat-conduction reference grid (reference_solution.csv). "
            "Distinct from Phase 1 noisy validation sensor metrics. The reference dataset "
            "originates from the same analytical equation and is not independent experimental data."
        ),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_evaluated_points": int(len(ref_df)),
        "reference_dataset_integrity": ref_integrity,
        "checkpoint": {
            "path": str(config.checkpoint_path),
            "used_best_weights": bool(config.use_best_weights),
            "epoch": ckpt_epoch,
            "best_epoch": ckpt_metrics.get("best_epoch"),
        },
        "model_architecture": {
            "class": "BaselineFNN",
            **payload["model_config"],
            "trainable_parameters": model.count_parameters(),
        },
        "device_used": str(target_device),
        "input_scaler": {
            "method": "min_max",
            "clip_applied": False,
            "feature_bounds": {
                col: {
                    "min": preprocessor.feature_min_[col],
                    "max": preprocessor.feature_max_[col],
                }
                for col in FEATURE_COLUMNS
            },
            "scaled_reference_ranges": scaled_input_ranges,
        },
        "target_scaler": {
            "method": "z_score_standardization",
            "mean_K": preprocessor.target_mean_,
            "std_K": preprocessor.target_std_,
            "ddof": 0,
        },
        "temperature_ranges_K": {
            "analytical_min_K": float(np.min(y_analytical_k)),
            "analytical_max_K": float(np.max(y_analytical_k)),
            "predicted_min_K": float(np.min(y_predicted_k)),
            "predicted_max_K": float(np.max(y_predicted_k)),
        },
        "global_kelvin_metrics": global_kelvin_metrics,
        "global_normalized_metrics": global_normalized_metrics,
        "error_distribution": error_distribution,
        "max_error_location": max_error_location,
        "boundary_vs_interior": {
            "boundary_tolerance_m": config.boundary_tolerance,
            "boundary": boundary_metrics,
            "interior": interior_metrics,
        },
        "timewise_metrics": timewise_rows,
        "artifacts": {
            "reference_predictions_csv": str(predictions_path),
            "timewise_error_metrics_csv": str(timewise_path),
            "analytical_reference_metrics_json": str(metrics_path),
        },
    }

    metrics_path.write_text(json.dumps(metrics_summary, indent=2) + "\n", encoding="utf-8")
    return metrics_summary


if __name__ == "__main__":
    report = evaluate_against_analytical_reference()
    print(json.dumps(report, indent=2))
