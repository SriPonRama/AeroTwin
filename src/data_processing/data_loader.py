"""Model-ready data loader and verification utilities for AeroTwin."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from src.data_processing.preprocessor import (
    SCALED_FEATURE_COLUMNS,
    SCALED_TARGET_COLUMN,
    TARGET_COLUMN,
    ThermalDataPreprocessor,
)

REQUIRED_PROCESSED_COLUMNS: Final[tuple[str, ...]] = (
    *SCALED_FEATURE_COLUMNS,
    SCALED_TARGET_COLUMN,
    TARGET_COLUMN,
    "temperature",
    "split",
)


@dataclass(frozen=True)
class ModelReadyData:
    """Container holding model-ready float32 NumPy arrays and traceability targets.

    Attributes:
        X_train: Training inputs of shape (N_train, 3) in order (x_scaled, y_scaled, time_scaled).
        y_train: Training targets of shape (N_train, 1) from temperature_scaled.
        X_val: Validation inputs of shape (N_val, 3) in order (x_scaled, y_scaled, time_scaled).
        y_val: Validation targets of shape (N_val, 1) from temperature_scaled.
        feature_columns: Exact ordered input feature names.
        target_column: Scaled target column name.
        train_temperature_noisy: Raw noisy training temperatures (K) for evaluation.
        train_temperature_exact: Exact analytical training temperatures (K) for reference only.
        val_temperature_noisy: Raw noisy validation temperatures (K) for evaluation.
        val_temperature_exact: Exact analytical validation temperatures (K) for reference only.
        preprocessor: Read-only fitted preprocessor loaded from preprocessing_metadata.json.
    """

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    feature_columns: tuple[str, ...]
    target_column: str
    train_temperature_noisy: np.ndarray
    train_temperature_exact: np.ndarray
    val_temperature_noisy: np.ndarray
    val_temperature_exact: np.ndarray
    preprocessor: ThermalDataPreprocessor

    def as_torch_tensors(self, device: str | None = None) -> dict[str, Any]:
        """Convert float32 model arrays into PyTorch tensors when PyTorch is installed."""
        return to_torch_tensors(self, device=device)


def has_torch() -> bool:
    """Return True if PyTorch is importable in the current environment."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def to_torch_tensors(data: ModelReadyData, device: str | None = None) -> dict[str, Any]:
    """Convert ModelReadyData NumPy float32 arrays to PyTorch float32 tensors lazily.

    Raises:
        ImportError: If PyTorch is not installed in the current environment.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is not installed in this environment. Install torch during Day 4 "
            "to convert model-ready arrays to PyTorch tensors."
        ) from exc

    kwargs: dict[str, Any] = {"dtype": torch.float32}
    if device is not None:
        kwargs["device"] = device

    return {
        "X_train": torch.tensor(data.X_train, **kwargs),
        "y_train": torch.tensor(data.y_train, **kwargs),
        "X_val": torch.tensor(data.X_val, **kwargs),
        "y_val": torch.tensor(data.y_val, **kwargs),
    }


def _validate_processed_split(
    csv_path: Path,
    expected_split: str,
    feature_columns: tuple[str, ...],
    target_column: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load one processed CSV, validate schema/splits/finiteness, and extract float32 arrays."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Processed dataset file not found: {csv_path}")

    if "temperature" in feature_columns or "temperature_noisy" in feature_columns or target_column in feature_columns:
        raise ValueError("Target columns must never be included in model input feature_columns.")

    df = pd.read_csv(csv_path)
    required = (*feature_columns, target_column, TARGET_COLUMN, "temperature", "split")
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {csv_path.name}: {missing}")

    if df.empty:
        raise ValueError(f"Processed dataset {csv_path.name} must not be empty.")

    if df["split"].isna().any() or not (df["split"] == expected_split).all():
        actual_splits = sorted(df["split"].dropna().unique().tolist())
        raise ValueError(
            f"Expected all rows in {csv_path.name} to have split='{expected_split}', "
            f"found {actual_splits}."
        )

    numeric_check_cols = (*feature_columns, target_column, TARGET_COLUMN, "temperature")
    for col in numeric_check_cols:
        try:
            col_vals = df[col].to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Column '{col}' in {csv_path.name} must be numeric.") from exc
        if not np.all(np.isfinite(col_vals)):
            raise ValueError(f"Column '{col}' in {csv_path.name} contains NaN or infinite values.")

    X = np.ascontiguousarray(df.loc[:, list(feature_columns)].to_numpy(dtype=np.float32))
    y = np.ascontiguousarray(df[target_column].to_numpy(dtype=np.float32).reshape(-1, 1))
    temp_noisy = np.ascontiguousarray(df[TARGET_COLUMN].to_numpy(dtype=np.float64))
    temp_exact = np.ascontiguousarray(df["temperature"].to_numpy(dtype=np.float64))

    if X.ndim != 2 or X.shape[1] != len(feature_columns):
        raise ValueError(f"Invalid feature shape {X.shape} extracted from {csv_path.name}.")
    if y.ndim != 2 or y.shape != (X.shape[0], 1):
        raise ValueError(f"Invalid target shape {y.shape} extracted from {csv_path.name}.")
    if X.dtype != np.float32 or y.dtype != np.float32:
        raise TypeError(f"Expected float32 arrays, got X={X.dtype}, y={y.dtype}.")

    return X, y, temp_noisy, temp_exact


def load_model_ready_data(
    processed_dir: Path | str = Path("data/processed"),
    feature_columns: tuple[str, ...] = SCALED_FEATURE_COLUMNS,
    target_column: str = SCALED_TARGET_COLUMN,
) -> ModelReadyData:
    """Load processed train/validation CSVs and saved preprocessing metadata read-only."""
    base = Path(processed_dir)
    metadata_path = base / "preprocessing_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Preprocessing metadata file not found: {metadata_path}")

    preprocessor = ThermalDataPreprocessor.load_metadata(metadata_path)
    X_train, y_train, tr_noisy, tr_exact = _validate_processed_split(
        base / "train_processed.csv",
        expected_split="train",
        feature_columns=feature_columns,
        target_column=target_column,
    )
    X_val, y_val, val_noisy, val_exact = _validate_processed_split(
        base / "validation_processed.csv",
        expected_split="validation",
        feature_columns=feature_columns,
        target_column=target_column,
    )

    return ModelReadyData(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        feature_columns=tuple(feature_columns),
        target_column=target_column,
        train_temperature_noisy=tr_noisy,
        train_temperature_exact=tr_exact,
        val_temperature_noisy=val_noisy,
        val_temperature_exact=val_exact,
        preprocessor=preprocessor,
    )


def verify_model_ready_data(processed_dir: Path | str = Path("data/processed")) -> dict[str, Any]:
    """Independently verify shapes, dtypes, reproducibility, and inverse transforms."""
    first = load_model_ready_data(processed_dir)
    second = load_model_ready_data(processed_dir)

    identical_across_loads = bool(
        np.array_equal(first.X_train, second.X_train)
        and np.array_equal(first.y_train, second.y_train)
        and np.array_equal(first.X_val, second.X_val)
        and np.array_equal(first.y_val, second.y_val)
        and first.feature_columns == second.feature_columns
    )

    inv_train = first.preprocessor.inverse_transform_target(first.y_train.ravel())
    inv_val = first.preprocessor.inverse_transform_target(first.y_val.ravel())

    inv_train_second = second.preprocessor.inverse_transform_target(second.y_train.ravel())
    inv_val_second = second.preprocessor.inverse_transform_target(second.y_val.ravel())

    inverse_identical = bool(
        np.array_equal(inv_train, inv_train_second)
        and np.array_equal(inv_val, inv_val_second)
    )

    return {
        "X_train_shape": list(first.X_train.shape),
        "y_train_shape": list(first.y_train.shape),
        "X_val_shape": list(first.X_val.shape),
        "y_val_shape": list(first.y_val.shape),
        "X_train_dtype": str(first.X_train.dtype),
        "y_train_dtype": str(first.y_train.dtype),
        "X_val_dtype": str(first.X_val.dtype),
        "y_val_dtype": str(first.y_val.dtype),
        "feature_columns": list(first.feature_columns),
        "target_column": first.target_column,
        "torch_available": has_torch(),
        "identical_across_repeated_loads": identical_across_loads,
        "inverse_transform_identical_across_loads": inverse_identical,
        "train_inverse_max_abs_error_K": float(np.max(np.abs(inv_train - first.train_temperature_noisy))),
        "val_inverse_max_abs_error_K": float(np.max(np.abs(inv_val - first.val_temperature_noisy))),
    }


if __name__ == "__main__":
    report = verify_model_ready_data()
    print(json.dumps(report, indent=2))
