"""Automated tests for AeroTwin model-ready data loader and verification."""

from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

from src.data_processing.data_loader import (
    has_torch,
    load_model_ready_data,
    to_torch_tensors,
    verify_model_ready_data,
)


def test_shapes_and_float32_dtypes() -> None:
    """Checks 1 & 2: Exact train/val shapes and float32 dtypes."""
    data = load_model_ready_data("data/processed")

    assert data.X_train.shape == (500, 3)
    assert data.y_train.shape == (500, 1)
    assert data.X_val.shape == (100, 3)
    assert data.y_val.shape == (100, 1)

    assert data.X_train.dtype == np.float32
    assert data.y_train.dtype == np.float32
    assert data.X_val.dtype == np.float32
    assert data.y_val.dtype == np.float32


def test_feature_ordering_target_extraction_and_row_order() -> None:
    """Checks 3, 4 & 5: Exact feature ordering, target extraction, row order, and no leakage."""
    data = load_model_ready_data("data/processed")
    train_df = pd.read_csv("data/processed/train_processed.csv")
    val_df = pd.read_csv("data/processed/validation_processed.csv")

    assert data.feature_columns == ("x_scaled", "y_scaled", "time_scaled")
    assert data.target_column == "temperature_scaled"
    assert "temperature" not in data.feature_columns
    assert "temperature_noisy" not in data.feature_columns
    assert "temperature_scaled" not in data.feature_columns

    expected_X_train = train_df[["x_scaled", "y_scaled", "time_scaled"]].to_numpy(dtype=np.float32)
    expected_y_train = train_df["temperature_scaled"].to_numpy(dtype=np.float32).reshape(-1, 1)
    expected_X_val = val_df[["x_scaled", "y_scaled", "time_scaled"]].to_numpy(dtype=np.float32)
    expected_y_val = val_df["temperature_scaled"].to_numpy(dtype=np.float32).reshape(-1, 1)

    np.testing.assert_array_equal(data.X_train, expected_X_train)
    np.testing.assert_array_equal(data.y_train, expected_y_train)
    np.testing.assert_array_equal(data.X_val, expected_X_val)
    np.testing.assert_array_equal(data.y_val, expected_y_val)


def test_repeated_loading_and_inverse_transformation() -> None:
    """Checks 8 & 9: Repeated loading identical; inverse transform recovers Kelvin values."""
    first = load_model_ready_data("data/processed")
    second = load_model_ready_data("data/processed")

    np.testing.assert_array_equal(first.X_train, second.X_train)
    np.testing.assert_array_equal(first.y_train, second.y_train)
    np.testing.assert_array_equal(first.X_val, second.X_val)
    np.testing.assert_array_equal(first.y_val, second.y_val)

    inv_train = first.preprocessor.inverse_transform_target(first.y_train.ravel())
    inv_val = first.preprocessor.inverse_transform_target(first.y_val.ravel())

    # float32 quantization of y_scaled * std_train (~77.45 K) introduces < 1e-4 K rounding
    np.testing.assert_allclose(inv_train, first.train_temperature_noisy, rtol=1e-6, atol=1e-4)
    np.testing.assert_allclose(inv_val, first.val_temperature_noisy, rtol=1e-6, atol=1e-4)

    summary = verify_model_ready_data("data/processed")
    assert summary["identical_across_repeated_loads"] is True
    assert summary["inverse_transform_identical_across_loads"] is True
    assert summary["train_inverse_max_abs_error_K"] < 1e-4
    assert summary["val_inverse_max_abs_error_K"] < 1e-4


def test_missing_columns_and_leakage_rejected(tmp_path: Path) -> None:
    """Checks 5 & 6: Missing columns, swapped splits, and target leakage raise clear errors."""
    shutil.copytree("data/processed", tmp_path / "processed")
    proc_dir = tmp_path / "processed"

    with pytest.raises(ValueError, match="Target columns"):
        load_model_ready_data(proc_dir, feature_columns=("x_scaled", "y_scaled", "temperature"))

    bad_train = pd.read_csv(proc_dir / "train_processed.csv").drop(columns=["time_scaled"])
    bad_train.to_csv(proc_dir / "train_processed.csv", index=False)
    with pytest.raises(ValueError, match="Missing required columns"):
        load_model_ready_data(proc_dir)


def test_swapped_splits_and_non_finite_values_rejected(tmp_path: Path) -> None:
    """Checks 6 & 7: Swapped split labels and NaN/Inf values raise ValueError."""
    shutil.copytree("data/processed", tmp_path / "processed")
    proc_dir = tmp_path / "processed"

    # Inject NaN into validation feature
    val_df = pd.read_csv(proc_dir / "validation_processed.csv")
    val_df.loc[0, "x_scaled"] = np.nan
    val_df.to_csv(proc_dir / "validation_processed.csv", index=False)
    with pytest.raises(ValueError, match="NaN or infinite"):
        load_model_ready_data(proc_dir)

    # Restore validation and inject Inf into train target
    shutil.copy2("data/processed/validation_processed.csv", proc_dir / "validation_processed.csv")
    train_df = pd.read_csv(proc_dir / "train_processed.csv")
    train_df.loc[0, "temperature_scaled"] = np.inf
    train_df.to_csv(proc_dir / "train_processed.csv", index=False)
    with pytest.raises(ValueError, match="NaN or infinite"):
        load_model_ready_data(proc_dir)

    # Restore train and test split label mismatch
    shutil.copy2("data/processed/train_processed.csv", proc_dir / "train_processed.csv")
    train_df = pd.read_csv(proc_dir / "train_processed.csv")
    train_df.loc[0, "split"] = "validation"
    train_df.to_csv(proc_dir / "train_processed.csv", index=False)
    with pytest.raises(ValueError, match="split='train'"):
        load_model_ready_data(proc_dir)


def test_optional_torch_tensor_conversion_behavior() -> None:
    """Verify optional PyTorch conversion raises clear ImportError when torch is absent."""
    data = load_model_ready_data("data/processed")
    if has_torch():
        tensors = to_torch_tensors(data)
        assert tuple(tensors["X_train"].shape) == (500, 3)
        assert tuple(tensors["y_train"].shape) == (500, 1)
    else:
        with pytest.raises(ImportError, match="PyTorch is not installed"):
            data.as_torch_tensors()
