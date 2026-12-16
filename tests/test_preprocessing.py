"""Automated tests for AeroTwin data preprocessing and feature engineering."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

from src.data_processing.preprocessor import (
    FEATURE_COLUMNS,
    SCALED_FEATURE_COLUMNS,
    ThermalDataPreprocessor,
    run_preprocessing_pipeline,
    split_sensor_observations,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_pipeline_outputs_counts_and_raw_unchanged(tmp_path: Path) -> None:
    """Checks 1, 2, 3, 11 & leakage check: Row counts, zero loss/dups, raw CSV preserved."""
    src_csv = Path("data/synthetic/sensor_observations.csv")
    temp_input = tmp_path / "sensor_observations.csv"
    shutil.copy2(src_csv, temp_input)
    hash_before = _sha256(temp_input)

    out_dir = tmp_path / "processed"
    summary = run_preprocessing_pipeline(input_csv=temp_input, output_dir=out_dir)

    assert _sha256(temp_input) == hash_before
    assert summary["train_rows"] == 500
    assert summary["validation_rows"] == 100

    train_df = pd.read_csv(out_dir / "train_processed.csv")
    val_df = pd.read_csv(out_dir / "validation_processed.csv")
    raw_df = pd.read_csv(temp_input)

    assert len(train_df) == 500
    assert len(val_df) == 100
    assert len(train_df) + len(val_df) == len(raw_df)
    assert train_df.duplicated().sum() == 0
    assert val_df.duplicated().sum() == 0
    assert (train_df["split"] == "train").all()
    assert (val_df["split"] == "validation").all()

    expected_cols = [
        "x_scaled",
        "y_scaled",
        "time_scaled",
        "temperature_scaled",
        "temperature_noisy",
        "temperature",
        "split",
    ]
    assert list(train_df.columns) == expected_cols
    assert list(val_df.columns) == expected_cols

    # Exact analytical temperature must never be in model input features
    assert "temperature" not in FEATURE_COLUMNS
    assert "temperature" not in SCALED_FEATURE_COLUMNS
    metadata = json.loads((out_dir / "preprocessing_metadata.json").read_text(encoding="utf-8"))
    assert metadata["feature_columns"] == ["x", "y", "time"]
    assert metadata["target_column"] == "temperature_noisy"

    # Traceability: scaled columns preserve exact correspondence to raw rows
    raw_train = raw_df.loc[raw_df["split"] == "train"].reset_index(drop=True)
    raw_val = raw_df.loc[raw_df["split"] == "validation"].reset_index(drop=True)
    np.testing.assert_allclose(train_df["temperature_noisy"], raw_train["temperature_noisy"])
    np.testing.assert_allclose(train_df["temperature"], raw_train["temperature"])
    np.testing.assert_allclose(val_df["temperature_noisy"], raw_val["temperature_noisy"])
    np.testing.assert_allclose(val_df["temperature"], raw_val["temperature"])


def test_training_normalization_ranges_and_target_stats() -> None:
    """Checks 4, 6, 7: Train features in [0, 1], target z-score N(0,1), exact inverse."""
    raw_df = pd.read_csv("data/synthetic/sensor_observations.csv")
    train_raw, _ = split_sensor_observations(raw_df)

    prep = ThermalDataPreprocessor().fit(train_raw)
    train_proc = prep.transform(train_raw)

    for col in ("x_scaled", "y_scaled", "time_scaled"):
        vals = train_proc[col].to_numpy()
        assert np.all(np.isfinite(vals))
        assert np.min(vals) == pytest.approx(0.0, abs=1e-12)
        assert np.max(vals) == pytest.approx(1.0, abs=1e-12)

    t_scaled = train_proc["temperature_scaled"].to_numpy()
    assert float(np.mean(t_scaled)) == pytest.approx(0.0, abs=1e-12)
    assert float(np.std(t_scaled, ddof=0)) == pytest.approx(1.0, abs=1e-12)

    restored = prep.inverse_transform_target(t_scaled)
    np.testing.assert_allclose(restored, train_raw["temperature_noisy"].to_numpy(), rtol=1e-12, atol=1e-12)

    scalar_restored = prep.inverse_transform_target(float(t_scaled[0]))
    assert isinstance(scalar_restored, float)
    assert scalar_restored == pytest.approx(float(train_raw["temperature_noisy"].iloc[0]), rel=1e-12, abs=1e-12)


def test_validation_uses_training_fitted_parameters_without_clipping() -> None:
    """Check 5: Validation transformation uses train parameters and does not clip."""
    train_df = pd.DataFrame(
        {
            "x": [0.001, 0.005, 0.009],
            "y": [0.002, 0.004, 0.008],
            "time": [0.2, 1.0, 1.8],
            "temperature": [400.0, 500.0, 350.0],
            "temperature_noisy": [401.0, 499.0, 352.0],
            "split": ["train", "train", "train"],
        }
    )
    # Include a validation point intentionally outside training bounds
    val_df = pd.DataFrame(
        {
            "x": [0.000, 0.010],
            "y": [0.005, 0.005],
            "time": [0.0, 2.0],
            "temperature": [300.0, 310.0],
            "temperature_noisy": [300.0, 310.0],
            "split": ["validation", "validation"],
        }
    )

    prep = ThermalDataPreprocessor().fit(train_df)
    val_proc = prep.transform(val_df)

    # x=0.000 with train [0.001, 0.009] -> (0.000 - 0.001) / 0.008 = -0.125 (unclipped)
    assert val_proc["x_scaled"].iloc[0] == pytest.approx(-0.125, abs=1e-12)
    assert val_proc["x_scaled"].iloc[1] == pytest.approx(1.125, abs=1e-12)
    assert val_proc["time_scaled"].iloc[0] == pytest.approx(-0.125, abs=1e-12)
    assert val_proc["time_scaled"].iloc[1] == pytest.approx(1.125, abs=1e-12)


def test_metadata_save_and_load_roundtrip(tmp_path: Path) -> None:
    """Check 10: Saving and loading preprocessing_metadata.json yields identical outputs."""
    raw_df = pd.read_csv("data/synthetic/sensor_observations.csv")
    train_raw, val_raw = split_sensor_observations(raw_df)

    prep = ThermalDataPreprocessor().fit(train_raw)
    prep.set_validation_count(len(val_raw))
    meta_path = prep.save_metadata(tmp_path / "preprocessing_metadata.json")

    loaded = ThermalDataPreprocessor.load_metadata(meta_path)
    pd.testing.assert_frame_equal(prep.transform(val_raw), loaded.transform(val_raw))

    scaled = prep.transform(val_raw)["temperature_scaled"].to_numpy()
    np.testing.assert_allclose(
        prep.inverse_transform_target(scaled),
        loaded.inverse_transform_target(scaled),
        rtol=1e-13,
        atol=1e-13,
    )


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_nan_and_infinite_values_rejected(bad_value: float) -> None:
    """Check 8: Reject NaN and infinite values during fit, transform, and inverse."""
    base_df = pd.DataFrame(
        {
            "x": [0.001, 0.005, 0.009],
            "y": [0.002, 0.004, 0.008],
            "time": [0.2, 1.0, 1.8],
            "temperature": [400.0, 500.0, 350.0],
            "temperature_noisy": [401.0, 499.0, 352.0],
            "split": ["train", "train", "train"],
        }
    )

    prep = ThermalDataPreprocessor().fit(base_df)

    bad_feature_df = base_df.copy()
    bad_feature_df.loc[1, "x"] = bad_value
    with pytest.raises(ValueError):
        ThermalDataPreprocessor().fit(bad_feature_df)
    with pytest.raises(ValueError):
        prep.transform(bad_feature_df)

    bad_target_df = base_df.copy()
    bad_target_df.loc[1, "temperature_noisy"] = bad_value
    with pytest.raises(ValueError):
        ThermalDataPreprocessor().fit(bad_target_df)
    with pytest.raises(ValueError):
        prep.transform(bad_target_df)

    with pytest.raises(ValueError):
        prep.inverse_transform_target(np.array([0.0, bad_value]))


def test_missing_columns_leakage_and_degenerate_stats_errors() -> None:
    """Check 9 & target leakage prevention: Clear errors for bad schemas/zero std."""
    raw_df = pd.read_csv("data/synthetic/sensor_observations.csv")

    with pytest.raises(ValueError, match="Missing required columns"):
        split_sensor_observations(raw_df.drop(columns=["time"]))

    with pytest.raises(ValueError, match="temperature"):
        ThermalDataPreprocessor(feature_columns=("x", "y", "temperature"))

    zero_std_df = pd.DataFrame(
        {
            "x": [0.001, 0.005],
            "y": [0.002, 0.004],
            "time": [0.2, 1.0],
            "temperature": [400.0, 400.0],
            "temperature_noisy": [400.0, 400.0],
            "split": ["train", "train"],
        }
    )
    with pytest.raises(ValueError, match="invalid standard deviation"):
        ThermalDataPreprocessor().fit(zero_std_df)

    zero_range_df = zero_std_df.copy()
    zero_range_df["x"] = [0.005, 0.005]
    zero_range_df["temperature_noisy"] = [400.0, 410.0]
    with pytest.raises(ValueError, match="zero range"):
        ThermalDataPreprocessor().fit(zero_range_df)
