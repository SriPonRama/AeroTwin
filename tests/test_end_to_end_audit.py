"""Focused end-to-end audit tests for the Day 3 AeroTwin data pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_processing import (
    ThermalDataPreprocessor,
    generate_all_datasets,
    load_model_ready_data,
    run_preprocessing_pipeline,
    split_sensor_observations,
)


def test_end_to_end_pipeline_consistency_and_metadata_agreement(tmp_path: Path) -> None:
    """Verify synthetic generation -> preprocessing -> loader -> inverse transform."""
    syn_dir = tmp_path / "synthetic"
    proc_a = tmp_path / "processed_a"
    proc_b = tmp_path / "processed_b"

    counts = generate_all_datasets(output_dir=syn_dir)
    assert counts["sensor_observations"] == 600
    assert counts["reference_solution"] == 51_005

    run_preprocessing_pipeline(syn_dir / "sensor_observations.csv", proc_a)
    run_preprocessing_pipeline(syn_dir / "sensor_observations.csv", proc_b)

    for filename in ("train_processed.csv", "validation_processed.csv", "preprocessing_metadata.json"):
        assert (proc_a / filename).read_bytes() == (proc_b / filename).read_bytes()

    # Verify saved metadata exactly matches training split statistics only
    raw_sensor = pd.read_csv(syn_dir / "sensor_observations.csv")
    train_raw, val_raw = split_sensor_observations(raw_sensor)
    meta = json.loads((proc_a / "preprocessing_metadata.json").read_text(encoding="utf-8"))

    for col in ("x", "y", "time"):
        assert meta["feature_bounds"][col]["min"] == float(train_raw[col].min())
        assert meta["feature_bounds"][col]["max"] == float(train_raw[col].max())

    assert meta["target_statistics"]["mean"] == float(train_raw["temperature_noisy"].mean())
    assert meta["target_statistics"]["std"] == float(train_raw["temperature_noisy"].std(ddof=0))

    # Verify loader outputs preserve row order and match raw splits
    data = load_model_ready_data(proc_a)
    assert data.X_train.shape == (500, 3)
    assert data.y_train.shape == (500, 1)
    assert data.X_val.shape == (100, 3)
    assert data.y_val.shape == (100, 1)
    np.testing.assert_allclose(data.train_temperature_noisy, train_raw["temperature_noisy"].to_numpy())
    np.testing.assert_allclose(data.val_temperature_noisy, val_raw["temperature_noisy"].to_numpy())

    # Verify inverse transformation for arbitrary normalized model predictions
    loaded_prep = ThermalDataPreprocessor.load_metadata(proc_a / "preprocessing_metadata.json")
    arbitrary_scaled = np.array([-2.0, -0.5, 0.0, 1.0, 3.5], dtype=np.float32)
    restored_k = loaded_prep.inverse_transform_target(arbitrary_scaled)
    rescaled = loaded_prep.transform_target(restored_k)
    np.testing.assert_allclose(rescaled, arbitrary_scaled, rtol=1e-7, atol=1e-7)
