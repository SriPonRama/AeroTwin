"""Data processing module for AeroTwin."""

from __future__ import annotations

from typing import Any

__all__ = [
    "DEFAULT_DATASET_CONFIG",
    "FEATURE_COLUMNS",
    "ModelReadyData",
    "SCALED_FEATURE_COLUMNS",
    "SCALED_TARGET_COLUMN",
    "SyntheticDatasetConfig",
    "TARGET_COLUMN",
    "ThermalDataPreprocessor",
    "analyze_boundary_points",
    "analyze_collocation_points",
    "analyze_initial_conditions",
    "analyze_reference_solution",
    "analyze_sensor_observations",
    "build_dataset_metadata",
    "generate_all_datasets",
    "generate_reference_solution",
    "has_torch",
    "inspect_dataset_integrity",
    "load_model_ready_data",
    "load_synthetic_datasets",
    "run_full_eda",
    "run_preprocessing_pipeline",
    "sample_boundary_points",
    "sample_collocation_points",
    "sample_initial_conditions",
    "sample_sensor_observations",
    "save_datasets",
    "split_sensor_observations",
    "to_torch_tensors",
    "verify_model_ready_data",
]

_CONFIG_EXPORTS = {"DEFAULT_DATASET_CONFIG", "SyntheticDatasetConfig"}
_VALIDATION_EXPORTS = {
    "analyze_boundary_points",
    "analyze_collocation_points",
    "analyze_initial_conditions",
    "analyze_reference_solution",
    "analyze_sensor_observations",
    "inspect_dataset_integrity",
    "load_synthetic_datasets",
    "run_full_eda",
}
_PREPROCESSOR_EXPORTS = {
    "FEATURE_COLUMNS",
    "SCALED_FEATURE_COLUMNS",
    "SCALED_TARGET_COLUMN",
    "TARGET_COLUMN",
    "ThermalDataPreprocessor",
    "run_preprocessing_pipeline",
    "split_sensor_observations",
}
_DATA_LOADER_EXPORTS = {
    "ModelReadyData",
    "has_torch",
    "load_model_ready_data",
    "to_torch_tensors",
    "verify_model_ready_data",
}


def __getattr__(name: str) -> Any:
    if name in _CONFIG_EXPORTS:
        from src.data_processing import dataset_config

        return getattr(dataset_config, name)
    if name in _VALIDATION_EXPORTS:
        from src.data_processing import dataset_validation

        return getattr(dataset_validation, name)
    if name in _PREPROCESSOR_EXPORTS:
        from src.data_processing import preprocessor

        return getattr(preprocessor, name)
    if name in _DATA_LOADER_EXPORTS:
        from src.data_processing import data_loader

        return getattr(data_loader, name)
    if name in __all__:
        from src.data_processing import synthetic_generator

        return getattr(synthetic_generator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
