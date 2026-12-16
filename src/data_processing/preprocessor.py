"""Reusable data preprocessing and feature engineering pipeline for AeroTwin."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final, Union

import numpy as np
from numpy.typing import ArrayLike
import pandas as pd

FEATURE_COLUMNS: Final[tuple[str, ...]] = ("x", "y", "time")
SCALED_FEATURE_COLUMNS: Final[tuple[str, ...]] = ("x_scaled", "y_scaled", "time_scaled")
TARGET_COLUMN: Final[str] = "temperature_noisy"
SCALED_TARGET_COLUMN: Final[str] = "temperature_scaled"
TRACEABILITY_COLUMNS: Final[tuple[str, ...]] = ("temperature", "split")
REQUIRED_INPUT_COLUMNS: Final[tuple[str, ...]] = (
    *FEATURE_COLUMNS,
    "temperature",
    TARGET_COLUMN,
    "split",
)

FEATURE_UNITS: Final[dict[str, str]] = {
    "x": "m",
    "y": "m",
    "time": "s",
    "temperature": "K",
    "temperature_noisy": "K",
}


def _validate_finite_numeric_array(values: ArrayLike, name: str) -> np.ndarray:
    """Convert array-like input to float64 and reject non-numeric, NaN, or infinite values."""
    raw = np.asarray(values)
    if raw.dtype == np.bool_ or np.issubdtype(raw.dtype, np.complexfloating):
        raise TypeError(f"{name} must be real numeric values, got dtype {raw.dtype}.")
    try:
        arr = raw.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must contain real numeric values.") from exc

    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must not contain NaN or infinite values.")
    return arr


def _validate_required_columns(df: pd.DataFrame, required: tuple[str, ...], context: str) -> None:
    """Ensure all required columns are present in the DataFrame."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for {context}: {missing}")


def split_sensor_observations(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate sensor observations strictly using the existing ``split`` column."""
    _validate_required_columns(df, REQUIRED_INPUT_COLUMNS, "sensor observation splitting")

    if df["split"].isna().any():
        raise ValueError("The 'split' column must not contain missing values.")

    unique_splits = set(df["split"].unique())
    allowed_splits = {"train", "validation"}
    if not unique_splits.issubset(allowed_splits):
        unexpected = sorted(unique_splits - allowed_splits)
        raise ValueError(f"Unexpected split labels found: {unexpected}. Expected only 'train' and 'validation'.")

    train_df = df.loc[df["split"] == "train"].copy()
    val_df = df.loc[df["split"] == "validation"].copy()

    if train_df.empty or val_df.empty:
        raise ValueError(
            f"Both 'train' and 'validation' splits must be non-empty "
            f"(got train={len(train_df)}, validation={len(val_df)})."
        )
    return train_df, val_df


class ThermalDataPreprocessor:
    """Fits training-only scaling parameters and transforms thermal sensor datasets.

    Input features ``(x, y, time)`` are Min-Max scaled using training-set minima
    and maxima. The noisy target ``temperature_noisy`` is standardized (z-score)
    using training-set mean and population standard deviation (``ddof=0``).
    Validation values are never used to fit scaling statistics and are not clipped.
    """

    SCHEMA_VERSION: Final[str] = "1.0.0"

    def __init__(
        self,
        feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
        target_column: str = TARGET_COLUMN,
    ) -> None:
        if "temperature" in feature_columns or target_column in feature_columns or "split" in feature_columns:
            raise ValueError(
                "Target or split columns ('temperature', 'temperature_noisy', 'split') "
                "must never be included in input feature_columns."
            )
        if len(feature_columns) == 0:
            raise ValueError("feature_columns must not be empty.")

        self.feature_columns: tuple[str, ...] = tuple(feature_columns)
        self.target_column: str = target_column
        self.feature_min_: dict[str, float] | None = None
        self.feature_max_: dict[str, float] | None = None
        self.target_mean_: float | None = None
        self.target_std_: float | None = None
        self.n_train_samples_: int | None = None
        self.n_validation_samples_: int | None = None

    @property
    def is_fitted(self) -> bool:
        """Return True when feature and target scaling parameters have been fitted."""
        return (
            self.feature_min_ is not None
            and self.feature_max_ is not None
            and self.target_mean_ is not None
            and self.target_std_ is not None
        )

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("ThermalDataPreprocessor must be fitted before transforming data.")

    def fit(self, train_df: pd.DataFrame) -> ThermalDataPreprocessor:
        """Fit Min-Max feature bounds and z-score target statistics on training data only."""
        _validate_required_columns(
            train_df,
            (*self.feature_columns, self.target_column),
            "fitting preprocessor",
        )
        if "split" in train_df.columns and not (train_df["split"] == "train").all():
            raise ValueError("Preprocessor must be fitted exclusively on 'train' observations.")

        feature_min: dict[str, float] = {}
        feature_max: dict[str, float] = {}
        for col in self.feature_columns:
            vals = _validate_finite_numeric_array(train_df[col].to_numpy(), f"training feature '{col}'")
            col_min = float(np.min(vals))
            col_max = float(np.max(vals))
            if col_max - col_min <= 0.0:
                raise ValueError(
                    f"Training feature '{col}' has zero range (min == max == {col_min}); "
                    "cannot apply Min-Max normalization."
                )
            feature_min[col] = col_min
            feature_max[col] = col_max

        target_vals = _validate_finite_numeric_array(
            train_df[self.target_column].to_numpy(),
            f"training target '{self.target_column}'",
        )
        target_mean = float(np.mean(target_vals))
        target_std = float(np.std(target_vals, ddof=0))
        if not np.isfinite(target_std) or target_std <= 0.0:
            raise ValueError(
                f"Training target '{self.target_column}' has invalid standard deviation {target_std}; "
                "cannot apply z-score standardization."
            )

        self.feature_min_ = feature_min
        self.feature_max_ = feature_max
        self.target_mean_ = target_mean
        self.target_std_ = target_std
        self.n_train_samples_ = int(len(train_df))
        return self

    def transform_features(self, df: pd.DataFrame) -> np.ndarray:
        """Apply training-fitted Min-Max normalization to input feature columns."""
        self._require_fitted()
        _validate_required_columns(df, self.feature_columns, "feature transformation")
        assert self.feature_min_ is not None and self.feature_max_ is not None

        scaled_cols = []
        for col in self.feature_columns:
            vals = _validate_finite_numeric_array(df[col].to_numpy(), f"feature '{col}'")
            span = self.feature_max_[col] - self.feature_min_[col]
            scaled_cols.append((vals - self.feature_min_[col]) / span)

        return np.column_stack(scaled_cols)

    def transform_target(self, values: Union[pd.DataFrame, ArrayLike]) -> np.ndarray:
        """Apply training-fitted z-score standardization to temperature target values."""
        self._require_fitted()
        assert self.target_mean_ is not None and self.target_std_ is not None

        if isinstance(values, pd.DataFrame):
            _validate_required_columns(values, (self.target_column,), "target transformation")
            raw = values[self.target_column].to_numpy()
        else:
            raw = values

        arr = _validate_finite_numeric_array(raw, f"target '{self.target_column}'")
        return (arr - self.target_mean_) / self.target_std_

    def inverse_transform_target(self, scaled_temperature: ArrayLike) -> Union[float, np.ndarray]:
        """Reverse z-score standardization back to physical temperature in Kelvin."""
        self._require_fitted()
        assert self.target_mean_ is not None and self.target_std_ is not None

        arr = _validate_finite_numeric_array(scaled_temperature, "scaled_temperature")
        restored = arr * self.target_std_ + self.target_mean_
        if restored.ndim == 0:
            return float(restored)
        return restored

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform a split DataFrame while retaining traceability columns."""
        self._require_fitted()
        _validate_required_columns(df, REQUIRED_INPUT_COLUMNS, "dataset transformation")

        scaled_features = self.transform_features(df)
        scaled_target = self.transform_target(df)

        # Ensure exact analytical temperature stays strictly untouched & excluded from features
        _validate_finite_numeric_array(df["temperature"].to_numpy(), "exact 'temperature'")

        return pd.DataFrame(
            {
                "x_scaled": scaled_features[:, 0],
                "y_scaled": scaled_features[:, 1],
                "time_scaled": scaled_features[:, 2],
                SCALED_TARGET_COLUMN: scaled_target,
                self.target_column: df[self.target_column].to_numpy(dtype=np.float64),
                "temperature": df["temperature"].to_numpy(dtype=np.float64),
                "split": df["split"].to_numpy(),
            }
        )

    def set_validation_count(self, n_validation: int) -> None:
        """Record the processed validation sample count for metadata export."""
        self.n_validation_samples_ = int(n_validation)

    def to_metadata(self) -> dict[str, Any]:
        """Serialize fitted parameters, policy, and units to a metadata dictionary."""
        self._require_fitted()
        assert self.feature_min_ is not None and self.feature_max_ is not None
        assert self.target_mean_ is not None and self.target_std_ is not None

        return {
            "schema_version": self.SCHEMA_VERSION,
            "feature_columns": list(self.feature_columns),
            "scaled_feature_columns": list(SCALED_FEATURE_COLUMNS),
            "target_column": self.target_column,
            "scaled_target_column": SCALED_TARGET_COLUMN,
            "traceability_columns": list(TRACEABILITY_COLUMNS),
            "input_normalization": {
                "method": "min_max",
                "formula": "(x - x_min) / (x_max - x_min)",
                "clip_validation": False,
            },
            "target_normalization": {
                "method": "z_score_standardization",
                "formula": "(T - mean_train) / std_train",
                "ddof": 0,
            },
            "fitting_policy": (
                "Fitted exclusively on training observations (split == 'train'); "
                "validation observations and exact analytical 'temperature' never influence scaling parameters."
            ),
            "sample_counts": {
                "train": self.n_train_samples_,
                "validation": self.n_validation_samples_,
            },
            "feature_bounds": {
                col: {
                    "min": self.feature_min_[col],
                    "max": self.feature_max_[col],
                    "unit": FEATURE_UNITS.get(col, "unknown"),
                }
                for col in self.feature_columns
            },
            "target_statistics": {
                "mean": self.target_mean_,
                "std": self.target_std_,
                "unit": FEATURE_UNITS.get(self.target_column, "K"),
            },
            "units": FEATURE_UNITS,
        }

    def save_metadata(self, path: Path | str) -> Path:
        """Save preprocessing parameters and documentation to a JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_metadata(), indent=2) + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def load_metadata(cls, path: Path | str) -> ThermalDataPreprocessor:
        """Load saved preprocessing parameters from JSON into a fitted preprocessor."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        feature_cols = tuple(payload["feature_columns"])
        target_col = str(payload["target_column"])
        instance = cls(feature_columns=feature_cols, target_column=target_col)

        bounds = payload["feature_bounds"]
        instance.feature_min_ = {col: float(bounds[col]["min"]) for col in feature_cols}
        instance.feature_max_ = {col: float(bounds[col]["max"]) for col in feature_cols}

        target_stats = payload["target_statistics"]
        instance.target_mean_ = float(target_stats["mean"])
        instance.target_std_ = float(target_stats["std"])

        counts = payload.get("sample_counts", {})
        instance.n_train_samples_ = counts.get("train")
        instance.n_validation_samples_ = counts.get("validation")
        return instance


def run_preprocessing_pipeline(
    input_csv: Path | str = Path("data/synthetic/sensor_observations.csv"),
    output_dir: Path | str = Path("data/processed"),
) -> dict[str, Any]:
    """Load synthetic sensor observations, fit on train only, and save processed outputs."""
    raw_df = pd.read_csv(input_csv)
    train_raw, val_raw = split_sensor_observations(raw_df)

    preprocessor = ThermalDataPreprocessor()
    preprocessor.fit(train_raw)
    preprocessor.set_validation_count(len(val_raw))

    train_processed = preprocessor.transform(train_raw)
    val_processed = preprocessor.transform(val_raw)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_csv = out_path / "train_processed.csv"
    val_csv = out_path / "validation_processed.csv"
    metadata_json = out_path / "preprocessing_metadata.json"

    train_processed.to_csv(train_csv, index=False)
    val_processed.to_csv(val_csv, index=False)
    preprocessor.save_metadata(metadata_json)

    return {
        "train_rows": len(train_processed),
        "validation_rows": len(val_processed),
        "train_csv": str(train_csv),
        "validation_csv": str(val_csv),
        "metadata_json": str(metadata_json),
        "metadata": preprocessor.to_metadata(),
    }


if __name__ == "__main__":
    summary = run_preprocessing_pipeline()
    print(json.dumps(summary, indent=2))
