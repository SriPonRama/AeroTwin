# AeroTwin Model-Ready Data Interface

This document describes the reusable model-ready data loader implemented in [src/data_processing/data_loader.py](../src/data_processing/data_loader.py) and verifies that the Day 3 Phase 1 processed artifacts are ready for the Day 4 conventional neural-network baseline.

---

## 1. How Processed CSVs Are Loaded

`load_model_ready_data(processed_dir="data/processed")` reads three existing artifacts in read-only mode without refitting or modifying preprocessing parameters:

1. `data/processed/train_processed.csv` (`500` rows, `split == "train"`)
2. `data/processed/validation_processed.csv` (`100` rows, `split == "validation"`)
3. `data/processed/preprocessing_metadata.json` (loaded via `ThermalDataPreprocessor.load_metadata`)

During loading, `_validate_processed_split` checks that:
- All required columns exist and match expected split labels (`train` vs `validation`).
- Target columns (`temperature`, `temperature_noisy`, `temperature_scaled`) are never included in `feature_columns`.
- All numeric columns are finite (`NaN` and `±Inf` raise `ValueError`).
- Original CSV row ordering is preserved without random shuffling or re-splitting.

---

## 2. Input & Target Shapes, Feature Ordering, and Data Types

| Array | Shape | Dtype | Exact Column Mapping |
| ----- | ----- | ----- | -------------------- |
| `X_train` | `(500, 3)` | `np.float32` | `("x_scaled", "y_scaled", "time_scaled")` |
| `y_train` | `(500, 1)` | `np.float32` | `"temperature_scaled"` |
| `X_val` | `(100, 3)` | `np.float32` | `("x_scaled", "y_scaled", "time_scaled")` |
| `y_val` | `(100, 1)` | `np.float32` | `"temperature_scaled"` |

Traceability arrays (`train_temperature_noisy`, `train_temperature_exact`, `val_temperature_noisy`, `val_temperature_exact`) are stored separately in `float64` on `ModelReadyData` for evaluation only and are never passed as model inputs.

---

## 3. Usage Example and Optional PyTorch Support

```python
from src.data_processing import load_model_ready_data

data = load_model_ready_data("data/processed")
# NumPy arrays ready for inspection or TensorDataset creation:
# data.X_train -> shape (500, 3), float32
# data.y_train -> shape (500, 1), float32
```

When PyTorch is installed in Day 4, `data.as_torch_tensors(device=...)` (or `to_torch_tensors(data)`) lazily imports `torch` and converts all four `float32` arrays to `torch.float32` tensors. PyTorch is **not** required to import or use `load_model_ready_data`.

---

## 4. How Original Kelvin Temperatures Are Recovered

Predictions produced by a model trained on `temperature_scaled` are converted back to physical temperatures in Kelvin using the saved training-set z-score statistics from `preprocessing_metadata.json`:

```python
pred_kelvin = data.preprocessor.inverse_transform_target(y_pred_scaled.ravel())
```

Because `y_train` and `y_val` are cast to `float32` for deep learning compatibility, round-trip inverse transformation against `temperature_noisy` exhibits only negligible `float32` rounding error (`~9.18e-6 K` max on training, `~8.63e-6 K` max on validation).

---

## 5. Consumption by the Day 4 Baseline Model

In Day 4, the conventional PyTorch MLP baseline will:

1. Call `load_model_ready_data("data/processed")` and convert arrays via `data.as_torch_tensors()`.
2. Train on `(X_train, y_train)` (`500` noisy observations) and monitor validation loss on `(X_val, y_val)` (`100` noisy observations).
3. Inverse-transform predictions using `data.preprocessor.inverse_transform_target(...)` to evaluate physical RMSE/MAE in Kelvin against both `val_temperature_noisy` and the exact analytical reference `val_temperature_exact`.
