# AeroTwin Day 3 End-to-End Data Readiness Report

> **Audit Status:** **PASSED — Ready for Day 4 Neural-Network Baseline Development**  
> **Scope Notice:** This report documents an independent audit of AeroTwin's complete synthetic thermal data pipeline. No neural network, PyTorch model, or PINN training logic has been implemented or executed.

---

## 1. Pipeline Architecture

AeroTwin's end-to-end data pipeline connects mathematical physics to model-ready tensors through cleanly separated, single-responsibility modules:

```text
Analytical Heat Model (src/physics/config.py, src/physics/heat_transfer.py)
        │
        ▼
Synthetic Dataset Generator (src/data_processing/synthetic_generator.py, random_seed=42)
        │
        ├──► data/synthetic/sensor_observations.csv (600 noisy observations: 500 train / 100 val)
        ├──► data/synthetic/collocation_points.csv  (10,000 interior PDE points)
        ├──► data/synthetic/boundary_points.csv     (1,000 Dirichlet boundary points)
        ├──► data/synthetic/initial_conditions.csv  (1,000 t=0 points)
        └──► data/synthetic/reference_solution.csv  (51,005 analytical reference grid nodes)
                │
                ▼ (sensor_observations.csv split strictly via `split` column)
Preprocessing & Feature Engineering (src/data_processing/preprocessor.py)
        │
        ├──► data/processed/train_processed.csv          (500 × 7)
        ├──► data/processed/validation_processed.csv     (100 × 7)
        └──► data/processed/preprocessing_metadata.json  (training-only parameters)
                │
                ▼ (read-only load, schema/finiteness checks, no refitting)
Model-Ready Data Loader (src/data_processing/data_loader.py)
        │
        └──► float32 arrays: X_train (500, 3), y_train (500, 1), X_val (100, 3), y_val (100, 1)
```

---

## 2. Dataset Inventory

Audited using `run_full_eda("data/synthetic")` from [src/data_processing/dataset_validation.py](../src/data_processing/dataset_validation.py). Every dataset passed structural, finiteness, uniqueness, and domain-bounds checks without altering raw CSVs:

| Dataset Artifact | Rows × Cols | Missing | Infinite | Duplicate Rows / Coords | Domain Checks | Role |
| ---------------- | ----------- | ------- | -------- | ----------------------- | ------------- | ---- |
| `data/synthetic/sensor_observations.csv` | `600 × 6` | `0` | `0` | `0` / `0` | Passed | Supervised noisy train/val observations |
| `data/synthetic/collocation_points.csv` | `10,000 × 3` | `0` | `0` | `0` / `0` | Passed | Future PINN PDE residual points |
| `data/synthetic/boundary_points.csv` | `1,000 × 5` | `0` | `0` | `0` / `0` | Passed | Future PINN Dirichlet BC points (`Tb = 300 K`) |
| `data/synthetic/initial_conditions.csv` | `1,000 × 4` | `0` | `0` | `0` / `0` | Passed | Future PINN `t = 0` IC points |
| `data/synthetic/reference_solution.csv` | `51,005 × 4` | `0` | `0` | `0` / `0` | Passed | Held-out analytical evaluation grid (`101 × 101 × 5`) |
| `data/processed/train_processed.csv` | `500 × 7` | `0` | `0` | `0` / `0` | Passed | Scaled training inputs and target |
| `data/processed/validation_processed.csv` | `100 × 7` | `0` | `0` | `0` / `0` | Passed | Scaled validation inputs and target |

---

## 3. Training and Validation Statistics

- **Raw Sensor Observations (`600` rows, `500` train / `100` validation):**
  - Exact analytical `temperature`: min `300.0282 K`, max `740.4460 K`, mean `354.4553 K`, std `82.6009 K`.
  - Noisy `temperature_noisy` ($\varepsilon \sim \mathcal{N}(0, 2^2)\ \text{K}$): min `295.8138 K`, max `738.6261 K`, mean `354.5199 K`, std `82.4813 K`.
- **Processed Training Split (`500` rows):**
  - `x_scaled`, `y_scaled`, `time_scaled`: min `0.0`, max `1.0` (exact training extrema).
  - `temperature_scaled`: mean `-4.29e-09` (in `float32`; `1.07e-17` in `float64`), std `1.0000` (`ddof=0`).
- **Processed Validation Split (`100` rows):**
  - `x_scaled`: `[0.001421, 0.934814]`
  - `y_scaled`: `[0.010925, 0.995411]`
  - `time_scaled`: `[0.003399, 0.993738]`
  - `temperature_scaled`: mean `0.289652`, std `1.312937` (`float32`), transformed using training parameters without clipping or refitting.

---

## 4. Normalization Configuration

Verified directly against `data/processed/preprocessing_metadata.json` (`schema_version = "1.0.0"`):

- **Input Features (`x`, `y`, `time`) — Min-Max Scaling** $(x - x_{\min,\text{train}}) / (x_{\max,\text{train}} - x_{\min,\text{train}})$:
  - `x` (`m`): `min = 5.688798890827296e-05`, `max = 0.009966281393853929` (`0.0` discrepancy vs `train` split)
  - `y` (`m`): `min = 8.385280849098066e-06`, `max = 0.009994893955734744` (`0.0` discrepancy vs `train` split)
  - `time` (`s`): `min = 0.00048729693213256375`, `max = 1.999134150192089` (`0.0` discrepancy vs `train` split)
- **Target (`temperature_noisy`) — Z-Score Standardization** $(T - \mu_{\text{train}}) / \sigma_{\text{train}}$ (`ddof = 0`):
  - `mean = 350.7810357568277 K` (`0.0` discrepancy vs `train` split)
  - `std = 77.44885531524743 K` (`0.0` discrepancy vs `train` split)
- **Validation Clipping:** Disabled (`clip_validation: false`). Maximum deviation between `validation_processed.csv` and manual transformation using training parameters is `0.0` across all scaled columns.

---

## 5. Leakage Prevention Checks

| Leakage Check | Verification Result |
| ------------- | ------------------- |
| Input feature exclusion | `FEATURE_COLUMNS = ("x", "y", "time")` and `SCALED_FEATURE_COLUMNS = ("x_scaled", "y_scaled", "time_scaled")`; `ThermalDataPreprocessor` and `load_model_ready_data` explicitly reject `temperature`, `temperature_noisy`, `temperature_scaled`, or `split` as inputs. |
| Training-only scaler fitting | `ThermalDataPreprocessor.fit` asserts `(train_df["split"] == "train").all()`; metadata bounds/statistics match the `500` training rows with `0.0` discrepancy. |
| Validation & reference isolation | `validation` (`100` rows) is separated strictly via the existing `split` column and transformed read-only; `reference_solution.csv` (`51,005` rows) is never loaded by preprocessing or the data loader. |
| No validation clipping or refitting | `load_model_ready_data` loads `preprocessing_metadata.json` read-only and never modifies or refits scaling parameters. |

---

## 6. Model-Ready Shapes and Dtypes

Verified via `verify_model_ready_data("data/processed")` in [src/data_processing/data_loader.py](../src/data_processing/data_loader.py):

| Tensor / Array | Shape | Dtype | Feature / Target Order |
| -------------- | ----- | ----- | ---------------------- |
| `X_train` | `(500, 3)` | `float32` | `("x_scaled", "y_scaled", "time_scaled")` |
| `y_train` | `(500, 1)` | `float32` | `"temperature_scaled"` |
| `X_val` | `(100, 3)` | `float32` | `("x_scaled", "y_scaled", "time_scaled")` |
| `y_val` | `(100, 1)` | `float32` | `"temperature_scaled"` |

All arrays are contiguous `float32`, contain only finite values, and preserve the exact original CSV row order without shuffling. Optional PyTorch conversion (`has_torch() -> False`) remains decoupled until Day 4.

---

## 7. Inverse Transformation Accuracy

- **Observed Targets (`float32` model-ready arrays → Kelvin):**
  - Training max absolute error vs `temperature_noisy`: `9.1801e-06 K`
  - Validation max absolute error vs `temperature_noisy`: `8.6300e-06 K`
- **Arbitrary Normalized Predictions (`[-2.0, -0.5, 0.0, 1.0, 3.5]`):**
  - Inverse-transformed Kelvin values: `[195.8833, 312.0566, 350.7810, 428.2299, 621.8520] K`
  - Round-trip forward re-scaling max error: `2.2204e-16` (machine precision).

---

## 8. Reproducibility Results

- **Repeated Loader Verification:** Loading `data/processed` twice produces bitwise-identical `X_train`, `y_train`, `X_val`, `y_val`, and inverse-transformed Kelvin arrays (`identical_across_repeated_loads: true`, `inverse_transform_identical_across_loads: true`).
- **End-to-End Pipeline Re-execution:** Running `run_preprocessing_pipeline("data/synthetic/sensor_observations.csv", out_dir)` twice into isolated temporary directories produces byte-identical `train_processed.csv`, `validation_processed.csv`, and `preprocessing_metadata.json` matching the artifacts on disk (`data/processed/`), while SHA-256 hashes of all five `data/synthetic/*.csv` files remain unchanged.

---

## 9. Scientific Limitations

- **Synthetic Analytical Origin:** All observations and reference values are generated from the analytical 2D transient heat-conduction solution in [src/physics/heat_transfer.py](../src/physics/heat_transfer.py); this is a controlled numerical benchmark rather than real turbine sensor data.
- **Noisy Supervision vs. Clean Benchmark:** The baseline and PINN models learn from `500` sparse, noisy observations (`temperature_noisy`, $\sigma = 2\ \text{K}$), while final spatial/temporal accuracy will be evaluated against the noise-free analytical solution.
- **Strict Reference Isolation:** `data/synthetic/reference_solution.csv` (`51,005` rows) must remain strictly reserved for post-training evaluation and visualization—never for scaler fitting, hyperparameter tuning, or supervised training.

---

## 10. Final Readiness Conclusion

Every stage from the analytical heat model through synthetic dataset generation, exploratory validation, training-only preprocessing, metadata persistence, and model-ready `float32` loading is verified, reproducible, and free of data leakage. **AeroTwin's data pipeline is ready for Day 4 conventional neural-network baseline development.**
