# AeroTwin Data Preprocessing and Feature Engineering

This document describes the preprocessing pipeline implemented in [src/data_processing/preprocessor.py](../src/data_processing/preprocessor.py) to prepare AeroTwin's synthetic thermal sensor data (`data/synthetic/sensor_observations.csv`) for the Day 4 PyTorch baseline neural network.

---

## 1. Why Normalization Is Necessary

In the raw dataset, input coordinates and physical targets span very different numerical scales:

- Spatial coordinates `x` and `y` lie in `[0, 0.01] m` ($O(10^{-3})$ to $O(10^{-2})$).
- Elapsed time `time` lies in `[0, 2.0] s` ($O(1)$), roughly $200\times$ larger than `x` and `y`.
- Target temperatures (`temperature_noisy`) lie roughly in `[295.8, 738.6] K` ($O(10^2)$).

Feeding unscaled inputs and targets directly into gradient-based neural networks causes ill-conditioned loss landscapes, imbalanced gradient magnitudes across input dimensions, and slow or unstable convergence. Normalization maps both inputs and targets onto well-conditioned $O(1)$ scales.

---

## 2. Why Input and Target Normalization Methods Differ

1. **Min-Max Normalization for Inputs (`x`, `y`, `time`):**
   $$x_{\text{scaled}} = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$
   Space and time are bounded physical coordinates sampled uniformly across a finite rectangular space-time domain. Min-Max normalization maps training inputs cleanly into `[0, 1]`, preserves relative geometry and uniform spacing, and keeps coordinate boundaries explicit.

2. **Z-Score Standardization for Temperature Target (`temperature_noisy`):**
   $$T_{\text{scaled}} = \frac{T - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
   The temperature distribution is right-skewed (most space-time points cool toward `300 K`, with a smaller high-temperature tail up to `~740 K`) and includes additive Gaussian measurement noise. Standardizing to zero mean and unit variance ($\mu = 0$, $\sigma = 1$ on training data, using `ddof=0`) centers the target around zero—matching standard neural network weight initialization and activation behavior—without forcing noisy or out-of-sample temperatures inside rigid `[0, 1]` bounds.

---

## 3. Why Only Training Data Is Used to Fit Parameters

All scaling bounds (`min`, `max`) and target statistics (`mean`, `std`) are fitted **exclusively on the `train` split (`500` rows)** and then applied unchanged to the `validation` split (`100` rows):

- **Preventing Data Leakage:** Including validation observations in parameter estimation leaks validation distribution information into model training and produces overly optimistic validation metrics.
- **No Validation Clipping:** Validation values are transformed with training statistics without silent clipping, preserving any values that naturally fall slightly outside training extrema.
- **Target Leakage Guard:** Exact analytical `temperature` is never included as an input feature (`FEATURE_COLUMNS = ("x", "y", "time")`) and is retained strictly for post-hoc evaluation and traceability.

---

## 4. Fitted Parameters (`data/processed/preprocessing_metadata.json`)

Fitted on the `500` training observations from `data/synthetic/sensor_observations.csv`:

- **Input Feature Bounds (Min-Max):**
  - `x` (`m`): `min = 5.688799e-05`, `max = 9.966281e-03`
  - `y` (`m`): `min = 8.385281e-06`, `max = 9.994894e-03`
  - `time` (`s`): `min = 4.872969e-04`, `max = 1.999134`
- **Target Statistics (`temperature_noisy`, `K`):**
  - `mean_train = 350.781036 K`
  - `std_train = 77.448855 K` (`ddof = 0`)

---

## 5. Before-and-After Example

First training observation from `data/synthetic/sensor_observations.csv` and its transformed row in `data/processed/train_processed.csv`:

- **Before (`sensor_observations.csv`, row 1):**
  - `x = 0.00916744 m`, `y = 0.00921316 m`, `time = 1.17883639 s`
  - `temperature_noisy = 304.251815 K`, `temperature = 303.087454 K`, `split = train`
- **After (`train_processed.csv`, row 1):**
  - `x_scaled = 0.919386`, `y_scaled = 0.921721`, `time_scaled = 0.589573`
  - `temperature_scaled = -0.600774`
  - Traceability columns preserved: `temperature_noisy = 304.251815 K`, `temperature = 303.087454 K`, `split = train`

---

## 6. How Inverse Transformation Works

Model predictions $\hat{T}_{\text{scaled}}$ are produced in normalized units and converted back to physical Kelvin using the saved training statistics:

$$\hat{T}_{\text{K}} = \hat{T}_{\text{scaled}} \cdot \sigma_{\text{train}} + \mu_{\text{train}}$$

Implemented via `ThermalDataPreprocessor.inverse_transform_target(...)`, which supports both scalar values and NumPy arrays and rejects `NaN` or infinite inputs.

---

## 7. Loading and Reusing Saved Metadata

To regenerate the processed files under `data/processed/`:

```powershell
.\.venv\Scripts\python.exe -m src.data_processing.preprocessor
```

To reload `preprocessing_metadata.json` for future Day 4 training or inference:

```python
from src.data_processing import ThermalDataPreprocessor

preprocessor = ThermalDataPreprocessor.load_metadata("data/processed/preprocessing_metadata.json")
x_scaled = preprocessor.transform_features(new_dataframe)
temp_kelvin = preprocessor.inverse_transform_target(scaled_predictions)
```

---

## 8. Consumption by the Day 4 Baseline Model

In Day 4, the conventional PyTorch MLP baseline will:

1. Load `data/processed/train_processed.csv` (`500` rows) and `data/processed/validation_processed.csv` (`100` rows).
2. Use `(x_scaled, y_scaled, time_scaled)` as the 3-dimensional model input tensor.
3. Train against `temperature_scaled` (computed from noisy observations `temperature_noisy`).
4. Inverse-transform predictions via `ThermalDataPreprocessor.load_metadata("data/processed/preprocessing_metadata.json")` to compute physical error metrics (RMSE, MAE in Kelvin) against `temperature_noisy` and the noise-free analytical reference `temperature`.
