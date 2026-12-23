# AeroTwin Baseline Prediction and Validation Evaluation

> **Evaluation Scope Notice:** All metrics reported here evaluate the trained `BaselineFNN` against the **noisy validation sensor targets** (`temperature_noisy` / `temperature_scaled`) from `data/processed/validation_processed.csv`. Because the validation split (`100` samples) was used to select the best-epoch checkpoint during training (`best_epoch = 197`), **these metrics are validation-set results, not an independent test-set evaluation**, and do **not** measure full-domain error against the analytical reference grid (`data/synthetic/reference_solution.csv`).

---

## 1. Evaluation Objective

Evaluate the already-trained conventional Feedforward Neural Network (`BaselineFNN`) without retraining, fine-tuning, modifying model weights, or refitting normalization parameters. Predictions are generated in normalized target space and inverse-transformed to physical Kelvin units for regression analysis.

---

## 2. Checkpoint and Validation Dataset

- **Checkpoint Evaluated:** `results/baseline/baseline_model.pt` ([src/models/baseline_trainer.py](../src/models/baseline_trainer.py))
  - Loaded via `load_baseline_checkpoint(..., device="cpu", use_best_weights=True)`
  - Architecture: `BaselineFNN` (`3 → 64 → 64 → 64 → 1`, `8,641` trainable parameters)
  - Best validation checkpoint epoch: **`197`** (verified normalized validation MSE matches recorded `best_val_loss = 0.0044242447`)
- **Validation Dataset:** Loaded via `load_model_ready_data("data/processed")` ([src/data_processing/data_loader.py](../src/data_processing/data_loader.py))
  - `X_val`: `(100, 3)` `float32` (`x_scaled`, `y_scaled`, `time_scaled`)
  - `y_val`: `(100, 1)` `float32` (`temperature_scaled`)
  - Training samples (`500`) and exact analytical temperatures are strictly excluded from metric computation.

---

## 3. Prediction Process & Inverse Scaling Method

Implemented in [src/models/baseline_evaluator.py](../src/models/baseline_evaluator.py) (`evaluate_baseline_model`):

1. Set the loaded model to evaluation mode (`model.eval()`) and compute predictions inside `with torch.no_grad():` on CPU.
2. Verify output shape `(100, 1)` and finiteness while preserving the exact sample order (`sample_index = 0..99`).
3. Inverse-transform **both** `y_val` and model predictions back to Kelvin using the training-fitted z-score parameters saved in `data/processed/preprocessing_metadata.json`:
   $$T_{\text{K}} = T_{\text{scaled}} \cdot \sigma_{\text{train}} + \mu_{\text{train}}$$
   where $\mu_{\text{train}} = 350.781036\ \text{K}$ and $\sigma_{\text{train}} = 77.448855\ \text{K}$ (`ddof = 0`).

---

## 4. Metric Definitions & Observed Validation Results

For $N = 100$ validation samples:

- $\text{MSE} = \frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2$
- $\text{RMSE} = \sqrt{\text{MSE}}$
- $\text{MAE} = \frac{1}{N}\sum_{i=1}^{N}|y_i - \hat{y}_i|$
- $R^2 = 1 - \frac{\sum_{i=1}^{N}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{N}(y_i - \bar{y})^2}$ (handled safely as undefined when target variance is zero)

| Metric | Normalized Target Space (`temperature_scaled`) | Physical Temperature Scale (`Kelvin`) |
| ------ | -------------------------------------------- | ------------------------------------- |
| **MSE** | `0.004424` | `26.538058 K²` |
| **RMSE** | `0.066515` | `5.151510 K` |
| **MAE** | `0.043964` | `3.404951 K` |
| **$R^2$** | `0.997433` (`defined`) | `0.997433` (`defined`) |

Additional Kelvin absolute-error summary across the `100` validation samples:
- **Min |error|:** `0.079634 K`
- **Median |error|:** `2.390960 K`
- **Mean |error|:** `3.404951 K`
- **Max |error|:** `23.494190 K`

Note that because both `y_true` and `y_pred` undergo the identical affine transformation $z \mapsto \sigma_{\text{train}} z + \mu_{\text{train}}$, $R^2$ is scale-invariant (`0.997433`), while $\text{RMSE}_{\text{K}} = \sigma_{\text{train}} \cdot \text{RMSE}_{\text{norm}}$ and $\text{MAE}_{\text{K}} = \sigma_{\text{train}} \cdot \text{MAE}_{\text{norm}}$.

---

## 5. Saved Evaluation Artifacts

Generated under `results/baseline/evaluation/` (excluded from Git via `.gitignore`):

- `results/baseline/evaluation/validation_predictions.csv` (`100` rows, columns: `sample_index`, `x`, `y`, `time`, `y_true_scaled`, `y_pred_scaled`, `actual_temperature_K`, `predicted_temperature_K`, `abs_error_K`)
- `results/baseline/evaluation/validation_metrics.json` (normalized and Kelvin metrics, scaler stats, checkpoint metadata, and evaluation scope notice)

To re-run evaluation without retraining:

```powershell
.\.venv\Scripts\python.exe -m src.models.baseline_evaluator
```

---

## 6. Limitations

- **Validation-Set Selection Bias:** Checkpoint weights at epoch `197` were selected by minimizing validation MSE, so validation metrics may be slightly optimistic compared to an unseen test set.
- **Noisy Sensor Floor:** Validation targets include $\mathcal{N}(0, 2^2)\ \text{K}$ sensor noise (`std = 2 K`), meaning even an ideal noise-free predictor would exhibit non-zero RMSE against `temperature_noisy`.
- **No Full-Domain or Physics Evaluation Yet:** Maximum error (`23.49 K`) occurs at isolated sparse locations; boundary compliance ($T = 300\ \text{K}$) and full-field accuracy against `reference_solution.csv` (`51,005` nodes) will be evaluated in subsequent phases.
