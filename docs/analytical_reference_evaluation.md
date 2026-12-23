# AeroTwin Analytical Reference Evaluation & Error Analysis

> **Benchmark Scope Notice:** This evaluation compares the already-trained conventional `BaselineFNN` against `data/synthetic/reference_solution.csv` (`51,005` points), which is generated from the analytical 2D transient heat-conduction equation in [src/physics/heat_transfer.py](../src/physics/heat_transfer.py). **This is a synthetic benchmark rather than independent real-world experimental turbine data.** Furthermore, the `100`-sample validation set was previously used for best-epoch model selection (`best_epoch = 197`), so neither Phase 1 nor Phase 2 represents an independent real-world generalization test.

---

## 1. Why Analytical-Reference Evaluation Is Necessary

In Day 5 Phase 1 ([docs/baseline_evaluation.md](baseline_evaluation.md)), `BaselineFNN` was evaluated only against `100` sparse, noisy validation sensor observations (`temperature_noisy`). That check cannot reveal:

- How accurately the network interpolates across the full $101 \times 101$ spatial domain and early/late time snapshots.
- Whether predictions violate the fixed $300.0\ \text{K}$ Dirichlet boundary condition on the edges or fall below physical lower bounds (`< 300 K`) due to sensor noise fitting.
- Where spatial errors concentrate (e.g., steep gradients at $t = 0\ \text{s}$ vs. near-equilibrium cooling at $t = 2.0\ \text{s}$).

Phase 2 is strictly separate from Phase 1—the two sample sets are never combined into one metric.

---

## 2. Reference Dataset & Checkpoint Configuration

- **Checkpoint Evaluated:** `results/baseline/baseline_model.pt` (`load_baseline_checkpoint(..., device="cpu", use_best_weights=True)`), `best_epoch = 197`, `BaselineFNN` (`3 → 64 → 64 → 64 → 1`, `8,641` parameters).
- **Reference Dataset:** `data/synthetic/reference_solution.csv`
  - Shape: **`51,005 × 4`** (`x`, `y`, `time`, `temperature`)
  - Integrity: `0` missing values, `0` infinite values, `0` duplicate `(x, y, time)` coordinates
  - Spatial coverage: `101 × 101` grid over `[0.0, 0.01] m × [0.0, 0.01] m` (`10,201` points per snapshot)
  - Temporal snapshots: `0.0, 0.5, 1.0, 1.5, 2.0` s
  - Analytical temperature range: `[300.0, 800.0] K`

---

## 3. Input Normalization & Inverse Target Transformation

Implemented in [src/models/analytical_reference_evaluator.py](../src/models/analytical_reference_evaluator.py):

- **Input Normalization (Unclipped):** Applied training-fitted Min-Max bounds from `data/processed/preprocessing_metadata.json` to `(x, y, time)` without clipping or refitting. Because the reference grid includes exact domain boundaries (`0.0` and `0.01 m`, `0.0` and `2.0 s`) outside the random training sensor extrema, scaled inputs legitimately extend slightly beyond `[0, 1]`:
  - `x_scaled`: `[-0.005741, 1.003403]`
  - `y_scaled`: `[-0.000840, 1.000511]`
  - `time_scaled`: `[-0.000244, 1.000433]`
- **Batched Inference:** Forward passes run in batches of `4,096` (`float32`) under `model.eval()` and `torch.no_grad()`, preserving exact original row ordering.
- **Target Inverse Scaling:** Predictions in normalized space are transformed back to Kelvin via:
  $$\hat{T}_{\text{K}} = \hat{T}_{\text{scaled}} \cdot 77.448855 + 350.781036$$
- **Error Conventions:** $\text{signed\_error\_K} = \hat{T}_{\text{K}} - T_{\text{analytical, K}}$ (positive = overprediction) and $\text{absolute\_error\_K} = |\hat{T}_{\text{K}} - T_{\text{analytical, K}}|$.

---

## 4. Global Analytical-Reference Results (`51,005` Points)

| Metric | Kelvin Scale (Primary) | Normalized Space |
| ------ | ---------------------- | ---------------- |
| **MAE** | `4.392402 K` | `0.056714` |
| **RMSE** | `8.228117 K` | `0.106239` |
| **MSE** | `67.701911 K²` | `0.011287` |
| **$R^2$** | `0.993412` | `0.993412` |
| **Median \|Error\|** | `1.832715 K` | — |
| **Max \|Error\|** | `54.032177 K` | — |
| **Mean Signed Error (Bias)** | `+0.527182 K` | — |

- **Temperature Ranges:** Analytical `[300.0000, 800.0000] K` vs. Predicted `[277.4107, 763.3810] K`. Note that `BaselineFNN` underpredicts the `t = 0` peak (`763.38 K` vs `800.00 K`) and drops down to `277.41 K` below the physical `300 K` minimum.

---

## 5. Time-Wise Error Analysis

Evaluated separately across all `5` discovered snapshots (`10,201` points each):

| Time (`s`) | MAE (`K`) | RMSE (`K`) | MSE (`K²`) | $R^2$ | Max \|Error\| (`K`) | Mean Bias (`K`) | Analytical Mean (`K`) |
| ---------- | --------- | ---------- | ---------- | ----- | ------------------- | --------------- | --------------------- |
| `0.0` | `14.255765` | `17.647113` | `311.420612` | `0.985728` | `54.032177` | `+1.677357` | `498.616836` |
| `0.5` | `2.835728` | `3.615545` | `13.072163` | `0.995687` | `14.373983` | `-0.013725` | `374.026052` |
| `1.0` | `1.809272` | `2.406363` | `5.790585` | `0.986247` | `12.884561` | `+0.747233` | `327.590090` |
| `1.5` | `1.184149` | `1.459600` | `2.130431` | `0.963575` | `7.750743` | `+0.350184` | `310.283043` |
| `2.0` | `1.877094` | `2.468960` | `6.095764` | `0.249712` | `11.864698` | `-0.125139` | `303.832571` |

**Observed Time Trend:**
- Absolute Kelvin error (MAE/RMSE) is **largest at `t = 0.0 s`** (`MAE = 14.26 K`, `RMSE = 17.65 K`, `max = 54.03 K`), where temperature gradients and peak values (`800 K`) are highest and sparse training sensors poorly sample the `t = 0` boundary/core.
- Error drops sharply through `t = 0.5 s` (`RMSE = 3.62 K`) and `t = 1.0 s` (`RMSE = 2.41 K`) to a **minimum at `t = 1.5 s`** (`MAE = 1.18 K`, `RMSE = 1.46 K`), then **rises slightly again at `t = 2.0 s`** (`MAE = 1.88 K`, `RMSE = 2.47 K`) where the field is nearly flat (`[300.0, 309.65] K`) and `~2 K` training sensor noise causes predicted variations (`[288.14, 310.62] K`) to drop $R^2$ sharply to `0.2497`.

---

## 6. Spatial, Percentile & Boundary-vs-Interior Analysis

- **Absolute Error Percentiles (`51,005` points):**
  - `50th` (median): `1.832715 K`
  - `90th`: `11.950604 K`
  - `95th`: `19.601034 K`
  - `99th`: `35.767589 K`
  - `max`: `54.032177 K`
- **Maximum-Error Location:** `(x = 0.0 m, y = 0.0047 m, time = 0.0 s)` (`sample_index = 47`), on the left boundary at $t = 0\ \text{s}$, where `BaselineFNN` predicts `354.03 K` instead of the exact boundary temperature `300.00 K` (`signed_error = +54.03 K`).
- **Boundary vs. Interior (`boundary_tolerance = 1e-12 m`):**
  - **Boundary (`2,000` points):** `MAE = 8.407646 K`, `RMSE = 14.394342 K`, `max = 54.032177 K`, `mean_signed_error = +4.701479 K` (`R²` undefined because boundary analytical temperature is constant `300.0 K`).
  - **Interior (`49,005` points):** `MAE = 4.228531 K`, `RMSE = 7.874567 K`, `max = 48.157402 K`, `mean_signed_error = +0.356820 K`, `R² = 0.994110`.
  - **Key Finding:** Boundary error (`RMSE = 14.39 K`) is nearly **double** interior error (`RMSE = 7.87 K`), directly motivating Physics-Informed Neural Networks (PINNs) with explicit Dirichlet boundary loss and PDE residual enforcement.

---

## 7. Saved Artifacts & Execution

Saved under `results/baseline/evaluation/analytical_reference/` (ignored by Git via `.gitignore`):

- `reference_predictions.csv` (`51,005` rows)
- `timewise_error_metrics.csv` (`5` rows)
- `analytical_reference_metrics.json`

To re-run evaluation without retraining:

```powershell
.\.venv\Scripts\python.exe -m src.models.analytical_reference_evaluator
```
