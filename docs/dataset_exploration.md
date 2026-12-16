# AeroTwin Dataset Exploration and Scientific Validation

> **Benchmark Scope Notice:** The analytical reference grid (`reference_solution.csv`) and all sampled training/validation datasets (`sensor_observations.csv`, `collocation_points.csv`, `boundary_points.csv`, `initial_conditions.csv`) originate from the same analytical 2D transient heat-conduction equation in [src/physics/heat_transfer.py](../src/physics/heat_transfer.py). Consequently, this collection provides a **controlled synthetic benchmark** for comparing data-driven neural networks against Physics-Informed Neural Networks (PINNs), and does **not** constitute independent experimental validation on real turbine hardware.

---

## 1. Dataset Overview

All five synthetic CSV datasets and `dataset_config.json` in `data/synthetic/` were inspected read-only using [src/data_processing/dataset_validation.py](../src/data_processing/dataset_validation.py) (`random_seed = 42`, schema version `1.0.0`) under the physical configuration in [src/physics/config.py](../src/physics/config.py) ($L_x = L_y = 0.01\ \text{m}$, $\alpha = 10^{-5}\ \text{m}^2/\text{s}$, $T_b = 300.0\ \text{K}$, $\Delta T = 500.0\ \text{K}$, $t_{\max} = 2.0\ \text{s}$).

### Distinction Among the Five Dataset Roles

1. **Supervised Observations (`sensor_observations.csv`):** Sparse, noisy temperature measurements (`temperature_noisy`, $\epsilon \sim \mathcal{N}(0, 2^2)\ \text{K}$) paired with exact analytical values (`temperature`) and split into `train` (`500`) and `validation` (`100`). Used for supervised data loss and held-out generalization monitoring.
2. **Physics Collocation Points (`collocation_points.csv`):** Unlabeled strictly interior space-time coordinates $(x, y, t)$ where PyTorch automatic differentiation will later enforce the PDE residual $\partial \hat{T}/\partial t - \alpha(\partial^2 \hat{T}/\partial x^2 + \partial^2 \hat{T}/\partial y^2) = 0$.
3. **Boundary-Condition Samples (`boundary_points.csv`):** Coordinates along the four outer domain edges (`left`, `right`, `bottom`, `top`) paired with $T_b = 300.0\ \text{K}$ to enforce homogeneous Dirichlet boundary conditions in the PINN boundary loss.
4. **Initial-Condition Samples (`initial_conditions.csv`):** Spatial points strictly at $t = 0.0\ \text{s}$ paired with $T(x, y, 0)$ to enforce the starting thermal profile in the PINN initial-condition loss.
5. **Analytical Reference Data (`reference_solution.csv`):** A structured $101 \times 101$ spatial grid evaluated at 5 snapshots ($t \in \{0.0, 0.5, 1.0, 1.5, 2.0\}\ \text{s}$) exclusively for post-training evaluation and field error visualization.

---

## 2. Dataset Integrity Findings

Every dataset passed all structural, finiteness, uniqueness, and domain-bounds checks without removing or modifying any rows:

| Dataset | Rows × Cols | Columns & Types | Missing | Infinite | Duplicate Rows / Coords | Domain Checks |
| ------- | ----------- | --------------- | ------- | -------- | ----------------------- | ------------- |
| `sensor_observations.csv` | `600 × 6` | `x`, `y`, `time`, `temperature`, `temperature_noisy` (`float64`), `split` (`str`) | `0` | `0` | `0` / `0` | Passed |
| `collocation_points.csv` | `10,000 × 3` | `x`, `y`, `time` (`float64`) | `0` | `0` | `0` / `0` | Passed |
| `boundary_points.csv` | `1,000 × 5` | `x`, `y`, `time`, `temperature` (`float64`), `boundary` (`str`) | `0` | `0` | `0` / `0` | Passed |
| `initial_conditions.csv` | `1,000 × 4` | `x`, `y`, `time`, `temperature` (`float64`) | `0` | `0` | `0` / `0` | Passed |
| `reference_solution.csv` | `51,005 × 4` | `x`, `y`, `time`, `temperature` (`float64`) | `0` | `0` | `0` / `0` | Passed |

---

## 3. Sensor Distribution Findings

- **Split Counts:** Exactly `500` `train` observations and `100` `validation` observations (`600` total).
- **Analytical Agreement:** Maximum absolute difference between `temperature` and `analytical_temperature(x, y, time)` is `0.0 K`.
- **Temperature Range:**
  - Exact `temperature`: min `300.0282 K`, max `740.4460 K`, mean `354.4553 K`, std `82.6009 K`.
  - Noisy `temperature_noisy`: min `295.8138 K`, max `738.6261 K`, mean `354.5199 K`, std `82.4813 K`.
- **Domain Coverage Assessment:**
  - `train` (`n = 500`) spatial quadrants: `bottom_left = 106`, `bottom_right = 142`, `top_left = 131`, `top_right = 121`; time quartiles (`0.5 s` bins): `[117, 121, 142, 120]`.
  - `validation` (`n = 100`) spatial quadrants: `bottom_left = 27`, `bottom_right = 24`, `top_left = 33`, `top_right = 16`; time quartiles (`0.5 s` bins): `[38, 19, 25, 18]`.
  - **Observation:** While both splits span the full domain `[0, 0.01] m × [0, 0.01] m × [0, 2.0] s`, random i.i.d. sampling exhibits natural finite-sample variation—especially in the smaller `n = 100` validation split (`top_right` has `16` points vs `33` in `top_left`, and `[0, 0.5) s` has `38` points vs `18` in `[1.5, 2.0] s`). Thus random sampling gives broad, reasonable coverage without guaranteeing uniform bin counts.

---

## 4. Noise Analysis

The empirical sensor noise $\varepsilon = T_{\text{noisy}} - T_{\text{exact}}$ across all `600` sensor observations satisfies:

- **Mean:** `0.0646 K` (configured: `0.0 K`)
- **Sample Standard Deviation:** `2.0315 K` (configured: `2.0 K`)
- **Median / Min / Max:** `-0.0342 K` / `-7.5076 K` / `+5.9505 K`
- **Kolmogorov–Smirnov Goodness-of-Fit vs. $\mathcal{N}(0, 2^2)$:** `KS = 0.0360`, `p = 0.4098` (consistent with the configured Gaussian noise model; note that `temperature_noisy` can dip slightly below `300 K` near cool boundaries, e.g., `295.8138 K`, due to negative noise draws).

---

## 5. Collocation Coverage

- **Count & Interior Verification:** All `10,000` points lie strictly inside `(0, 0.01) m × (0, 0.01) m`, with minimum distance to any spatial boundary equal to `6.976e-8 m` (`x ∈ [5.12e-6, 0.00999993] m`, `y ∈ [2.70e-6, 0.00999679] m`), and span `time ∈ [0.00041, 1.99977] s`.
- **Coverage Uniformity:** Spatial quadrants contain `[2489, 2541, 2469, 2501]` points and 0.5 s time quartiles contain `[2535, 2452, 2524, 2489]` points—well balanced across space and time.
- **Role in PINN Training:** Because sparse sensor observations (`500` training points) underconstrain the 3D space-time field—especially at early times with steep spatial gradients—the `10,000` interior collocation points enable the PINN to evaluate and minimize the heat-equation PDE residual throughout the interior domain without needing labeled temperatures there.

---

## 6. Boundary Validation

- **Edge Representation:** Exactly `250` points on each of `left`, `right`, `bottom`, and `top` (`1,000` total), excluding corner overlaps.
- **Edge Coordinate Accuracy:** Maximum coordinate error from the labeled edge (`x=0`, `x=0.01`, `y=0`, `y=0.01`) is `0.0 m` on all four sides.
- **Target Verification:** `time ∈ [0.00692, 1.99387] s`, and maximum temperature deviation `|T - Tb|` across all `1,000` points is `5.684e-14 K` (machine precision).
- **Role in PINN Loss:** These samples enforce the Dirichlet constraint $\hat{T}(x, y, t) = 300.0\ \text{K}$ along $\partial\Omega \times [0, t_{\max}]$, preventing boundary drift when fitting noisy interior sensors.

---

## 7. Initial-Condition Validation

- **Temporal & Spatial Validity:** All `1,000` rows have `time == 0.0 s` and fall within `[0, 0.01] m × [0, 0.01] m`.
- **Analytical Agreement:** Maximum absolute error against `initial_temperature(x, y)` is `1.137e-13 K`.
- **Thermal Profile Structure:** `min = 300.0106 K`, `max = 799.2587 K`, `mean = 508.2409 K`. Points within `0.2 Lx` of the center `(5 mm, 5 mm)` average `751.0060 K`, while outer points at distance `≥ 0.4 Lx` average `379.5121 K`, confirming the intended hot-center / cool-edge profile.

---

## 8. Reference Temperature Evolution

The structured grid contains `51,005` rows (`101` unique `x` × `101` unique `y` = `10,201` nodes per snapshot across `5` times), with `0.0 K` deviation from `analytical_temperature`:

| Time (`s`) | Grid Points | Min `T` (`K`) | Max `T` (`K`) | Mean `T` (`K`) | Centre `T` (`K`) |
| ---------- | ----------- | ------------- | ------------- | -------------- | ---------------- |
| `0.0` | `10,201` | `300.0000` | `800.0000` | `498.6168` | `800.0000` |
| `0.5` | `10,201` | `300.0000` | `486.3539` | `374.0261` | `486.3539` |
| `1.0` | `10,201` | `300.0000` | `369.4556` | `327.5901` | `369.4556` |
| `1.5` | `10,201` | `300.0000` | `325.8866` | `310.2830` | `325.8866` |
| `2.0` | `10,201` | `300.0000` | `309.6482` | `303.8326` | `309.6482` |

**Physical Interpretation:** The centre temperature strictly decreases monotonically (`800.0 K → 309.6482 K`) as conductive heat flux moves thermal energy outward from the high-temperature core toward the `300 K` isothermal edges. Because the analytical mode decays exponentially at rate $\lambda \approx 1.9739\ \text{s}^{-1}$, cooling is fastest initially (`-313.65 K` in the first `0.5 s`) and slows asymptotically as interior gradients flatten toward thermal equilibrium (`300 K`).

---

## 9. Visualization Inventory (`results/eda/`)

Generated via [src/visualization/eda_plots.py](../src/visualization/eda_plots.py):

1. `results/eda/01_sensor_spatial_distribution.png` — Spatial `(x, y)` sensor locations colored by exact temperature (`300–800 K`).
2. `results/eda/02_sensor_train_vs_validation.png` — Spatial scatter and temporal density comparing `train` (`500`) and `validation` (`100`) splits.
3. `results/eda/03_sensor_exact_vs_noisy_temperature.png` — Exact vs noisy sensor parity scatter (`y = x`) and overlaid histograms.
4. `results/eda/04_measurement_noise_histogram.png` — Noise residual histogram overlaid with theoretical $\mathcal{N}(0, 2^2)$ PDF.
5. `results/eda/05_collocation_spatial_distribution.png` — 2D spatial scatter of all `10,000` strictly interior collocation points.
6. `results/eda/06_collocation_temporal_distribution.png` — Temporal histogram across `[0, 2.0] s` with uniform reference density.
7. `results/eda/07_boundary_point_distribution.png` — Distinctly marked `left`, `right`, `bottom`, and `top` edge point groups.
8. `results/eda/08_initial_condition_contour.png` — Initial-condition temperature contour at $t = 0.0\ \text{s}$.
9. `results/eda/09_analytical_reference_contours.png` — Five-panel contour evolution across `t = 0.0, 0.5, 1.0, 1.5, 2.0 s` on a shared `300–800 K` color scale.
10. `results/eda/10_center_temperature_vs_time.png` — Centre cooling curve with reference snapshot markers and `300 K` equilibrium line.

---

## 10. Potential Limitations

- **Controlled Synthetic Benchmark:** All data derives from one closed-form 2D heat-conduction eigenmode; generalization to multi-mode initial conditions, convective boundaries, or 3D turbine geometries is not tested by these datasets.
- **Noisy Sensors Slightly Below `Tb`:** Additive Gaussian noise ($\sigma = 2\ \text{K}$) near `300 K` boundaries produces noisy readings down to `295.81 K`; models must learn from physics/boundary constraints not to extrapolate non-physical sub-`Tb` predictions.
- **Small Validation Split Variance:** Because `validation` contains `100` random draws, certain space-time bins (e.g., `[1.5, 2.0] s` with `18` samples) are sparser than early times (`[0, 0.5) s` with `38` samples), reinforcing the need to evaluate final spatial fields on `reference_solution.csv` (`51,005` nodes).

---

## 11. Considerations and Readiness Assessment for Day 3 ML Training

The dataset collection is **clean, verified, and ready for Day 3 neural network and PINN development**. Before building the Day 3 PyTorch training pipeline, note the following design considerations (not yet implemented):

- **Input Features & Target Variable:** Inputs are `(x, y, time)` in SI units (`m`, `m`, `s`); target is `temperature` (`K`), trained on `temperature_noisy` for sensor observations.
- **Feature Scaling:** Because `x, y ∈ [0, 0.01] m` differ by over two orders of magnitude from `time ∈ [0, 2.0] s`, inputs should be rescaled (e.g., to `[0, 1]` or `[-1, 1]`) before entering neural network layers, while remembering to apply the **chain rule** when scaling spatial/temporal derivatives inside the PDE residual!
- **Target Normalization:** Rescaling temperature (e.g., $(T - T_b)/\Delta T$ or training-set z-score/min-max scaling) keeps initial network outputs and gradients well conditioned around $O(1)$ instead of `[300, 800]`.
- **Preventing Data Leakage:** Any empirical scaler parameters (mean, std, min, max) learned from sensor data must be fitted on the **training split (`500` rows) only**—never on `validation` or `reference_solution.csv`. Fixed physical domain bounds (`Lx`, `Ly`, `t_max`, `Tb`, `delta_T`) from `HeatTransferConfig` may also be used deterministically without data leakage.
- **Strict Split Isolation:** `validation` (`100` rows) is reserved exclusively for early stopping / hyperparameter checks, and `reference_solution.csv` (`51,005` rows) is reserved exclusively for post-training benchmarking.
- **Why PINNs Need Collocation, Boundary, and Initial Samples:** Sensor observations (`500` noisy training points) alone are sparse and concentrated at lower temperatures (`mean = 354.5 K`, `max = 740.4 K` vs true peak `800 K`), so a purely data-driven MLP can overfit noise or violate edge/initial physics. Combining supervised sensor loss $\mathcal{L}_{\text{data}}$ with PDE residual loss on `collocation_points.csv` ($\mathcal{L}_{\text{PDE}}$), boundary loss on `boundary_points.csv` ($\mathcal{L}_{\text{BC}}$), and initial loss on `initial_conditions.csv` ($\mathcal{L}_{\text{IC}}$) enforces physical consistency across the entire space-time domain.
