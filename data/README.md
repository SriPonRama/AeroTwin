# Dataset Documentation

This directory stores datasets used throughout AeroTwin development.

## Directory Structure

- `raw/`: Original, unmodified experimental or external reference datasets.
- `processed/`: Cleaned, normalized, and transformed datasets ready for modeling.
- `synthetic/`: Mathematically generated datasets derived from the analytical 2D transient heat-conduction model in [src/physics/heat_transfer.py](../src/physics/heat_transfer.py).

## Units and Coordinate Conventions

All datasets follow SI units:

- **Spatial Coordinates (`x`, `y`):** metres (`m`), within `[0, 0.01]`
- **Time (`time`):** seconds (`s`), within `[0, 2.0]`
- **Temperature (`temperature`, `temperature_noisy`):** Kelvin (`K`)

---

## Synthetic Dataset Catalog (`data/synthetic/`)

> **Important Scope Notice:** All synthetic datasets below are generated directly from the analytical 2D heat-conduction reference equation—the same analytical model used for ground-truth benchmarking. They provide a **controlled numerical demonstration** for comparing data-driven neural networks against Physics-Informed Neural Networks (PINNs), and are **not** independent experimental turbine-blade measurements.

All files are generated reproducibly with `random_seed = 42` (`numpy.random.SeedSequence`).

### 1. Sensor Observations — `sensor_observations.csv` (`600` rows)
- **Purpose:** Simulates sparse, noisy temperature sensor measurements for supervised training and validation.
- **Columns:**
  - `x` (`m`): Uniformly sampled x-coordinate in `[0, 0.01]`
  - `y` (`m`): Uniformly sampled y-coordinate in `[0, 0.01]`
  - `time` (`s`): Uniformly sampled time in `[0, 2.0]`
  - `temperature` (`K`): Exact analytical temperature (preserved noise-free)
  - `temperature_noisy` (`K`): `temperature + epsilon`, where `epsilon ~ Normal(0, 2²)` K (`mean = 0 K`, `std = 2 K`)
  - `split`: Deterministic random permutation assigning `500` rows to `train` and `100` rows to `validation`
- **Future PINN Usage:** `train` rows (`temperature_noisy`) drive the supervised data-loss term; `validation` rows monitor generalization error during training.

### 2. Physics Collocation Points — `collocation_points.csv` (`10,000` rows)
- **Purpose:** Unlabeled interior space-time coordinates where the governing heat equation must hold.
- **Columns:** `x` (`m`), `y` (`m`), `time` (`s`), sampled uniformly strictly inside the spatial boundaries (`0 < x < Lx`, `0 < y < Ly`) and across `[0, 2.0]`.
- **Future PINN Usage:** Passed through PyTorch automatic differentiation to compute the PDE residual loss $\partial \hat{T}/\partial t - \alpha(\partial^2 \hat{T}/\partial x^2 + \partial^2 \hat{T}/\partial y^2)$.

### 3. Boundary-Condition Points — `boundary_points.csv` (`1,000` rows)
- **Purpose:** Enforces homogeneous Dirichlet boundary conditions along all four edges (`250` points per edge, avoiding corner overlap).
- **Columns:** `x` (`m`), `y` (`m`), `time` (`s`), `temperature` (`K`, equals `Tb = 300.0 K`), `boundary` (`left`, `right`, `bottom`, or `top`).
- **Future PINN Usage:** Drives the boundary-condition residual loss $\mathcal{L}_{\text{BC}}$.

### 4. Initial-Condition Points — `initial_conditions.csv` (`1,000` rows)
- **Purpose:** Enforces the initial spatial temperature distribution at $t = 0\ \text{s}$.
- **Columns:** `x` (`m`), `y` (`m`), `time` (`s`, always `0.0`), `temperature` (`K`, exact initial distribution).
- **Future PINN Usage:** Drives the initial-condition residual loss $\mathcal{L}_{\text{IC}}$.

### 5. Analytical Reference Data — `reference_solution.csv` (`51,005` rows)
- **Purpose:** Structured high-resolution ground-truth grid (`101 × 101` spatial grid across `5` snapshots: `0.0, 0.5, 1.0, 1.5, 2.0` s).
- **Columns:** `x` (`m`), `y` (`m`), `time` (`s`), `temperature` (`K`).
- **Future PINN Usage:** Used exclusively for post-training evaluation (field error metrics and visualization), never during training.

### 6. Metadata — `dataset_config.json`
- Stores dataset version, random seed (`42`), centralized physical parameters from `src/physics/config.py`, noise distribution (`Normal(0, 2²)`), row counts, split sizes, column descriptions, and origin notice.

---

## Regenerating the Synthetic Datasets

Run the generator entry point from the repository root using the virtual environment:

```powershell
.\.venv\Scripts\python.exe -m src.data_processing.synthetic_generator
```

To regenerate the diagnostic reference snapshot visualization (`results/analytical_temperature_snapshots.png`):

```powershell
.\.venv\Scripts\python.exe -m src.visualization.thermal_diagnostics
```

## Data Management Rules

- Preserve original raw datasets untouched in `data/raw/`.
- Keep synthetic and experimental datasets clearly separated.
- Document dataset sources, units, and feature descriptions before use.
- Respect dataset licenses and usage restrictions.
- Avoid committing generated CSVs or large binaries to GitHub (enforced via `.gitignore`).
