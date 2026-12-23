# AeroTwin Conventional Baseline Training Pipeline

This document describes the reproducible supervised training pipeline implemented in [src/models/baseline_trainer.py](../src/models/baseline_trainer.py) for AeroTwin's conventional Feedforward Neural Network (`BaselineFNN`).

---

## 1. Training Objective

The baseline model learns the purely data-driven mapping:

$$(\text{x\_scaled},\ \text{y\_scaled},\ \text{time\_scaled}) \longrightarrow \text{temperature\_scaled}$$

by minimizing Mean Squared Error (MSE) on noisy synthetic sensor observations. This pipeline contains **no** PDE residuals, **no** automatic differentiation of physical coordinates, and **no** boundary- or initial-condition physics constraints.

---

## 2. Dataset, Feature, and Target Selection

Training loads pre-scaled `float32` splits read-only via `load_model_ready_data("data/processed")` ([src/data_processing/data_loader.py](../src/data_processing/data_loader.py)):

- **Input Features:** `("x_scaled", "y_scaled", "time_scaled")`
  - Training: `X_train` shape `(500, 3)`
  - Validation: `X_val` shape `(100, 3)`
- **Training Target:** `"temperature_scaled"` (z-score standardized `temperature_noisy` using training-only parameters)
  - Training: `y_train` shape `(500, 1)`
  - Validation: `y_val` shape `(100, 1)`
- **Leakage Guards:** Scalers are never refitted, exact analytical `temperature` is never used as an input or training target, and `reference_solution.csv` remains strictly untouched for post-training evaluation.

---

## 3. Model Architecture Reference

Uses `BaselineFNN` ([src/models/baseline_model.py](../src/models/baseline_model.py), documented in [docs/baseline_model_architecture.md](baseline_model_architecture.md)):

- Default layout: `3 → 64 → 64 → 64 → 1` (`8,641` trainable parameters)
- Hidden activations: `nn.ReLU()`
- Output layer: linear (`nn.Linear(64, 1)`)

---

## 4. Loss Function, Optimizer, and Default Hyperparameters

Configured via `BaselineTrainingConfig`:

| Parameter | Default Value | Description |
| --------- | ------------- | ----------- |
| `loss_function` | `nn.MSELoss(reduction="mean")` | Mean Squared Error on `temperature_scaled` |
| `optimizer` | `torch.optim.Adam` | First-order adaptive gradient optimizer |
| `learning_rate` | `0.001` | Adam step size |
| `epochs` | `200` | Fixed number of training epochs |
| `batch_size` | `64` | Mini-batch size for training and validation |
| `random_seed` | `42` | Deterministic seed for Python, NumPy, PyTorch, and DataLoader |
| `device` | `None` (auto-select) | Selects `"cuda"` if available, otherwise `"cpu"` |

---

## 5. Training vs. Validation Procedure

- **Training Phase (`model.train()`):** Iterates over mini-batches from `train_dataset` with `shuffle=True` (using a seeded `torch.Generator`), computes forward predictions, evaluates MSE loss, backpropagates gradients, and steps Adam. Epoch training loss measures fit on the `500` noisy training samples.
- **Validation Phase (`model.eval()` + `torch.no_grad()`):** Iterates over `val_dataset` with `shuffle=False` and no gradient tracking, recording sample-weighted average MSE across the `100` held-out noisy validation observations.
- **Distinction Between Training Loss and Validation Loss:** Training loss reflects how closely the network fits the training observations (including their $\sigma = 2\ \text{K}$ measurement noise), whereas validation loss measures generalization to unseen sensor locations and times. Lower training loss alone does not imply physical accuracy or full-domain convergence.

---

## 6. Reproducibility Measures

- Seeds `random`, `numpy.random`, `torch.manual_seed`, and `torch.cuda.manual_seed_all` (when CUDA is available) via `set_reproducibility_seed(seed)`.
- Uses a dedicated `torch.Generator().manual_seed(seed)` for deterministic training batch shuffling.
- Exact reproducibility holds for the same seed on the same device and PyTorch build; bitwise identity is not guaranteed across different hardware architectures or PyTorch releases.

---

## 7. Checkpoint and History Locations

Artifacts are saved under `results/baseline/` (excluded from Git via `.gitignore`):

- `results/baseline/baseline_model.pt` — PyTorch checkpoint containing `model_state_dict` (final epoch), `best_model_state_dict` (epoch with lowest `val_loss`), `model_config`, `training_config`, `data_columns`, and `metrics`. Can be reconstructed later via `load_baseline_checkpoint(...)`.
- `results/baseline/training_history.csv` — Epoch-by-epoch table (`epoch`, `train_loss`, `val_loss`).
- `results/baseline/training_history.json` — Complete run metadata, summary metrics, and full epoch history.

---

## 8. How to Execute Training

Run the baseline trainer from the repository root using the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m src.models.baseline_trainer
```

---

## 9. Limitations of the Conventional Baseline

- **No Physical Constraints:** Nothing prevents the network from violating boundary conditions ($T = 300\ \text{K}$ on edges) or the 2D heat-conduction equation in regions sparse in sensor coverage.
- **Noise Sensitivity:** Because training optimizes MSE against noisy targets ($\sigma = 2\ \text{K}$) over only `500` samples, overly flexible capacity risks fitting sensor noise rather than smooth heat diffusion.
- **No Analytical Reference Feedback:** Validation loss only evaluates MSE on `100` noisy validation points; full-field Kelvin error against `reference_solution.csv` is deferred to the dedicated evaluation phase.
