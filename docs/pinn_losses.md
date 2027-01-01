# AeroTwin — Physics-Informed Loss Components

> **Phase Scope Notice:** This document describes the modular loss functions implemented in [src/models/pinn_losses.py](../src/models/pinn_losses.py) connecting `PINNModel`, `compute_temperature_derivatives`, and `compute_heat_equation_residual`. **No optimizer, training loop, or PINN model training is implemented in Day 8 Phase 2.**

---

## 1. Loss Component Formulations & Physical Units

`PINNModel` accepts physical coordinates $(x\ [\text{m}],\ y\ [\text{m}],\ t\ [\text{s}])$ and outputs physical temperature $\hat{T}\ [\text{K}]$ directly. Every loss operates strictly in physical SI units without mixing normalized baseline targets:

### A. PDE Residual Loss (`compute_pde_loss`)

$$\mathcal{L}_{\text{PDE}} = \frac{1}{N_f} \sum_{i=1}^{N_f} \left[ \frac{\partial \hat{T}}{\partial t}(x_i, y_i, t_i) - \alpha \left( \frac{\partial^2 \hat{T}}{\partial x^2} + \frac{\partial^2 \hat{T}}{\partial y^2} \right) \right]^2 \qquad \left[\text{K}^2/\text{s}^2\right]$$

- **Data Source:** Interior collocation points (`data/synthetic/collocation_points.csv`, `10,000` points).
- **Physics Connection:** Reuses `compute_temperature_derivatives(..., create_graph=True)` and `compute_heat_equation_residual(..., alpha=1e-5)` so higher-order derivatives remain differentiable with respect to PINN weights.

### B. Initial Condition Loss (`compute_initial_condition_loss`)

$$\mathcal{L}_{\text{IC}} = \frac{1}{N_i} \sum_{i=1}^{N_i} \left( \hat{T}(x_i, y_i, 0) - T_{\text{initial}}(x_i, y_i) \right)^2 \qquad \left[\text{K}^2\right]$$

- **Data Source:** Initial-condition coordinates (`data/synthetic/initial_conditions.csv`, `1,000` points at $t = 0\ \text{s}$).
- **Physics Connection:** Evaluates the exact target $T_{\text{initial}}(x_i, y_i)$ using `initial_temperature()` from `src/physics/heat_transfer.py` rather than `reference_solution.csv`.

### C. Boundary Condition Loss (`compute_boundary_condition_loss`)

$$\mathcal{L}_{\text{BC}} = \frac{1}{N_b} \sum_{i=1}^{N_b} \left( \hat{T}(x_i, y_i, t_i) - T_b \right)^2 \qquad \left[\text{K}^2\right]$$

- **Data Source:** Boundary coordinates across all four domain edges (`data/synthetic/boundary_points.csv`, `1,000` points: `250` each on `left`, `right`, `bottom`, `top`).
- **Physics Connection:** Enforces homogeneous Dirichlet boundary temperature $T_b = 300.0\ \text{K}$ (`boundary_temperature()`).

### D. Sensor Data Loss (`compute_sensor_data_loss`)

$$\mathcal{L}_{\text{data}} = \frac{1}{N_d} \sum_{i=1}^{N_d} \left( \hat{T}(x_i, y_i, t_i) - T_{\text{observed}, i} \right)^2 \qquad \left[\text{K}^2\right]$$

- **Data Source:** Training split of `data/synthetic/sensor_observations.csv` (`500` points loaded via `load_pinn_sensor_training_tensors`), using **`temperature_noisy`** ($\varepsilon \sim \mathcal{N}(0, 2^2)\ \text{K}$).
- **Why `temperature_noisy` Is Used Instead of Exact `temperature`:** Real engineering sensors contain measurement noise, and the exact analytical field (`temperature` / `reference_solution.csv`) is reserved strictly as held-out evaluation ground truth to avoid supervision leakage and enable fair comparison with `BaselineFNN`.

### E. Weighted Total Loss (`compute_total_pinn_loss`)

$$\mathcal{L}_{\text{total}} = w_f \mathcal{L}_{\text{PDE}} + w_i \mathcal{L}_{\text{IC}} + w_b \mathcal{L}_{\text{BC}} + w_d \mathcal{L}_{\text{data}}$$

---

## 2. Scale Disparity, Configurable Weights & Graph Preservation

- **Why Weights Matter (`PINNLossWeights`):** Notice that $\mathcal{L}_{\text{PDE}}$ has units $\text{K}^2/\text{s}^2$ (where $R$ can reach $O(10^2)\ \text{K/s}$, so $\mathcal{L}_{\text{PDE}}$ can reach $O(10^4)\ \text{K}^2/\text{s}^2$ or larger), whereas $\mathcal{L}_{\text{IC}}, \mathcal{L}_{\text{BC}}, \mathcal{L}_{\text{data}}$ have units $\text{K}^2$ (typically $O(10^4\text{--}10^5)$ initially before cooling to $O(1\text{--}10^2)$). Consequently, equal weights $(1, 1, 1, 1)$ may not be optimal during training and will be tuned experimentally in Day 9.
- **Computational Graph Preservation:** None of the loss functions detach predictions or convert model outputs to NumPy. Calling `breakdown.total_loss.backward()` backpropagates finite gradients through every individual term—including second-order spatial derivatives in $\mathcal{L}_{\text{PDE}}$—directly to `PINNModel` parameters.
- **Day 9 Integration:** In Day 9, the PINN training loop will feed batches from the four physical datasets into `compute_total_pinn_loss`, step an optimizer on `breakdown.total_loss`, log `breakdown.as_float_dict()` per epoch, and compare trained PINN predictions on `reference_solution.csv` against Day 5 `BaselineFNN`.
