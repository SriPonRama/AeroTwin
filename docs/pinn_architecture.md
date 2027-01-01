# AeroTwin — PINN Architecture Design

> **Phase Scope Notice:** This document specifies the Physics-Informed Neural Network (PINN) architecture implemented in [src/models/pinn_model.py](../src/models/pinn_model.py). **No PINN loss functions, PDE residual penalties, training loops, or trained PINN checkpoints are implemented in Day 8 Phase 1.**

---

## 1. What Is a Physics-Informed Neural Network (PINN)?

A Physics-Informed Neural Network (PINN) is a neural network $T_\theta(x, y, t)$ trained not only to match observed sensor data, but also to satisfy governing partial differential equations (PDEs), boundary conditions, and initial conditions directly via automatic differentiation. Because derivatives of the network output with respect to its space-time inputs are evaluated analytically on the computation graph, the network acts as a continuous, mesh-free thermal field approximator.

---

## 2. Why AeroTwin Uses a Separate `PINNModel` Instead of Modifying `BaselineFNN`

Preserving [BaselineFNN](../src/models/baseline_model.py) untouched is essential for a controlled scientific comparison:

- **Fair Benchmark Isolation:** `BaselineFNN` represents the conventional data-driven baseline (`ReLU`, trained on normalized `(x_scaled, y_scaled, time_scaled) → temperature_scaled`). Modifying it would invalidate Day 4–5 baseline metrics and checkpoints.
- **Physical vs. Normalized Coordinate Contracts:** `BaselineFNN` expects `[0, 1]`-scaled coordinates and outputs z-score temperature, whereas `PINNModel` accepts **physical coordinates** `(x [m], y [m], t [s])` and outputs **physical temperature** `T [K]` directly so AeroTwin's Autograd derivative engine (`compute_temperature_derivatives`) and physical PDE residual (`compute_heat_equation_residual`) apply without hidden scaling factors.
- **Activation Function Requirement:** `BaselineFNN` uses `ReLU`, whereas `PINNModel` requires a smooth infinitely differentiable activation (`tanh`).

---

## 3. Architecture, Layer Dimensions, and Parameter Count

Implemented via `PINNModelConfig` and `PINNModel(nn.Module)` in [src/models/pinn_model.py](../src/models/pinn_model.py). Default layout: **`3 → 64 → 64 → 64 → 1`**.

| Layer | Module | Input Features | Output Features | Activation | Trainable Parameters |
| ----- | ------ | -------------- | --------------- | ---------- | -------------------- |
| Input → Hidden 1 | `nn.Linear` | `3` | `64` | `nn.Tanh()` | `3 × 64 + 64 = 256` |
| Hidden 1 → Hidden 2 | `nn.Linear` | `64` | `64` | `nn.Tanh()` | `64 × 64 + 64 = 4,160` |
| Hidden 2 → Hidden 3 | `nn.Linear` | `64` | `64` | `nn.Tanh()` | `64 × 64 + 64 = 4,160` |
| Hidden 3 → Output | `nn.Linear` | `64` | `1` | None (Linear) | `64 × 1 + 1 = 65` |
| **Total** | — | — | — | — | **`8,641`** |

Having the exact same `8,641` parameter capacity as `BaselineFNN` ensures that upcoming Day 8+ comparisons isolate the impact of **smooth activations + physics-informed constraints**, rather than parameter count.

---

## 4. Why `tanh` Is Selected Instead of `ReLU`

AeroTwin's governing heat equation requires computing second-order spatial derivatives $T_{xx} = \partial^2 T/\partial x^2$ and $T_{yy} = \partial^2 T/\partial y^2$:

- **`ReLU(z) = max(0, z)`** is piecewise linear: its first derivative is piecewise constant (step function) and its second derivative is **identically zero almost everywhere** ($\text{ReLU}''(z) = 0$). A `ReLU` network cannot meaningfully represent curvature $\nabla^2 T$ inside the PDE residual.
- **`tanh(z)`** is $C^\infty$ smooth everywhere with non-vanishing first, second, and higher-order derivatives, allowing `torch.autograd.grad` to evaluate continuous spatial curvatures $T_{xx}$ and $T_{yy}$ and propagate gradients back to all network weights.

---

## 5. Physical Input & Output Units and Shapes

- **Input `coords`:** Floating-point tensor (`float32` or `float64`) of shape `(batch_size, 3)` ordered strictly as:
  - Column `0`: $x$ in metres ($\text{m}$), $0 \le x \le 0.01\ \text{m}$
  - Column `1`: $y$ in metres ($\text{m}$), $0 \le y \le 0.01\ \text{m}$
  - Column `2`: $t$ in seconds ($\text{s}$), $0 \le t \le 2.0\ \text{s}$
- **Output `T`:** Floating-point tensor of shape `(batch_size, 1)` representing temperature in **Kelvin ($\text{K}$)**.
- **Unconstrained Linear Output:** No output activation is applied so predicted temperatures can span `[300, 800] K` cleanly without artificial squashing.

---

## 6. Autograd Compatibility & Connection to Future PINN Losses

`PINNModel` integrates directly with AeroTwin's existing physics modules:

1. **Autograd Derivatives ([src/physics/autograd_derivatives.py](../src/physics/autograd_derivatives.py)):**
   `compute_temperature_derivatives(pinn_model, coords, create_graph=True)` produces `(N, 1)` tensors for $T, T_x, T_y, T_t, T_{xx}, T_{yy}$ in physical units ($\text{K}, \text{K/m}, \text{K/s}, \text{K/m}^2$), verified on CPU for both `float32` and `float64`.
2. **PDE Residual ([src/physics/pde_residual.py](../src/physics/pde_residual.py)):**
   `compute_heat_equation_residual(derivatives, alpha=1e-5)` evaluates $R = T_t - \alpha(T_{xx} + T_{yy})$ in $\text{K/s}$ while keeping the computation graph intact.
3. **Future Training Objective (Deferred to Later Phases):**
   In upcoming phases, `PINNModel` will be trained using composite losses built from:
   - $\mathcal{L}_{\text{PDE}}$ on `data/synthetic/collocation_points.csv` (`10,000` interior points),
   - $\mathcal{L}_{\text{BC}}$ on `data/synthetic/boundary_points.csv` (`1,000` edge points at $300\ \text{K}$),
   - $\mathcal{L}_{\text{IC}}$ on `data/synthetic/initial_conditions.csv` (`1,000` points at $t = 0\ \text{s}$), and
   - $\mathcal{L}_{\text{data}}$ on `data/synthetic/sensor_observations.csv` (`500` training sensors).

**Current Status:** Architecture implemented and Autograd-verified; **no PINN training or loss functions have been implemented yet.**
