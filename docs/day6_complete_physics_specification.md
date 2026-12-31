# AeroTwin — Day 6 Complete Physics Specification & Verification

> **Benchmark Scope Notice:** This specification consolidates the mathematical initial-boundary-value problem (IBVP) implemented in [src/physics/config.py](../src/physics/config.py) and [src/physics/heat_transfer.py](../src/physics/heat_transfer.py). It defines a **controlled scientific benchmark** for 2D transient conductive heat transfer and is **not** a full turbine-blade CFD simulation, Navier–Stokes solver, or coupled thermo-mechanical stress model.

---

## 1. Introduction and Purpose

AeroTwin investigates how Physics-Informed Neural Networks (PINNs) improve temperature-field reconstruction and generalization under sparse, noisy sensor measurements compared with a conventional data-driven neural network (`BaselineFNN`).

This document consolidates Day 6 Phase 1 ([docs/day6_governing_heat_equation.md](day6_governing_heat_equation.md)) and Phase 2 ([docs/day6_initial_and_boundary_conditions.md](day6_initial_and_boundary_conditions.md)) into a single canonical physics reference for the Day 7 PINN implementation.

---

## 2. Spatial and Temporal Domain

The problem is defined over a two-dimensional square spatial plate $\Omega$ and finite time interval $\mathcal{T}$:

$$\Omega = \{(x, y) \in \mathbb{R}^2 : 0 \le x \le L_x,\ 0 \le y \le L_y\}, \qquad \mathcal{T} = \{t \in \mathbb{R} : 0 \le t \le t_{\max}\}$$

With the configured domain extents ($L_x = L_y = 0.01\ \text{m}$, $t_{\max} = 2.0\ \text{s}$):

$$0 \le x \le 0.01\ \text{m}, \qquad 0 \le y \le 0.01\ \text{m}, \qquad 0 \le t \le 2.0\ \text{s}$$

The spatial boundary is $\partial \Omega = \Gamma_{\text{left}} \cup \Gamma_{\text{right}} \cup \Gamma_{\text{bottom}} \cup \Gamma_{\text{top}}$.

---

## 3. Governing Partial Differential Equation

Inside the open space-time interior $(x, y) \in (0, L_x) \times (0, L_y)$ for $t \in (0, t_{\max}]$, temperature $T(x, y, t)$ satisfies the 2D transient heat-conduction equation without internal heat generation:

$$\frac{\partial T}{\partial t} = \alpha \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} \right)$$

Both sides carry SI units of $\text{K/s}$ ($\left[\partial T/\partial t\right] = \text{K/s}$ and $\left[\alpha \nabla^2 T\right] = (\text{m}^2/\text{s})(\text{K/m}^2) = \text{K/s}$).

---

## 4. Initial Condition

At $t = 0\ \text{s}$, the temperature field across $\Omega$ is prescribed as:

$$T(x, y, 0) = T_b + \Delta T \sin\left(\frac{\pi x}{L_x}\right) \sin\left(\frac{\pi y}{L_y}\right)$$

This produces a smooth central hotspot peaking at $T_b + \Delta T = 800.0\ \text{K}$ at $(L_x/2, L_y/2)$ and matching $T_b = 300.0\ \text{K}$ along all four edges.

---

## 5. Four Boundary Conditions

Homogeneous Dirichlet boundary conditions hold all four edges fixed at $T_b$ for all $t \in [0, t_{\max}]$:

- **Left ($\Gamma_{\text{left}}, x = 0$):** $T(0, y, t) = T_b$
- **Right ($\Gamma_{\text{right}}, x = L_x$):** $T(L_x, y, t) = T_b$
- **Bottom ($\Gamma_{\text{bottom}}, y = 0$):** $T(x, 0, t) = T_b$
- **Top ($\Gamma_{\text{top}}, y = L_y$):** $T(x, L_y, t) = T_b$

---

## 6. Physical Parameters (`DEFAULT_HEAT_TRANSFER_CONFIG`)

All parameters are stored centrally in `HeatTransferConfig` ([src/physics/config.py](../src/physics/config.py)):

| Parameter | Symbol | Value | SI Units | Physical Role |
| --------- | ------ | ----- | -------- | ------------- |
| `Lx` | $L_x$ | `0.01` | $\text{m}$ | Spatial domain width along the $x$-axis ($10\ \text{mm}$) |
| `Ly` | $L_y$ | `0.01` | $\text{m}$ | Spatial domain height along the $y$-axis ($10\ \text{mm}$) |
| `alpha` | $\alpha$ | `1e-5` | $\text{m}^2/\text{s}$ | Thermal diffusivity ($k / (\rho c_p)$) governing diffusion speed |
| `Tb` | $T_b$ | `300.0` | $\text{K}$ | Base and fixed isothermal Dirichlet boundary temperature |
| `delta_T` | $\Delta T$ | `500.0` | $\text{K}$ | Initial peak temperature excess above $T_b$ at the center |
| `t_max` | $t_{\max}$ | `2.0` | $\text{s}$ | Upper bound of the simulated transient time interval |

---

## 7. Analytical Reference Solution

Implemented in `analytical_temperature` ([src/physics/heat_transfer.py](../src/physics/heat_transfer.py)):

$$T(x, y, t) = T_b + \Delta T \sin\left(\frac{\pi x}{L_x}\right) \sin\left(\frac{\pi y}{L_y}\right) \exp\left[-\alpha \pi^2 \left(\frac{1}{L_x^2} + \frac{1}{L_y^2}\right) t\right]$$

The exponential decay rate (`decay_rate()`) for the default configuration is:

$$\lambda = \alpha \pi^2 \left(\frac{1}{L_x^2} + \frac{1}{L_y^2}\right) = 1.9739208802178718\ \text{s}^{-1}$$

---

## 8. Consolidated Verification Results

All mathematical, analytical, numerical, and dataset checks agree across Phases 1–3:

| Check | Method & Tolerance | Verified Result |
| ----- | ------------------ | --------------- |
| **Governing PDE Satisfaction (Symbolic)** | `sympy` exact differentiation | $\partial T/\partial t - \alpha \nabla^2 T = 0$ identically |
| **Governing PDE Satisfaction (Numerical)** | 2nd-order central FD (`dx=dy=1e-5 m`, `dt=1e-4 s`, `rtol=1e-4`, `atol=1e-3`) | Max residual `6.5519e-4 K/s`; mean `1.2530e-4 K/s` |
| **Initial Condition Satisfaction** | `analytical_temperature(..., t=0)` vs `initial_temperature` (`101 × 101` grid) | Max `|ΔT| = 1.1369e-13 K` |
| **Four Dirichlet Boundaries** | `analytical_temperature` across `51` times (`[0, 2.0] s`) | Max `|T - 300|`: `0.0 K` (`left`/`bottom`), `5.6843e-14 K` (`right`/`top`) |
| **Four Domain Corners** | `(0,0)`, `(0.01,0)`, `(0,0.01)`, `(0.01,0.01)` across `[0, 2.0] s` | Max `|T - 300| = 0.0 K` on all four corners |
| **IC–BC Compatibility at $t = 0$** | Edge values of `initial_temperature` vs `analytical_temperature(..., 0)` | Max `|IC - BC| = 0.0 K` on all four edges |
| **Spatial Centre at $t = 0.0\ \text{s}$** | `analytical_temperature(0.005, 0.005, 0.0)` | **`800.0 K`** |
| **Spatial Centre at $t = 2.0\ \text{s}$** | `analytical_temperature(0.005, 0.005, 2.0)` | **`309.6481514555084 K`** |
| **Domain Temperature Range** | Evaluated over $101 \times 101 \times 5$ reference grid | **`[300.0, 800.0] K`** |
| **Synthetic Dataset Consistency** | Read-only check (`initial_conditions.csv`, `boundary_points.csv`, `reference_solution.csv`) | `1,000` IC (`t=0`, err `1.14e-13 K`); `1,000` BC (`250`/edge, err `5.68e-14 K`); `51,005` ref consistent |

---

## 9. Physical Assumptions

1. **Two-dimensional planar conduction:** Heat transfer occurs exclusively in $(x, y)$; out-of-plane gradients are neglected.
2. **Homogeneous, isotropic solid:** Thermal diffusivity $\alpha$ does not vary with spatial position or direction.
3. **Constant material properties:** $\alpha$ is independent of temperature ($k$ and $\rho c_p$ are constant).
4. **No internal heat generation:** Volumetric source term $q''' = 0$ everywhere.
5. **Fixed isothermal boundaries:** Edges stay at $300\ \text{K}$ without convective or radiative exchange.
6. **Pure solid conduction:** No fluid motion, phase change, or thermo-mechanical stress coupling.

---

## 10. Physics-to-PINN Component Mapping (Conceptual Only)

The mathematical problem maps directly to the composite objective of the upcoming Day 7 PINN (no loss functions or automatic differentiation are implemented in Phase 3):

| Mathematical Requirement | Future PINN Component | Dataset Source & Conceptual Role |
| ------------------------ | --------------------- | -------------------------------- |
| Governing heat equation $\frac{\partial T}{\partial t} - \alpha \nabla^2 T = 0$ | **PDE residual ($\mathcal{L}_{\text{PDE}}$)** | `collocation_points.csv` (`10,000` interior points); PyTorch Autograd differentiates $\hat{T}(x, y, t)$ w.r.t. $x, y, t$ (accounting for input/output scaling) and penalizes non-zero residuals. |
| Initial condition $T(x, y, 0) = T_0(x, y)$ | **Initial-condition loss ($\mathcal{L}_{\text{IC}}$)** | `initial_conditions.csv` (`1,000` points at $t = 0$); penalizes MSE between $\hat{T}(x, y, 0)$ and analytical $T(x, y, 0)$. |
| Four boundary conditions $T|_{\partial\Omega} = T_b$ | **Boundary-condition loss ($\mathcal{L}_{\text{BC}}$)** | `boundary_points.csv` (`1,000` points across `left`, `right`, `bottom`, `top`); penalizes MSE between $\hat{T}|_{\partial\Omega}$ and $300.0\ \text{K}$. |
| Sensor observations $T_{\text{noisy}}(x_i, y_i, t_i)$ | **Data loss ($\mathcal{L}_{\text{data}}$)** | `train_processed.csv` (`500` noisy sensor points); anchors predictions to observed measurements. |
| Combined physical & empirical objective | **Weighted total loss ($\mathcal{L}_{\text{total}}$)** | $\mathcal{L}_{\text{total}} = w_{\text{data}}\mathcal{L}_{\text{data}} + w_{\text{PDE}}\mathcal{L}_{\text{PDE}} + w_{\text{BC}}\mathcal{L}_{\text{BC}} + w_{\text{IC}}\mathcal{L}_{\text{IC}}$, balancing sparse noisy data with exact governing physics. |

*(Meanwhile, `reference_solution.csv` (`51,005` nodes) remains strictly reserved for post-training evaluation against `BaselineFNN`.)*

---

## 11. Model Limitations

- **Controlled Scientific Benchmark, Not Turbine CFD:** Real gas-turbine blades involve 3D curved airfoils, internal cooling passages, turbulent external hot-gas flow governed by the Navier–Stokes equations, convective Robin boundary conditions, and temperature-dependent superalloy properties.
- **No Structural Thermal Stress Yet:** Only scalar temperature $T(x, y, t)$ is modeled; thermal expansion and mechanical stress fields are deferred to future extensions.
- **Illustrative Constants:** Default parameters (`Lx = Ly = 0.01 m`, `alpha = 1e-5 m²/s`) are chosen for clear numerical study rather than calibrated engine measurements.

---

## 12. Conclusion and Transition to Day 7

The complete 2D transient heat-conduction IBVP is mathematically verified, dimensionally consistent, and aligned with AeroTwin's existing code (`src/physics/`) and synthetic datasets (`data/synthetic/`).

In **Day 7**, AeroTwin will implement PyTorch automatic differentiation for $\partial \hat{T}/\partial t$, $\partial^2 \hat{T}/\partial x^2$, and $\partial^2 \hat{T}/\partial y^2$ (with exact chain-rule coordinate scaling), assemble the physics-informed loss terms ($\mathcal{L}_{\text{PDE}}, \mathcal{L}_{\text{BC}}, \mathcal{L}_{\text{IC}}, \mathcal{L}_{\text{data}}$), and train a PINN to directly address the boundary and initial-condition errors observed in the Day 5 conventional baseline.
