# AeroTwin — Day 6 Governing Heat Equation & Physical Interpretation

> **Scope & Benchmark Notice:** This document establishes the mathematical and physical foundation for AeroTwin's current **2D transient heat-conduction benchmark** implemented in [src/physics/config.py](../src/physics/config.py) and [src/physics/heat_transfer.py](../src/physics/heat_transfer.py). It is an idealized conductive heat-transfer model—**not** a complete turbine-blade computational fluid dynamics (CFD) simulation, **not** a coupled thermal-fluid Navier–Stokes solver, and does **not** model structural thermal stress.

---

## 1. Introduction to Heat Conduction

Heat conduction is the transfer of thermal energy through a solid material driven by spatial temperature differences without bulk motion of the medium itself. Whenever one region of a solid component (such as an aerospace structural plate or turbine blade interior) is hotter than its surroundings, thermal energy flows spontaneously from hotter regions to cooler regions (Fourier's law of heat conduction) until temperature gradients smooth out.

In AeroTwin, transient heat conduction serves as the core physical law used to benchmark conventional data-driven neural networks against Physics-Informed Neural Networks (PINNs).

---

## 2. Mathematical Definition of the Governing PDE

The temperature evolution across AeroTwin's two-dimensional solid domain is governed by the **2D transient heat-conduction partial differential equation (PDE)** (without internal heat sources):

$$\frac{\partial T}{\partial t} = \alpha \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} \right)$$

Equivalently, written in residual form for future physics-informed learning:

$$\mathcal{R}(x, y, t) = \frac{\partial T}{\partial t} - \alpha \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} \right) = 0$$

---

## 3. Dependent & Independent Variables and Derivative Meanings

### A. Dependent vs. Independent Variables

| Variable | Role | SI Units | Description |
| -------- | ---- | -------- | ----------- |
| $x$ | Independent variable | $\text{m}$ | Spatial coordinate along the horizontal direction ($0 \le x \le L_x$) |
| $y$ | Independent variable | $\text{m}$ | Spatial coordinate along the vertical direction ($0 \le y \le L_y$) |
| $t$ | Independent variable | $\text{s}$ | Elapsed simulation time ($0 \le t \le t_{\max}$) |
| $T(x, y, t)$ | **Dependent variable** | $\text{K}$ | Temperature field evaluated at position $(x, y)$ and time $t$ |
| $\alpha$ | Material parameter | $\text{m}^2/\text{s}$ | Thermal diffusivity of the homogeneous solid |

**Why $T$ is dependent and $(x, y, t)$ are independent:** We choose where in space $(x, y)$ and when in time $(t)$ to observe the system—those coordinates vary freely across the domain. The temperature $T(x, y, t)$ is determined *by* the physical state at those space-time coordinates according to the governing PDE, initial condition, and boundary conditions.

### B. Physical Meaning of Each Term

1. **$\frac{\partial T}{\partial t}$ (Local Time Rate of Change):**
   Measures how quickly temperature rises ($> 0$) or falls ($< 0$) over time at a fixed point $(x, y)$. Near a hot central peak that is cooling toward cooler edges, $\frac{\partial T}{\partial t} < 0$.
2. **$\frac{\partial^2 T}{\partial x^2}$ (Curvature Along $x$):**
   Measures how sharply the temperature profile bends along the $x$-axis. At a local temperature peak (concave downward), $\frac{\partial^2 T}{\partial x^2} < 0$, meaning neighboring points to the left and right are cooler than the point itself.
3. **$\frac{\partial^2 T}{\partial y^2}$ (Curvature Along $y$):**
   Measures the temperature concavity along the $y$-axis in the same manner.
4. **$\alpha$ (Thermal Diffusivity):**
   Defined physically as $\alpha = \frac{k}{\rho c_p}$, where $k$ is thermal conductivity ($\text{W/(m}\cdot\text{K)}$), $\rho$ is mass density ($\text{kg/m}^3$), and $c_p$ is specific heat capacity ($\text{J/(kg}\cdot\text{K)}$). It controls how rapidly heat diffuses relative to the solid's thermal energy storage capacity. Larger $\alpha$ produces faster cooling and equilibration.

---

## 4. The Laplacian ($\nabla^2 T$) and Physical Heat Diffusion

The spatial operator on the right-hand side is the two-dimensional **Laplacian** of temperature:

$$\nabla^2 T = \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}$$

Physically, $\nabla^2 T(x, y, t)$ compares the temperature at point $(x, y)$ against the average temperature of its immediate neighborhood:

- If $\nabla^2 T < 0$ (as at the hot center peak), the point is **warmer** than its surrounding neighbors, so heat conducts outward and $\frac{\partial T}{\partial t} = \alpha \nabla^2 T < 0$ (the point cools down).
- If $\nabla^2 T > 0$, the point is **cooler** than its surroundings, so heat conducts inward and the point warms up.
- If $\nabla^2 T = 0$, incoming and outgoing conductive fluxes balance locally and $\frac{\partial T}{\partial t} = 0$ (steady state / thermal equilibrium).

In a two-dimensional solid plate with fixed cooler boundaries, this mechanism continuously flattens sharp temperature peaks until the interior equilibrates with the boundary temperature.

---

## 5. Dimensional Analysis

Every valid physical equation must be dimensionally consistent—both sides must carry identical physical units. Checking the 2D heat equation term-by-term in SI units:

- **Left-hand side ($\frac{\partial T}{\partial t}$):**
  $$\left[\frac{\partial T}{\partial t}\right] = \frac{\text{K}}{\text{s}}$$
- **Second spatial derivatives ($\nabla^2 T$):**
  $$\left[\frac{\partial^2 T}{\partial x^2}\right] = \frac{\text{K}}{\text{m}^2}, \quad \left[\frac{\partial^2 T}{\partial y^2}\right] = \frac{\text{K}}{\text{m}^2} \implies \left[\nabla^2 T\right] = \frac{\text{K}}{\text{m}^2}$$
- **Thermal diffusivity ($\alpha$):**
  $$\left[\alpha\right] = \frac{\text{m}^2}{\text{s}}$$
- **Right-hand side ($\alpha \nabla^2 T$):**
  $$\left[\alpha \nabla^2 T\right] = \left(\frac{\text{m}^2}{\text{s}}\right) \left(\frac{\text{K}}{\text{m}^2}\right) = \frac{\text{K}}{\text{s}}$$

Both sides reduce identically to **Kelvin per second ($\text{K/s}$)**.

### Why Dimensional Consistency Matters in Scientific Machine Learning

1. **Valid Physics Residuals:** When a PINN later subtracts $\alpha \nabla^2 \hat{T}$ from $\frac{\partial \hat{T}}{\partial t}$, the two terms can only be added or subtracted meaningfully if both are in identical units (or properly scaled via chain rule if inputs are normalized!).
2. **Coordinate Scaling Discipline:** In Day 3, neural-network inputs were scaled from metres (`[0, 0.01] m`) and seconds (`[0, 2.0] s`) to `[0, 1]`, and temperatures were z-score standardized. Because derivatives change units under coordinate scaling ($\frac{\partial T}{\partial x} = \frac{\sigma_T}{\Delta x} \frac{\partial \hat{T}}{\partial x_{\text{scaled}}}$), tracking physical units prevents subtle chain-rule bugs during PINN training.
3. **Catching Formulation Errors Early:** Any unit mismatch immediately signals a missing diffusivity factor, inverted domain length, or misapplied boundary flux before expensive training begins.

---

## 6. Physical Assumptions

The current AeroTwin benchmark makes the following explicit modeling assumptions:

| Assumption | Physical Meaning | Excluded Physical Effects |
| ---------- | ---------------- | ------------------------- |
| **2D planar domain** | Heat flows only within the $(x, y)$ plane | Out-of-plane conduction ($\partial^2 T / \partial z^2$), 3D blade thickness effects |
| **Transient conduction** | Temperature evolves over time toward equilibrium | Steady-state-only equilibrium approximations |
| **Constant thermal diffusivity ($\alpha$)** | Diffusion speed is independent of temperature | Nonlinear temperature-dependent $k(T)$ or $c_p(T)$ |
| **Homogeneous material** | Material properties are identical everywhere | Multi-layer thermal barrier coatings (TBCs), alloy joints |
| **Isotropic conductivity** | Heat conducts equally fast along $x$ and $y$ | Directional crystal / composite anisotropy ($k_x \ne k_y$) |
| **No internal heat generation** | Source term $q''' = 0$ throughout the solid | Joule heating, chemical combustion, or nuclear heating |
| **No fluid flow or convection coupling** | Pure solid conduction inside $\Omega$ | Navier–Stokes gas flow, film cooling, convective heat transfer coefficients |
| **Fixed isothermal Dirichlet edges** | Boundaries stay strictly at $T_b = 300\ \text{K}$ | Robin convective boundaries, Neumann insulated walls, thermal radiation |

---

## 7. Existing AeroTwin Domain and Parameters (`HeatTransferConfig`)

All physical constants are centralized in `DEFAULT_HEAT_TRANSFER_CONFIG` inside [src/physics/config.py](../src/physics/config.py):

| Parameter | Value | SI Units | Role in Benchmark |
| --------- | ----- | -------- | ----------------- |
| `Lx` | `0.01` | $\text{m}$ | Width of the 2D plate ($0 \le x \le L_x$, i.e., $10\ \text{mm}$) |
| `Ly` | `0.01` | $\text{m}$ | Height of the 2D plate ($0 \le y \le L_y$, i.e., $10\ \text{mm}$) |
| `alpha` | `1e-5` | $\text{m}^2/\text{s}$ | Illustrative thermal diffusivity governing transient cooling speed |
| `Tb` | `300.0` | $\text{K}$ | Base / isothermal boundary temperature on all four edges |
| `delta_T` | `500.0` | $\text{K}$ | Initial central excess temperature above $T_b$ (peak $800.0\ \text{K}$) |
| `t_max` | `2.0` | $\text{s}$ | End time of the simulated interval ($0 \le t \le t_{\max}$) |

**Domain Definition:**

$$\Omega = \{(x, y) \in \mathbb{R}^2 : 0 \le x \le 0.01\ \text{m},\ 0 \le y \le 0.01\ \text{m}\}, \qquad t \in [0, 2.0]\ \text{s}$$

---

## 8. Connection to the Existing Analytical Solution

Implemented in [src/physics/heat_transfer.py](../src/physics/heat_transfer.py) (`analytical_temperature`), the exact closed-form reference solution is:

$$T(x, y, t) = T_b + \Delta T \sin\left(\frac{\pi x}{L_x}\right) \sin\left(\frac{\pi y}{L_y}\right) \exp\left[-\alpha \pi^2 \left(\frac{1}{L_x^2} + \frac{1}{L_y^2}\right) t\right]$$

### How Each Piece Works Together

1. **Initial Spatial Distribution ($t = 0$):**
   Setting $t = 0$ yields $\exp(0) = 1$, recovering the initial condition:
   $$T(x, y, 0) = T_b + \Delta T \sin\left(\frac{\pi x}{L_x}\right) \sin\left(\frac{\pi y}{L_y}\right)$$
   Because $\sin(\pi x / L_x)$ and $\sin(\pi y / L_y)$ equal $0$ at the edges and reach $1$ at the center $(L_x/2, L_y/2)$, this creates a smooth central hot spot of $T_b + \Delta T = 800\ \text{K}$ surrounded by $300\ \text{K}$ boundaries.
2. **Temporal Cooling ($\exp[-\lambda t]$):**
   The decay rate constant is $\lambda = \alpha \pi^2 \left(\frac{1}{L_x^2} + \frac{1}{L_y^2}\right) \approx 1.97392\ \text{s}^{-1}$ (`decay_rate()`). As $t$ grows, $\exp(-\lambda t)$ shrinks exponentially toward $0$.
3. **Why It Satisfies the Governing PDE:**
   Differentiating $T(x, y, t)$ directly gives:
   - $\frac{\partial T}{\partial t} = -\lambda \Delta T \sin\left(\frac{\pi x}{L_x}\right) \sin\left(\frac{\pi y}{L_y}\right) e^{-\lambda t}$
   - $\frac{\partial^2 T}{\partial x^2} = -\left(\frac{\pi}{L_x}\right)^2 \Delta T \sin\left(\frac{\pi x}{L_x}\right) \sin\left(\frac{\pi y}{L_y}\right) e^{-\lambda t}$
   - $\frac{\partial^2 T}{\partial y^2} = -\left(\frac{\pi}{L_y}\right)^2 \Delta T \sin\left(\frac{\pi x}{L_x}\right) \sin\left(\frac{\pi y}{L_y}\right) e^{-\lambda t}$

   Multiplying $\nabla^2 T = \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}$ by $\alpha$ produces $-\alpha \pi^2 \left(\frac{1}{L_x^2} + \frac{1}{L_y^2}\right) \Delta T \sin\left(\frac{\pi x}{L_x}\right) \sin\left(\frac{\pi y}{L_y}\right) e^{-\lambda t} = \frac{\partial T}{\partial t}$, so the PDE residual $\frac{\partial T}{\partial t} - \alpha \nabla^2 T = 0$ holds identically everywhere in the domain (verified symbolically and via finite differences in [tests/test_heat_transfer.py](../tests/test_heat_transfer.py)).
4. **Approach to Base Temperature ($t \to \infty$):**
   Because $\lambda > 0$, $\lim_{t \to \infty} e^{-\lambda t} = 0$, so $T(x, y, t) \to T_b = 300\ \text{K}$ everywhere. At $t = 2.0\ \text{s}$, the center temperature has already cooled from $800.0\ \text{K}$ down to $309.6482\ \text{K}$.

---

## 9. Limitations of the Simplified Benchmark

- **Illustrative Parameters Only:** Values such as $\alpha = 10^{-5}\ \text{m}^2/\text{s}$ and $L_x = L_y = 0.01\ \text{m}$ are chosen for clear numerical study and do not represent calibrated aerospace superalloy measurements.
- **Simple Geometry & Idealized Edges:** A flat square plate with constant $300\ \text{K}$ edges omits curved turbine airfoil geometry, internal cooling passages, and convective gas-blade heat exchange.
- **Single-Mode Smoothness:** A single sine eigenmode lacks sharp discontinuities or multi-frequency thermal shocks encountered in real engine transients.
- **No Fluid or Mechanical Coupling:** Does not solve fluid dynamics (Navier–Stokes) or thermo-mechanical stress/strain fields.

---

## 10. How This Equation Supports Later PINN Implementation

In Day 5, the conventional `BaselineFNN` exhibited high errors along boundaries ($\text{RMSE} = 14.39\ \text{K}$) and at $t = 0\ \text{s}$ ($\text{RMSE} = 17.65\ \text{K}$) because it lacked physical constraints. In upcoming Day 6+ PINN phases, this governing equation directly defines the physics-informed training objective:

1. **Interior PDE Residual Loss ($\mathcal{L}_{\text{PDE}}$):** Using PyTorch automatic differentiation on `data/synthetic/collocation_points.csv` (`10,000` points), the PINN computes $\frac{\partial \hat{T}}{\partial t} - \alpha \left(\frac{\partial^2 \hat{T}}{\partial x^2} + \frac{\partial^2 \hat{T}}{\partial y^2}\right)$ (with chain-rule scaling factors for normalized inputs/outputs) and penalizes deviations from zero.
2. **Boundary & Initial Losses ($\mathcal{L}_{\text{BC}}, \mathcal{L}_{\text{IC}}$):** Enforces $\hat{T} = T_b$ on `boundary_points.csv` and $\hat{T}(x, y, 0) = T_b + \Delta T \sin(\pi x/L_x)\sin(\pi y/L_y)$ on `initial_conditions.csv`, directly addressing the baseline's boundary drift and $t = 0$ errors.
3. **Fair Baseline Comparison:** Because both models share the exact same `HeatTransferConfig` and `51,005`-point analytical reference solution, any reduction in boundary, initial, or global Kelvin error isolates the concrete benefit of embedding physical laws into neural network training.
