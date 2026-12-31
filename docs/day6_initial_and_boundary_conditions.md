# AeroTwin — Day 6 Initial and Boundary Conditions Verification

> **Phase Scope Notice:** This document formally verifies and documents the initial condition (IC), four homogeneous Dirichlet boundary conditions (BCs), corner values, IC–BC compatibility, and consistency of the existing synthetic datasets in `data/synthetic/`. **No PINN losses, automatic differentiation operators, or source-code modifications were implemented in this phase.**

---

## 1. Initial-Condition Mathematical Definition

At $t = 0\ \text{s}$, the temperature field over $\Omega = [0, L_x] \times [0, L_y]$ is defined in `src/physics/heat_transfer.py` (`initial_temperature`) using the centralized parameters in `src/physics/config.py` (`DEFAULT_HEAT_TRANSFER_CONFIG`: $L_x = L_y = 0.01\ \text{m}$, $T_b = 300.0\ \text{K}$, $\Delta T = 500.0\ \text{K}$):

$$T(x, y, 0) = T_b + \Delta T \sin\left(\frac{\pi x}{L_x}\right) \sin\left(\frac{\pi y}{L_y}\right)$$

---

## 2. Initial Temperature Distribution Interpretation

- **Role of $T_b$ (`300.0 K`):** Sets the ambient / base reference temperature around the outer edges of the plate.
- **Role of $\Delta T$ (`500.0 K`):** Sets the peak excess temperature added at the geometric center $(L_x / 2, L_y / 2) = (0.005\ \text{m}, 0.005\ \text{m})$.
- **Spatial Shape:** Because $\sin(\pi x / L_x) \sin(\pi y / L_y) \in [0, 1]$ on $[0, L_x] \times [0, L_y]$, the initial profile forms a smooth, symmetric single-peak thermal hotspot:
  - **Center $(0.005, 0.005)\ \text{m}$:** $T = 300.0 + 500.0 \cdot 1 \cdot 1 = \mathbf{800.0\ \text{K}}$ (verified identical for `initial_temperature` and `analytical_temperature(..., t=0.0)`).
  - **Four Edges ($x \in \{0, L_x\}$ or $y \in \{0, L_y\}$):** Either $\sin(\pi x / L_x) = 0$ or $\sin(\pi y / L_y) = 0$, giving $T = \mathbf{300.0\ \text{K}}$ (verified within `0.0 K` on `left`/`bottom` and `5.684e-14 K` IEEE-754 floating-point precision on `right`/`top`).
  - **Initial Range:** $[300.0, 800.0]\ \text{K}$ across the $101 \times 101$ spatial grid.

---

## 3. Four Boundary-Condition Definitions

For all $t \in [0, t_{\max}] = [0, 2.0]\ \text{s}$, fixed-temperature boundary conditions are imposed on all four edges of $\Omega$:

| Boundary Edge | Coordinate Equation | Condition | Verified Max $\|T - T_b\|$ Over $[0, 2.0]\ \text{s}$ |
| ------------- | ------------------- | --------- | ---------------------------------------------------- |
| **Left** | $x = 0,\ y \in [0, L_y]$ | $T(0, y, t) = T_b = 300.0\ \text{K}$ | `0.0 K` |
| **Right** | $x = L_x,\ y \in [0, L_y]$ | $T(L_x, y, t) = T_b = 300.0\ \text{K}$ | `5.684e-14 K` |
| **Bottom** | $y = 0,\ x \in [0, L_x]$ | $T(x, 0, t) = T_b = 300.0\ \text{K}$ | `0.0 K` |
| **Top** | $y = L_y,\ x \in [0, L_x]$ | $T(x, L_y, t) = T_b = 300.0\ \text{K}$ | `5.684e-14 K` |

*(Note: The `5.684e-14 K` residual on `right` and `top` arises solely from finite IEEE-754 precision where $\sin(\pi) \approx 1.2246 \times 10^{-16}$ is multiplied by $\Delta T = 500\ \text{K}$.)*

---

## 4. Dirichlet Boundary-Condition Explanation

These four constraints are **homogeneous (constant-value) Dirichlet boundary conditions** because they prescribe the value of the dependent variable $T$ directly along the spatial boundary $\partial\Omega$, rather than prescribing normal temperature derivatives $\partial T / \partial n$ (Neumann) or convective heat-transfer balances (Robin).

Physically, Dirichlet conditions idealize plate edges held in perfect thermal contact with a constant-temperature cooling reservoir at $300\ \text{K}$, acting as a continuous heat sink that drains thermal energy from the hotter interior.

---

## 5. Corner-Condition Verification

Evaluating `analytical_temperature` across $51$ uniformly spaced time steps in $t \in [0.0, 2.0]\ \text{s}$ at all four geometric corners yields exact agreement with $T_b = 300.0\ \text{K}$:

- **Bottom-Left $(0.0, 0.0)\ \text{m}$:** max $|T - 300.0| = \mathbf{0.0\ \text{K}}$
- **Bottom-Right $(0.01, 0.0)\ \text{m}$:** max $|T - 300.0| = \mathbf{0.0\ \text{K}}$
- **Top-Left $(0.0, 0.01)\ \text{m}$:** max $|T - 300.0| = \mathbf{0.0\ \text{K}}$
- **Top-Right $(0.01, 0.01)\ \text{m}$:** max $|T - 300.0| = \mathbf{0.0\ \text{K}}$

Every pair of intersecting edges agrees cleanly at all four corners with zero jump discontinuity.

---

## 6. Initial-Boundary Compatibility

For a transient parabolic PDE problem to be well-posed without an instantaneous jump discontinuity at $t = 0^+$, the initial condition evaluated along $\partial\Omega$ must match the boundary conditions at $t = 0$:

$$T(0, y, 0) = T_b, \quad T(L_x, y, 0) = T_b, \quad T(x, 0, 0) = T_b, \quad T(x, L_y, 0) = T_b$$

Direct comparison between `initial_temperature` and `analytical_temperature(..., t=0.0)` across all four edges gives:

- `left`: max $|T_{\text{IC}} - T_{\text{BC}}(t=0)| = \mathbf{0.0\ \text{K}}$
- `right`: max $|T_{\text{IC}} - T_{\text{BC}}(t=0)| = \mathbf{0.0\ \text{K}}$
- `bottom`: max $|T_{\text{IC}} - T_{\text{BC}}(t=0)| = \mathbf{0.0\ \text{K}}$
- `top`: max $|T_{\text{IC}} - T_{\text{BC}}(t=0)| = \mathbf{0.0\ \text{K}}$

**Why compatibility matters:** Incompatible IC/BC values create infinite spatial gradients ($\partial^2 T / \partial x^2 \to \infty$) along the corners of space-time ($t = 0$, $(x, y) \in \partial\Omega$), causing sharp oscillations in numerical solvers and conflicting gradient signals between $\mathcal{L}_{\text{IC}}$ and $\mathcal{L}_{\text{BC}}$ during PINN training. Smooth IC–BC compatibility ensures a globally $C^\infty$ analytical solution.

---

## 7. Dataset Consistency Results (Read-Only Inspection)

Inspected the existing synthetic datasets without regeneration or modification:

1. **Initial-Condition Dataset (`data/synthetic/initial_conditions.csv`, `1,000 × 4`):**
   - Columns: `x`, `y`, `time`, `temperature`.
   - Every row has `time == 0.0 s`, `x ∈ [0, 0.01] m`, and `y ∈ [0, 0.01] m`.
   - Temperature range: `[300.010627, 799.258688] K`.
   - Max deviation from `initial_temperature`: **`1.137e-13 K`**.
2. **Boundary-Condition Dataset (`data/synthetic/boundary_points.csv`, `1,000 × 5`):**
   - Columns: `x`, `y`, `time`, `temperature`, `boundary`.
   - Representation across labels: exactly **`250`** `left`, **`250`** `right`, **`250`** `bottom`, and **`250`** `top`.
   - Edge coordinate error (`|x - 0|`, `|x - Lx|`, `|y - 0|`, `|y - Ly|`): **`0.0 m`** on all four edges.
   - Corner points in `boundary_points.csv`: **`0`** (deliberately excluded via `boundary_margin_fraction = 1e-9` in `src/data_processing/synthetic_generator.py` so corners are not double-counted across adjacent edges).
   - Time range: `[0.006918, 1.993871] s`.
   - Max temperature error `|T - 300.0|`: **`5.684e-14 K`**.
3. **Reference Solution Dataset (`data/synthetic/reference_solution.csv`, `51,005 × 4`):**
   - $t = 0\ \text{s}$ slice (`10,201` points): max `|T - initial_temperature|` = **`1.137e-13 K`**.
   - Boundary points across all 5 snapshots (`2,000` edge nodes): max `|T - 300.0|` = **`5.684e-14 K`**.
   - Corner points across all 5 snapshots (`20` nodes = `4` corners × `5` times): max `|T - 300.0|` = **`0.0 K`**.

---

## 8. Physical Interpretation

Together, the compatible IC and homogeneous Dirichlet BCs model a heated square solid plate starting at `800 K` in its center whose four edges are continuously cooled at `300 K`. Because the edges remain fixed at `300 K` while the interior is hotter, conductive heat flux flows radially outward across every boundary until the entire domain cools asymptotically toward `300 K`.

---

## 9. Relevance to Future PINN Loss Formulation

In Day 5, the purely data-driven `BaselineFNN` exhibited its highest errors along the edges ($\text{RMSE} = 14.39\ \text{K}$, `max = 54.03 K`) and at $t = 0\ \text{s}$ ($\text{RMSE} = 17.65\ \text{K}$), even predicting non-physical temperatures down to `277.41 K`. In upcoming PINN phases, the verified datasets directly supply two dedicated constraint terms in the composite training loss:

- **Boundary-Condition Loss ($\mathcal{L}_{\text{BC}}$):** Evaluated on `data/synthetic/boundary_points.csv` (`1,000` points across `left`, `right`, `bottom`, `top`) to penalize $\hat{T}(x_b, y_b, t_b) - T_b$.
- **Initial-Condition Loss ($\mathcal{L}_{\text{IC}}$):** Evaluated on `data/synthetic/initial_conditions.csv` (`1,000` points at $t = 0$) to penalize $\hat{T}(x_0, y_0, 0) - T(x_0, y_0, 0)$.

Because IC and BC match cleanly along $\partial\Omega \times \{0\}$, $\mathcal{L}_{\text{IC}}$ and $\mathcal{L}_{\text{BC}}$ reinforce one another rather than fighting at the domain corners.

---

## 10. Limitations of the Simplified Benchmark

- Fixed isothermal edges ($T = 300\ \text{K}$) omit convective gas-to-blade heat transfer (Robin boundaries) and insulated symmetry planes (Neumann boundaries).
- A single-mode sinusoidal initial temperature profile is smooth everywhere, unlike localized hot spots or thermal shock transients in real aerospace hardware.
- Corners are excluded from `boundary_points.csv` by design (`boundary_margin_fraction = 1e-9`); while compatible analytically, future PINN evaluations should still check corner predictions on `reference_solution.csv`.
