# AeroTwin — Heat Equation PDE Residual

> **Phase Scope Notice:** This document describes the 2D transient heat-equation PDE residual module implemented in [src/physics/pde_residual.py](../src/physics/pde_residual.py). **No scalar PDE loss, PINN architecture, or PINN training loop is implemented in this phase.**

---

## 1. Governing Heat Equation & Residual Formulation

AeroTwin's governing equation for 2D transient conductive cooling is:

$$\frac{\partial T}{\partial t} = \alpha \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} \right)$$

Rearranging all terms to the left-hand side defines the **PDE residual** $R(x, y, t)$:

$$R(x, y, t) = \frac{\partial T}{\partial t} - \alpha \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} \right) = T_t - \alpha (T_{xx} + T_{yy})$$

- **Sign Convention:** Positive $R$ means the predicted temperature increases faster (or cools slower) than Fourier heat diffusion predicts; negative $R$ means it cools faster than the surrounding curvature justifies; $R = 0$ indicates exact local satisfaction of the governing PDE.

---

## 2. Role of Each Derivative, Thermal Diffusivity, and Units

| Quantity | Symbol | SI Units | Role in Residual |
| -------- | ------ | -------- | ---------------- |
| Temporal derivative | $T_t = \partial T / \partial t$ | $\text{K/s}$ | Predicted local rate of temperature change over time |
| Spatial curvature ($x, y$) | $T_{xx}, T_{yy}$ | $\text{K/m}^2$ | Predicted local spatial concavity; sum $T_{xx} + T_{yy} = \nabla^2 T$ |
| Thermal diffusivity | $\alpha$ | $\text{m}^2/\text{s}$ | Physical constant scaling diffusive flux ($10^{-5}\ \text{m}^2/\text{s}$) |
| **PDE Residual** | $R$ | **$\text{K/s}$** | Local heat-equation imbalance; tensor shape `(batch_size, 1)` |

Both $T_t$ and $\alpha(T_{xx} + T_{yy})$ have identical physical units of $\text{K/s}$, so $R$ is dimensionally consistent in Kelvin per second.

---

## 3. Distinction Between PDE Residual and PDE Loss

- **PDE Residual (`compute_heat_equation_residual`):** Returns a **pointwise signed tensor** $R$ of shape `(batch_size, 1)` in physical units ($\text{K/s}$) while preserving the full PyTorch computation graph. It evaluates *where and by how much* a candidate field violates the PDE at each collocation point.
- **PDE Loss (deferred to a later phase):** Aggregates the pointwise residual tensor into a single non-negative scalar objective (for example, $\mathcal{L}_{\text{PDE}} = \frac{1}{N}\sum_{i=1}^{N} R_i^2$) and combines it with data, boundary, and initial-condition losses during PINN training. No loss function is implemented in Day 7 Phase 2.

---

## 4. Analytical & Non-Physical Verification Methodology

Using the project parameters ($L_x = L_y = 0.01\ \text{m}$, $\alpha = 10^{-5}\ \text{m}^2/\text{s}$, $T_b = 300\ \text{K}$, $\Delta T = 500\ \text{K}$) and a test-only differentiable PyTorch model (`AnalyticalHeatTorchModel` in [tests/test_pde_residual.py](../tests/test_pde_residual.py)):

1. **Analytical Solution Verification (`100` interior points):**
   - `torch.float64`: `max |R| = 2.2737e-13 K/s`, `mean |R| = 1.3580e-14 K/s`, `RMS = 3.3252e-14 K/s`.
   - `torch.float32`: `max |R| = 6.1035e-05 K/s`, `mean |R| = 9.9981e-06 K/s`, `RMS = 1.7850e-05 K/s`.
2. **Non-Physical Model Verification (`64` interior points, `float64`):**
   - Modifying the temporal decay constant to `0.5 * lambda` (`NonPhysicalHeatModel`) leaves spatial derivatives unchanged while halving $T_t$, yielding `max |R| = 415.4745 K/s`, `mean |R| = 112.5205 K/s`, and `RMS = 148.8681 K/s`. This confirms the residual module detects genuine PDE violations rather than cancelling terms spuriously.

---

## 5. Numerical Precision Considerations

- Because $L_x = L_y = 0.01\ \text{m}$ and $\Delta T = 500\ \text{K}$, second spatial derivatives $T_{xx}$ and $T_{yy}$ reach $O(10^7)\ \text{K/m}^2$, so $\alpha (T_{xx} + T_{yy})$ reaches $O(10^2)\ \text{K/s}$.
- In `float64` (~15–16 decimal digits), subtracting two $O(10^2)$ terms yields residuals of $O(10^{-14})\ \text{K/s}$. In `float32` (~7 decimal digits), rounding noise scales to $O(10^{-5})\ \text{K/s}$.
- **Physical vs. Normalized Coordinates:** `compute_heat_equation_residual` expects derivatives with respect to **physical** `(x [m], y [m], t [s])` and temperature in **Kelvin**. Do not feed the normalized/standardized `BaselineFNN` directly into this function without applying chain-rule coordinate and target scaling transformations.
