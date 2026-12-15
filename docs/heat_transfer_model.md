# 2D Transient Heat-Transfer Mathematical Model

> **Scope Notice:** This model is an **illustrative 2D transient heat-conduction simulation** built as the mathematical foundation for AeroTwin. It is **not** real turbine experimental data, **not** a full computational fluid dynamics (CFD) simulation, does **not** yet model the Navier–Stokes equations, and does **not** yet calculate thermal stress. The selected physical parameters are illustrative benchmark values and must not be presented as validated turbine material properties.

---

## 1. Problem Definition

We consider the transient (time-dependent) conductive cooling of a two-dimensional rectangular plate over the spatial domain $\Omega = [0, L_x] \times [0, L_y]$ and time interval $t \in [0, t_{\max}]$. Starting from a smooth, centrally peaked initial temperature field, thermal energy diffuses outward toward four isothermal edges held at a constant base temperature $T_b$.

---

## 2. Why Heat Conduction Is the First Physical Model in AeroTwin

1. **Fundamental Thermal Physics:** Heat conduction governs internal temperature gradients inside solid components such as aerospace turbine blades.
2. **Closed-Form Analytical Ground Truth:** On a rectangular domain with a single-mode sinusoidal initial condition and homogeneous Dirichlet boundaries, the 2D heat equation admits an exact analytical solution. This enables rigorous quantitative benchmarking before moving to complex geometries.
3. **Clean PINN Formulation:** The linear second-order parabolic PDE requires computing only first-order time derivatives and second-order spatial derivatives via automatic differentiation, making it an ideal testbed for physics-informed loss design.

---

## 3. Governing Equation

Temperature evolution is governed by the two-dimensional transient heat-conduction equation (without internal heat generation):

$$\frac{\partial T}{\partial t} = \alpha \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} \right)$$

### Physical Meaning of Derivatives and Diffusion

- **Temporal Derivative ($\partial T / \partial t$):** Local rate of temperature increase or decrease over time ($\text{K/s}$). A negative value at the domain center indicates cooling.
- **Second Spatial Derivatives ($\partial^2 T / \partial x^2$, $\partial^2 T / \partial y^2$):** Curvature (concavity) of the temperature profile along $x$ and $y$ ($\text{K/m}^2$). Where temperature peaks in the center, curvature is negative, causing net outward heat conduction.
- **Heat Diffusion:** Thermal energy spontaneously flows down temperature gradients (Fourier's law), smoothing spatial peaks until the interior approaches thermal equilibrium with the boundaries.

---

## 4. Variables and Units

| Symbol | Quantity | SI Units | Description |
| ------ | -------- | -------- | ----------- |
| $T(x, y, t)$ | Temperature | $\text{K}$ | Scalar temperature field across space and time |
| $x, y$ | Spatial coordinates | $\text{m}$ | Position within $[0, L_x] \times [0, L_y]$ |
| $t$ | Time | $\text{s}$ | Elapsed simulation time in $[0, t_{\max}]$ |
| $\alpha$ | Thermal diffusivity | $\text{m}^2/\text{s}$ | Material property governing heat diffusion speed |
| $L_x, L_y$ | Domain dimensions | $\text{m}$ | Width and height of the 2D rectangular plate |
| $T_b$ | Base temperature | $\text{K}$ | Fixed temperature maintained along all four boundaries |
| $\Delta T$ | Initial peak excess | $\text{K}$ | Maximum initial temperature rise above $T_b$ at center |

---

## 5. Thermal Diffusivity ($\alpha$)

Thermal diffusivity is defined as:

$$\alpha = \frac{k}{\rho c_p}$$

where $k$ is thermal conductivity ($\text{W/(m}\cdot\text{K)}$), $\rho$ is density ($\text{kg/m}^3$), and $c_p$ is specific heat capacity ($\text{J/(kg}\cdot\text{K)}$). Physically, $\alpha$ measures the ratio of a material's ability to conduct thermal energy to its ability to store thermal energy. Higher $\alpha$ yields faster thermal equilibration and steeper exponential decay.

---

## 6. Simulation Domain and Parameters

All baseline parameters are centralized in `src/physics/config.py` (`HeatTransferConfig` / `DEFAULT_HEAT_TRANSFER_CONFIG`):

| Parameter | Symbol | Value | Units | Description |
| --------- | ------ | ----- | ----- | ----------- |
| `Lx` | $L_x$ | `0.01` | $\text{m}$ | Domain width along $x$ |
| `Ly` | $L_y$ | `0.01` | $\text{m}$ | Domain height along $y$ |
| `alpha` | $\alpha$ | `1e-5` | $\text{m}^2/\text{s}$ | Illustrative thermal diffusivity |
| `Tb` | $T_b$ | `300.0` | $\text{K}$ | Boundary / base temperature |
| `delta_T` | $\Delta T$ | `500.0` | $\text{K}$ | Initial central excess temperature |
| `t_max` | $t_{\max}$ | `2.0` | $\text{s}$ | Simulation end time |

---

## 7. Initial Conditions

At $t = 0\ \text{s}$, the temperature field is initialized as:

$$T(x, y, 0) = T_b + \Delta T \sin\left(\frac{\pi x}{L_x}\right) \sin\left(\frac{\pi y}{L_y}\right)$$

This places a smooth peak temperature of $T_b + \Delta T = 800\ \text{K}$ at the center $(L_x/2, L_y/2)$ while smoothly matching $T_b = 300\ \text{K}$ along all four edges.

**Why this initial condition is mathematically convenient:** The product $\sin(\pi x / L_x) \sin(\pi y / L_y)$ is the fundamental eigenfunction of the 2D Laplacian operator with homogeneous Dirichlet boundary conditions. Consequently, its spatial shape is preserved for all $t > 0$ while its amplitude decays exponentially, yielding an exact single-term analytical solution without infinite Fourier series truncation error.

---

## 8. Boundary Conditions

Homogeneous (constant-value) Dirichlet boundary conditions are imposed on all four edges for all $t \in [0, t_{\max}]$:

$$T(0, y, t) = T_b, \quad T(L_x, y, t) = T_b, \quad T(x, 0, t) = T_b, \quad T(x, L_y, t) = T_b$$

These represent idealized isothermal boundaries held at $300\ \text{K}$. Evaluating the analytical formula along any edge forces either $\sin(\pi x / L_x) = 0$ or $\sin(\pi y / L_y) = 0$, guaranteeing exact satisfaction of all four boundary conditions.

---

## 9. Analytical Reference Solution

Implemented in `src/physics/heat_transfer.py` (`analytical_temperature`):

$$T(x, y, t) = T_b + \Delta T \sin\left(\frac{\pi x}{L_x}\right) \sin\left(\frac{\pi y}{L_y}\right) \exp\left[-\alpha \pi^2 \left(\frac{1}{L_x^2} + \frac{1}{L_y^2}\right) t\right]$$

For the configured defaults ($L_x = L_y = 0.01\ \text{m}$, $\alpha = 10^{-5}\ \text{m}^2/\text{s}$), the exponential decay rate is $\lambda \approx 1.9739\ \text{s}^{-1}$, causing the center excess temperature to decay from $800\ \text{K}$ at $t = 0\ \text{s}$ to approximately $309.65\ \text{K}$ at $t = 2.0\ \text{s}$.

---

## 10. Physical Assumptions

- **Homogeneous, isotropic medium:** Thermal diffusivity $\alpha$ is constant in space, direction, and temperature.
- **Pure conduction:** No internal heat sources/sinks, no convective fluid flow, and no thermal radiation.
- **2D planar domain:** Heat transfer perpendicular to the $(x, y)$ plane is neglected.
- **Ideal isothermal edges:** Boundaries remain strictly fixed at $T_b$ regardless of heat flux.
- **No phase change or mechanical coupling:** Material stays in a single solid phase without thermal expansion or stress coupling.

---

## 11. Model Limitations

- **Illustrative Parameters Only:** The values ($L_x = L_y = 0.01\ \text{m}$, $\alpha = 10^{-5}\ \text{m}^2/\text{s}$, $T_b = 300\ \text{K}$, $\Delta T = 500\ \text{K}$) are chosen for clean numerical demonstration and are **not** validated superalloy turbine-blade properties.
- **Simplified Geometry:** A flat square domain omits airfoil curvature, internal cooling channels, and 3D thickness variations.
- **No Fluid or Structural Physics:** Does not solve the Navier–Stokes equations for external hot-gas flow or internal film cooling, and does not compute thermo-mechanical stresses.
- **No Experimental Data:** This analytical benchmark represents idealized physics rather than measured sensor observations.

---

## 12. Role in Later PINN Training

In subsequent phases of AeroTwin, this analytical reference model will serve three roles:

1. **Synthetic Data Generation:** Providing sparse observation points $(x_i, y_i, t_i, T_i)$ for supervised data loss and baseline neural network training.
2. **Physics Loss Benchmarking:** Defining the exact PDE residual $r(x, y, t) = \frac{\partial \hat{T}}{\partial t} - \alpha \left(\frac{\partial^2 \hat{T}}{\partial x^2} + \frac{\partial^2 \hat{T}}{\partial y^2}\right)$, boundary loss, and initial-condition loss used to train the PINN.
3. **Ground-Truth Evaluation:** Measuring generalization accuracy (e.g., relative $L_2$ error and maximum absolute error in Kelvin) across the full domain to compare a conventional data-only neural network against a physics-informed neural network under limited training data.
