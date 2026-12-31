# AeroTwin — PyTorch Autograd Derivative Engine

> **Phase Scope Notice:** This document describes AeroTwin's reusable PyTorch Autograd derivative engine implemented in [src/physics/autograd_derivatives.py](../src/physics/autograd_derivatives.py). **No PDE residual loss, PINN architecture, or PINN training loop is implemented in this phase.**

---

## 1. Why Autograd Is Required for PINNs

In conventional neural networks, backpropagation only differentiates a scalar loss with respect to **network weights** ($\theta$). In Physics-Informed Neural Networks (PINNs), the governing heat equation also requires exact partial derivatives of the **predicted temperature field** $\hat{T}(x, y, t)$ with respect to the **input space-time coordinates** $(x, y, t)$.

PyTorch `torch.autograd.grad` computes these coordinate derivatives directly on the continuous neural network function without discretizing a mesh or introducing finite-difference truncation error.

---

## 2. Input and Output Tensor Shapes

Implemented via `compute_temperature_derivatives(model, coords, *, create_graph=True, retain_graph=True)`:

- **Input `coords`:** Floating-point `torch.Tensor` of shape `(batch_size, 3)` ordered strictly as `(x, y, t)`.
- **Returned `TemperatureDerivatives` dataclass:** All six fields are `torch.Tensor` objects of shape `(batch_size, 1)`:

| Field | Mathematical Meaning | Physical Units (when inputs are `(m, m, s)` and output is `K`) |
| ----- | -------------------- | --------------------------------------------------------------- |
| `temperature` | $T(x, y, t)$ | $\text{K}$ |
| `dT_dx` | $T_x = \partial T / \partial x$ | $\text{K/m}$ |
| `dT_dy` | $T_y = \partial T / \partial y$ | $\text{K/m}$ |
| `dT_dt` | $T_t = \partial T / \partial t$ | $\text{K/s}$ |
| `d2T_dx2` | $T_{xx} = \partial^2 T / \partial x^2$ | $\text{K/m}^2$ |
| `d2T_dy2` | $T_{yy} = \partial^2 T / \partial y^2$ | $\text{K/m}^2$ |

*(If a PINN consumes scaled/normalized inputs or outputs, chain-rule scaling factors must be applied in the later PDE residual module.)*

---

## 3. Mathematical Derivative Definitions & Calculation Procedure

1. **Isolated Leaf Input:** `coords` is cloned and detached into a fresh tensor `coords_grad = coords.detach().clone().requires_grad_(True)` so the caller's original tensor is never mutated in place.
2. **Forward Pass & Validation:** `temperature = model(coords_grad)` is verified to return a differentiable floating-point tensor of shape `(batch_size, 1)` with an active `grad_fn`.
3. **First-Order Derivatives:** A single call to `torch.autograd.grad(temperature, coords_grad, grad_outputs=torch.ones_like(temperature), create_graph=True, retain_graph=True)` computes the Jacobian diagonal with respect to all three columns simultaneously, sliced as `dT_dx = first_grads[:, 0:1]`, `dT_dy = first_grads[:, 1:2]`, and `dT_dt = first_grads[:, 2:3]`.
4. **Second-Order Spatial Derivatives:** `dT_dx` and `dT_dy` are differentiated a second time with respect to `coords_grad` via `torch.autograd.grad(..., create_graph=create_graph)` and sliced along columns `0` (`d2T_dx2`) and `1` (`d2T_dy2`).

---

## 4. Graph-Preservation Requirements

- **Internal Graph for Second Derivatives:** `create_graph=True` is mandatory when computing `first_grads`; otherwise `dT_dx` and `dT_dy` have no computation graph and second-order spatial differentiation would fail.
- **Downstream Training Graph (`create_graph=True` default):** Keeping `create_graph=True` on `d2T_dx2` and `d2T_dy2` ensures that when a future PINN computes a loss from $T_t - \alpha(T_{xx} + T_{yy})$ and calls `loss.backward()`, gradients flow all the way back to the neural network's trainable weights $\theta$.

---

## 5. Analytical Verification Methodology

In [tests/test_autograd_derivatives.py](../tests/test_autograd_derivatives.py), Autograd derivatives are verified directly against closed-form analytical derivatives of AeroTwin's benchmark heat solution using a test-only differentiable PyTorch model (`AnalyticalHeatTorchModel`), rather than relying solely on finite differences:

$$T_x = \Delta T \frac{\pi}{L_x} \cos\left(\frac{\pi x}{L_x}\right)\sin\left(\frac{\pi y}{L_y}\right) e^{-\lambda t}, \qquad T_y = \Delta T \frac{\pi}{L_y} \sin\left(\frac{\pi x}{L_x}\right)\cos\left(\frac{\pi y}{L_y}\right) e^{-\lambda t}$$

$$T_t = -\lambda (T - T_b), \qquad T_{xx} = -\left(\frac{\pi}{L_x}\right)^2 (T - T_b), \qquad T_{yy} = -\left(\frac{\pi}{L_y}\right)^2 (T - T_b)$$

Both `float64` (machine-precision agreement) and `float32` batches, single-point and multi-point batches, invalid input/output error cases, and full gradient backpropagation to trainable `nn.Tanh` MLP weights are tested on CPU.

---

## 6. Known Limitations

- **Piecewise-Linear Activations (e.g., `ReLU`):** `BaselineFNN` uses `ReLU` activations whose second spatial derivatives are zero almost everywhere ($\text{ReLU}'' = 0$), making `ReLU` unsuitable for second-order PDE residuals in PINNs. Future PINN architectures will use smooth infinitely differentiable activations (such as `Tanh`).
- **Memory Overhead of Higher-Order Graphs:** Retaining computation graphs (`create_graph=True`, `retain_graph=True`) increases memory usage proportionally to batch size and network depth during training.
- **Coordinate Ordering Contract:** Callers must pass coordinates strictly ordered `(x, y, t)`; swapping columns silently swaps physical derivatives.
