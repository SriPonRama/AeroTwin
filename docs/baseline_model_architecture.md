# AeroTwin Conventional Baseline Model Architecture

> **Stage Notice:** This document describes the **architecture design and structural verification** of AeroTwin's conventional Feedforward Neural Network (FNN) baseline implemented in [src/models/baseline_model.py](../src/models/baseline_model.py). **No model training, optimization, or physics-loss evaluation has been performed in this phase.**

---

## 1. Why a Conventional Neural Network Is Needed

Before introducing Physics-Informed Neural Networks (PINNs), AeroTwin establishes a purely data-driven deep learning baseline trained solely on sparse, noisy sensor observations (`500` training samples). Comparing the conventional baseline against a PINN on the same analytical reference grid (`51,005` nodes) will quantify:

- How well a standard neural network interpolates and extrapolates under limited, noisy thermal data.
- Where pure data-driven regression violates governing heat-conduction physics (such as boundary temperatures or transient cooling decay).
- How much accuracy and physical consistency improve once PDE, boundary, and initial-condition residuals are added.

---

## 2. Input and Output Definitions

The model learns the mapping:

$$(\text{x\_scaled},\ \text{y\_scaled},\ \text{time\_scaled}) \longrightarrow \text{temperature\_scaled}$$

- **Input Layer (`input_dim = 3`):** Standardized/Min-Max scaled space-time coordinates `("x_scaled", "y_scaled", "time_scaled")` from `data/processed/train_processed.csv`. Exact analytical `temperature` is strictly excluded.
- **Output Layer (`output_dim = 1`):** Predicted z-score normalized temperature `temperature_scaled`. Physical Kelvin predictions are later recovered via `ThermalDataPreprocessor.inverse_transform_target(...)`.

---

## 3. Architecture, Layer Dimensions, and Activation Functions

Implemented as `BaselineFNN(torch.nn.Module)` using `torch.nn.Linear` layers in a configurable `torch.nn.Sequential` stack. Default configuration: **`3 → 64 → 64 → 64 → 1`**.

| Layer | Type | Input Features | Output Features | Activation | Trainable Parameters |
| ----- | ---- | -------------- | --------------- | ---------- | -------------------- |
| Input → Hidden 1 | `nn.Linear` | `3` | `64` | `nn.ReLU()` | `3 × 64 + 64 = 256` |
| Hidden 1 → Hidden 2 | `nn.Linear` | `64` | `64` | `nn.ReLU()` | `64 × 64 + 64 = 4,160` |
| Hidden 2 → Hidden 3 | `nn.Linear` | `64` | `64` | `nn.ReLU()` | `64 × 64 + 64 = 4,160` |
| Hidden 3 → Output | `nn.Linear` | `64` | `1` | None (Linear) | `64 × 1 + 1 = 65` |
| **Total** | — | — | — | — | **`8,641`** |

- **Hidden Activations (`ReLU`):** Introduces non-linearity between fully connected layers for the conventional baseline.
- **Linear Output Layer (No Output Activation):** Because `temperature_scaled` is z-score standardized (unbounded real values with `mean ≈ 0`, `std = 1` on training data), no output activation is applied so predictions are not artificially bounded.
- **Configurability:** `BaselineFNN(input_dim=..., hidden_dims=..., output_dim=...)` accepts any non-empty sequence of positive hidden layer widths and validates input tensor rank `(batch_size, input_dim)` at `forward()`.

---

## 4. PyTorch Environment & Compute Hardware

Verified in `.venv`:

- **Python Version:** `3.11.0`
- **Operating System:** Windows (`AMD64`)
- **PyTorch Version:** `2.16.0+cpu`
- **CUDA / GPU Availability (`torch.cuda.is_available()`):** `False` (`device_count = 0`). Although the host system includes an `NVIDIA GeForce RTX 3050 Laptop GPU`, the standard PyPI Windows `torch` package (`2.16.0+cpu`) targets CPU execution, which is used for this baseline phase.

---

## 5. Absence of Physics-Informed Losses

By design, `BaselineFNN` contains:

- **No PDE residual terms** ($\partial \hat{T}/\partial t - \alpha \nabla^2 \hat{T}$).
- **No automatic differentiation of spatial/temporal inputs** for governing equations.
- **No boundary-condition or initial-condition loss terms.**

It represents a pure supervised regression architecture (`MSE` on noisy sensor data in the upcoming training phase).

---

## 6. Architecture Verification vs. Actual Training

In Day 4 Phase 1, verification is strictly limited to **structural and autograd checks** using synthetic unit-test tensors:

- Verified forward passes across batch sizes `1`, `16`, and `128`, confirming output shapes `(batch_size, 1)`, `float32` dtype, and finite values.
- Verified backward gradient flow (`loss.backward()`) through all `8,641` trainable parameters.
- Verified error handling for invalid architecture configs and malformed input tensor shapes.

**No training loop, optimizer, weight updates, or accuracy benchmarking on `data/processed/` has been executed yet.** Training and evaluation will occur in the next planned phase, after which this model will serve as AeroTwin's baseline for PINN comparison.
