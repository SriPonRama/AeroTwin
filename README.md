# AeroTwin

### Physics-Informed Neural Networks for Aerospace Digital Twin Simulation

**Bridging Deep Learning and Physics for Intelligent Engineering Simulations.**

## Overview

AeroTwin is an individual Scientific Machine Learning (SciML) project focused on exploring Physics-Informed Neural Networks (PINNs) for thermal simulation of aerospace turbine blades.

The project aims to combine numerical observations, physical governing equations and neural networks to estimate temperature distributions across engineering geometries.

## Problem Statement

Conventional data-driven models depend heavily on large datasets and may produce predictions that violate fundamental physical laws.

AeroTwin explores physics-informed learning to address limited-data scenarios by incorporating governing differential equations and boundary conditions into neural network training.

## Key Objectives

- Develop PINNs using PyTorch.
- Explore physics-based loss functions.
- Implement heat-transfer governing equations.
- Generate and process scientific datasets.
- Investigate turbine-blade geometry and meshing.
- Predict temperature distributions.
- Explore thermal stress estimation.
- Develop an interactive 3D visualization dashboard.

## Technology Stack

| Component            | Technologies         |
| -------------------- | -------------------- |
| Programming Language | Python               |
| Deep Learning        | PyTorch              |
| PINN Framework       | DeepXDE              |
| Scientific Computing | NumPy, SciPy, Pandas |
| Data Visualization   | Matplotlib, Plotly   |
| Geometry Processing  | Gmsh, meshio         |
| Frontend             | React                |
| 3D Rendering         | Three.js             |
| Backend              | FastAPI              |

## Development Approach

The project follows an incremental development approach:

1. Scientific computing environment setup.
2. Deep Learning fundamentals and PyTorch implementation.
3. One-dimensional heat-transfer PINN.
4. Higher-dimensional physics-informed modeling.
5. Turbine geometry and mesh processing.
6. Physics-based validation.
7. Digital twin dashboard integration.

## Project Structure

```text
AeroTwin/
├── data/
│   ├── raw/
│   ├── processed/
│   └── synthetic/
├── docs/
├── notebooks/
├── src/
│   ├── data_processing/
│   ├── pinn/
│   ├── physics/
│   ├── simulation/
│   └── visualization/
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

## Current Status

**Status: Initial Development**

The project is currently in its environment setup and research phase. Features will be documented as they are implemented and validated.

## Expected Outcome

A working scientific machine learning prototype demonstrating physics-informed temperature prediction, with a roadmap towards turbine-blade simulation and interactive digital twin visualization.

## Research Areas

- Scientific Machine Learning
- Physics-Informed Neural Networks
- Computational Fluid Dynamics
- Heat Transfer and Thermodynamics
- Industrial Digital Twins
- Aerospace Engineering

---

*An exploration of Scientific Machine Learning for physics-aware engineering simulations.*
