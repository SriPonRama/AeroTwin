# AeroTwin
### Physics-Informed Neural Networks for Aerospace Digital Twin Simulation

**Bridging Deep Learning and Physics for Intelligent Engineering Simulations.**

## Overview

AeroTwin is a Scientific Machine Learning (SciML) project exploring Physics-Informed Neural Networks (PINNs) for physics-aware thermal simulation of aerospace turbine blades.

The project aims to combine experimental sensor observations with governing physical equations to predict temperature distributions across complex geometries, even when real-world training data is limited.

By incorporating physical constraints into neural network training, AeroTwin investigates an alternative approach to conventional data-driven simulation models.

## Problem Statement

Traditional deep learning models rely heavily on large datasets and may produce predictions that violate fundamental physical laws.

In aerospace engineering, collecting experimental failure data is expensive, and conventional computational simulations can require significant computational resources.

AeroTwin addresses this challenge by exploring Physics-Informed Neural Networks that incorporate physical governing equations into the model's training objective.

## Key Objectives

- Develop Physics-Informed Neural Networks using PyTorch.
- Incorporate governing partial differential equations into training.
- Explore heat-transfer and fluid-flow modeling.
- Process spatial coordinates and 3D turbine-blade geometries.
- Predict temperature distributions under varying operating conditions.
- Explore thermal stress estimation through solid-mechanics modeling.
- Develop an interactive 3D digital twin visualization dashboard.

## Technology Stack

| Component | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| PINN Framework | DeepXDE |
| Numerical Computing | NumPy, SciPy |
| Data Visualization | Matplotlib, Plotly |
| Geometry Processing | Gmsh, meshio |
| Frontend | React |
| 3D Visualization | Three.js |
| Backend | FastAPI |

## System Architecture

The proposed system consists of five major components:

1. **Data Ingestion:** Processing turbine geometry, sensor readings and operating conditions.
2. **Data Preparation:** Converting spatial geometry into computational coordinates and mesh representations.
3. **SciML Engine:** Developing PINN models to approximate physical behavior.
4. **Physics-Based Validation:** Evaluating predictions against governing equations and boundary conditions.
5. **Digital Twin Dashboard:** Visualizing simulation results through interactive 3D representations.

## Development Roadmap

- [ ] Python scientific computing foundation
- [ ] Deep Learning fundamentals
- [ ] PyTorch neural network implementation
- [ ] One-dimensional heat-transfer PINN
- [ ] Two-dimensional PINN experiments
- [ ] Turbine-blade geometry processing
- [ ] Three-dimensional thermal simulation
- [ ] Physics-based validation
- [ ] Thermal stress modeling
- [ ] Interactive digital twin dashboard

## Project Status

**Status:** Initial Development / Research and Prototyping

This project is under active development. Features and capabilities will be documented as they are implemented and validated.

## Research Direction

AeroTwin explores the intersection of:

- Scientific Machine Learning
- Physics-Informed Neural Networks
- Computational Fluid Dynamics
- Heat Transfer and Thermodynamics
- Industrial Digital Twins
- Aerospace Engineering

---

*Built with a focus on physics-aware learning, scientific computing and engineering simulation.*
