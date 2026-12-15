# AeroTwin System Architecture

## Overview

AeroTwin is designed as a modular Scientific Machine Learning (SciML) system for physics-informed thermal simulation. All components below represent the proposed target architecture and will be implemented incrementally across the development roadmap.

## Proposed Components

### 1. Data Ingestion

Handles loading of raw experimental datasets, synthetic benchmark datasets, and future geometry/mesh inputs from `data/`.

### 2. Data Processing

Located under `src/data_processing/`. Prepares spatial and temporal coordinates, collocation points, feature scaling, and geometry representations for modeling.

### 3. Scientific Machine Learning Engine

Located under `src/models/` and `src/pinn/`. Contains neural network architectures, automatic differentiation workflows, and Physics-Informed Neural Network training loops.

### 4. Physics Module

Located under `src/physics/`. Encodes governing heat-transfer partial differential equations, initial/boundary conditions, material constants, and physics-based residual loss terms.

### 5. Simulation Module

Located under `src/simulation/`. Coordinates forward inference, parameter sweeps, and temperature distribution prediction workflows.

### 6. Visualization Module

Located under `src/visualization/`. Responsible for scientific plots (convergence curves, 1D/2D thermal profiles, error comparisons) and future 3D digital twin visualization outputs.

## Intended Data Flow

```text
Input data → Data processing → PINN engine → Physics validation → Simulation results → Visualization
```

## Current Implementation Status

All components above are part of the proposed architecture only. No machine learning, PDE, or simulation logic is implemented at this initial foundation stage.
