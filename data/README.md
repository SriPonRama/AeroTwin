# Dataset Documentation

This directory stores datasets used throughout AeroTwin development.

## Directory Structure

- `raw/`: Original, unmodified experimental or external reference datasets.
- `processed/`: Cleaned, normalized, and transformed datasets ready for modeling.
- `synthetic/`: Mathematically generated datasets derived from analytical or numerical physical equations.

## Units and Coordinate Conventions

All datasets added to AeroTwin should document physical units explicitly in accompanying metadata or headers, following SI conventions wherever possible:

- **Spatial Coordinates (`x`, `y`, `z`):** meters (`m`)
- **Time (`t`):** seconds (`s`)
- **Temperature (`T`):** Kelvin (`K`) or degrees Celsius (`°C`), explicitly stated
- **Thermal Diffusivity (`α`):** `m²/s`
- **Thermal Conductivity (`k`):** `W/(m·K)`
- **Heat Flux (`q`):** `W/m²`

## Source Documentation

Every external or generated dataset should record:

- Origin / citation or generation script
- Governing assumptions and boundary conditions
- License and usage terms
- Feature names, shapes, and units

## Dataset Strategy

The project will initially generate synthetic heat-transfer datasets from analytical physical equations. Later phases will explore publicly available experimental or benchmark datasets relevant to turbine cooling, thermal measurements, and fluid dynamics.

## Data Management Rules

- Preserve original raw datasets untouched in `data/raw/`.
- Keep synthetic and experimental datasets clearly separated.
- Document dataset sources, units, and feature descriptions before use.
- Respect dataset licenses and usage restrictions.
- Avoid committing large generated datasets or confidential files to GitHub (enforced via `.gitignore`).

No external datasets are downloaded during Day 1 initialization.
