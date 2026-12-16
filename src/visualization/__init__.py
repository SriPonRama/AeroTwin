"""Visualization module for AeroTwin."""

from __future__ import annotations

from typing import Any

__all__ = ["generate_all_eda_plots", "plot_analytical_snapshots"]


def __getattr__(name: str) -> Any:
    if name == "plot_analytical_snapshots":
        from src.visualization.thermal_diagnostics import plot_analytical_snapshots

        return plot_analytical_snapshots
    if name == "generate_all_eda_plots":
        from src.visualization.eda_plots import generate_all_eda_plots

        return generate_all_eda_plots
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
