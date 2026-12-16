"""Diagnostic visualizations for AeroTwin analytical reference datasets."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.physics.config import DEFAULT_HEAT_TRANSFER_CONFIG, HeatTransferConfig


def plot_analytical_snapshots(
    reference_csv: Path | str = Path("data/synthetic/reference_solution.csv"),
    output_path: Path | str = Path("results/analytical_temperature_snapshots.png"),
    snapshots: tuple[float, ...] = (0.0, 1.0, 2.0),
    physics_config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
) -> Path:
    """Plot 2D analytical temperature fields at selected time snapshots.

    Reads the generated reference grid without modifying any source datasets and
    saves a multi-panel figure under ``results/``.
    """
    ref_df = pd.read_csv(reference_csv)
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    vmin = physics_config.Tb
    vmax = physics_config.Tb + physics_config.delta_T

    fig, axes = plt.subplots(1, len(snapshots), figsize=(5.0 * len(snapshots), 4.2), constrained_layout=True)
    if len(snapshots) == 1:
        axes = [axes]

    mappable = None
    for ax, t_snap in zip(axes, snapshots):
        sub = ref_df[np.isclose(ref_df["time"], t_snap, atol=1e-12)]
        if sub.empty:
            raise ValueError(f"Snapshot t = {t_snap} s not found in {reference_csv}.")

        pivot = sub.pivot(index="y", columns="x", values="temperature")
        x_vals = pivot.columns.to_numpy() * 1e3  # convert m -> mm for readable axes
        y_vals = pivot.index.to_numpy() * 1e3
        temp_grid = pivot.to_numpy()

        mappable = ax.contourf(x_vals, y_vals, temp_grid, levels=40, cmap="inferno", vmin=vmin, vmax=vmax)
        ax.set_title(f"t = {t_snap:.1f} s (max = {temp_grid.max():.1f} K)")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_aspect("equal")

    if mappable is not None:
        cbar = fig.colorbar(mappable, ax=axes, shrink=0.9)
        cbar.set_label("Temperature (K)")

    fig.suptitle("AeroTwin 2D Analytical Heat Conduction Reference Field", fontsize=13)
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file


if __name__ == "__main__":
    saved = plot_analytical_snapshots()
    print(f"Saved diagnostic figure to {saved}")
