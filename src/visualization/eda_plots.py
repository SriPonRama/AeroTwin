"""Publication-quality EDA visualization suite for AeroTwin synthetic datasets."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from src.data_processing.dataset_config import DEFAULT_DATASET_CONFIG, SyntheticDatasetConfig
from src.data_processing.dataset_validation import load_synthetic_datasets
from src.physics.config import DEFAULT_HEAT_TRANSFER_CONFIG, HeatTransferConfig
from src.physics.heat_transfer import analytical_temperature


def _save_fig(fig: plt.Figure, out_dir: Path, filename: str) -> Path:
    """Save figure at high DPI and close it to free memory."""
    path = out_dir / filename
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _add_domain_box(ax: plt.Axes, Lx_mm: float, Ly_mm: float) -> None:
    """Outline the spatial domain boundaries in millimetres."""
    ax.plot([0.0, Lx_mm, Lx_mm, 0.0, 0.0], [0.0, 0.0, Ly_mm, Ly_mm, 0.0], "k--", lw=1.0, alpha=0.6)
    ax.set_xlim(-0.4, Lx_mm + 0.4)
    ax.set_ylim(-0.4, Ly_mm + 0.4)
    ax.set_aspect("equal")


def generate_all_eda_plots(
    data_dir: Path | str = Path("data/synthetic"),
    output_dir: Path | str = Path("results/eda"),
    physics_config: HeatTransferConfig = DEFAULT_HEAT_TRANSFER_CONFIG,
    dataset_config: SyntheticDatasetConfig = DEFAULT_DATASET_CONFIG,
) -> list[Path]:
    """Generate all 10 required EDA diagnostic plots under results/eda/."""
    datasets, _ = load_synthetic_datasets(data_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    Lx_mm = physics_config.Lx * 1e3
    Ly_mm = physics_config.Ly * 1e3
    vmin = physics_config.Tb
    vmax = physics_config.Tb + physics_config.delta_T

    sensor_df = datasets["sensor_observations"]
    colloc_df = datasets["collocation_points"]
    boundary_df = datasets["boundary_points"]
    ic_df = datasets["initial_conditions"]
    ref_df = datasets["reference_solution"]

    saved: list[Path] = []

    # 1. Sensor spatial distribution
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sc = ax.scatter(
        sensor_df["x"] * 1e3,
        sensor_df["y"] * 1e3,
        c=sensor_df["temperature"],
        cmap="inferno",
        vmin=vmin,
        vmax=vmax,
        s=24,
        alpha=0.85,
        edgecolors="none",
    )
    _add_domain_box(ax, Lx_mm, Ly_mm)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Exact Temperature (K)")
    ax.set_title("Sensor Spatial Distribution (n = 600)")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    saved.append(_save_fig(fig, out_dir, "01_sensor_spatial_distribution.png"))

    # 2. Training vs validation sensor distribution
    train_df = sensor_df[sensor_df["split"] == "train"]
    val_df = sensor_df[sensor_df["split"] == "validation"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax1.scatter(train_df["x"] * 1e3, train_df["y"] * 1e3, s=18, alpha=0.7, label=f"Train (n={len(train_df)})")
    ax1.scatter(val_df["x"] * 1e3, val_df["y"] * 1e3, s=30, marker="^", alpha=0.9, label=f"Validation (n={len(val_df)})")
    _add_domain_box(ax1, Lx_mm, Ly_mm)
    ax1.set_title("Spatial Split Coverage")
    ax1.set_xlabel("x (mm)")
    ax1.set_ylabel("y (mm)")
    ax1.legend(loc="upper right")

    bins_t = np.linspace(0.0, physics_config.t_max, 11)
    ax2.hist(train_df["time"], bins=bins_t, density=True, alpha=0.6, label="Train")
    ax2.hist(val_df["time"], bins=bins_t, density=True, histtype="step", lw=2.0, label="Validation")
    ax2.axhline(1.0 / physics_config.t_max, color="k", ls="--", lw=1.0, label="Uniform density")
    ax2.set_title("Temporal Split Coverage")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Probability Density (1/s)")
    ax2.legend()
    fig.suptitle("Training vs Validation Sensor Distribution", fontsize=13)
    saved.append(_save_fig(fig, out_dir, "02_sensor_train_vs_validation.png"))

    # 3. Sensor exact vs noisy temperature distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax1.scatter(sensor_df["temperature"], sensor_df["temperature_noisy"], s=14, alpha=0.65, label="Sensor samples")
    diag = np.linspace(vmin, vmax, 100)
    ax1.plot(diag, diag, "r--", lw=1.4, label="y = x (exact)")
    ax1.set_title("Exact vs Noisy Sensor Temperatures")
    ax1.set_xlabel("Exact Temperature (K)")
    ax1.set_ylabel("Noisy Temperature (K)")
    ax1.legend()

    bins_temp = np.linspace(290.0, 810.0, 30)
    ax2.hist(sensor_df["temperature"], bins=bins_temp, alpha=0.6, label="Exact T")
    ax2.hist(sensor_df["temperature_noisy"], bins=bins_temp, histtype="step", lw=1.8, label="Noisy T")
    ax2.set_title("Sensor Temperature Distributions")
    ax2.set_xlabel("Temperature (K)")
    ax2.set_ylabel("Count")
    ax2.legend()
    saved.append(_save_fig(fig, out_dir, "03_sensor_exact_vs_noisy_temperature.png"))

    # 4. Measurement noise histogram
    noise = sensor_df["temperature_noisy"] - sensor_df["temperature"]
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.hist(noise, bins=25, density=True, alpha=0.7, edgecolor="black", label="Observed sensor noise")
    x_pdf = np.linspace(-4.0 * dataset_config.noise_std, 4.0 * dataset_config.noise_std, 200)
    ax.plot(
        x_pdf,
        norm.pdf(x_pdf, loc=dataset_config.noise_mean, scale=dataset_config.noise_std),
        "r-",
        lw=2.0,
        label=f"N({dataset_config.noise_mean:.0f}, {dataset_config.noise_std:.0f}²) PDF",
    )
    ax.axvline(noise.mean(), color="navy", ls="--", lw=1.2, label=f"Sample mean = {noise.mean():.3f} K")
    ax.set_title(f"Sensor Measurement Noise Distribution (std = {noise.std(ddof=1):.3f} K)")
    ax.set_xlabel("Noise ε = T_noisy - T_exact (K)")
    ax.set_ylabel("Probability Density (1/K)")
    ax.legend()
    saved.append(_save_fig(fig, out_dir, "04_measurement_noise_histogram.png"))

    # 5. Collocation-point spatial distribution
    fig, ax = plt.subplots(figsize=(6.0, 5.4))
    ax.scatter(colloc_df["x"] * 1e3, colloc_df["y"] * 1e3, s=2.5, alpha=0.35, color="teal")
    _add_domain_box(ax, Lx_mm, Ly_mm)
    ax.set_title("Interior Collocation Spatial Distribution (n = 10,000)")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    saved.append(_save_fig(fig, out_dir, "05_collocation_spatial_distribution.png"))

    # 6. Collocation-point temporal distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.hist(colloc_df["time"], bins=20, density=True, alpha=0.75, edgecolor="black", label="Collocation points")
    ax.axhline(1.0 / physics_config.t_max, color="r", ls="--", lw=1.5, label="Expected uniform density (0.5 / s)")
    ax.set_title("Interior Collocation Temporal Distribution (n = 10,000)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Probability Density (1/s)")
    ax.legend()
    saved.append(_save_fig(fig, out_dir, "06_collocation_temporal_distribution.png"))

    # 7. Boundary-point distribution
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    markers = {"left": "<", "right": ">", "bottom": "v", "top": "^"}
    for edge, marker in markers.items():
        sub = boundary_df[boundary_df["boundary"] == edge]
        ax.scatter(
            sub["x"] * 1e3,
            sub["y"] * 1e3,
            s=22,
            marker=marker,
            alpha=0.8,
            label=f"{edge} (n={len(sub)})",
        )
    ax.set_xlim(-0.8, Lx_mm + 0.8)
    ax.set_ylim(-0.8, Ly_mm + 0.8)
    ax.set_aspect("equal")
    ax.set_title("Boundary Points Across Domain Edges (n = 1,000, T = 300 K)")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.legend(loc="center")
    saved.append(_save_fig(fig, out_dir, "07_boundary_point_distribution.png"))

    # 8. Initial-condition temperature contour
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    levels = np.linspace(vmin, vmax, 41)
    tcf = ax.tricontourf(ic_df["x"] * 1e3, ic_df["y"] * 1e3, ic_df["temperature"], levels=levels, cmap="inferno")
    _add_domain_box(ax, Lx_mm, Ly_mm)
    cbar = fig.colorbar(tcf, ax=ax)
    cbar.set_label("Initial Temperature T(x, y, 0) (K)")
    ax.set_title("Initial Condition Temperature Contour (t = 0.0 s, n = 1,000)")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    saved.append(_save_fig(fig, out_dir, "08_initial_condition_contour.png"))

    # 9. Analytical temperature contours at all five time snapshots
    times = sorted(ref_df["time"].unique())
    fig, axes = plt.subplots(1, len(times), figsize=(3.8 * len(times), 4.0), constrained_layout=True)
    mappable = None
    for ax, t_val in zip(axes, times):
        sub = ref_df[np.isclose(ref_df["time"], t_val, atol=1e-12)]
        pivot = sub.pivot(index="y", columns="x", values="temperature")
        mappable = ax.contourf(
            pivot.columns.to_numpy() * 1e3,
            pivot.index.to_numpy() * 1e3,
            pivot.to_numpy(),
            levels=levels,
            cmap="inferno",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(f"t = {t_val:.1f} s\nmax = {pivot.to_numpy().max():.1f} K")
        ax.set_xlabel("x (mm)")
        if ax is axes[0]:
            ax.set_ylabel("y (mm)")
        ax.set_aspect("equal")
    if mappable is not None:
        cbar = fig.colorbar(mappable, ax=axes, shrink=0.88)
        cbar.set_label("Temperature (K)")
    fig.suptitle("Analytical Reference Temperature Evolution (Consistent Scale: 300–800 K)", fontsize=13)
    saved.append(_save_fig(fig, out_dir, "09_analytical_reference_contours.png"))

    # 10. Centre temperature versus time
    x_center = 0.5 * physics_config.Lx
    y_center = 0.5 * physics_config.Ly
    center_rows = ref_df[
        np.isclose(ref_df["x"], x_center, atol=1e-12)
        & np.isclose(ref_df["y"], y_center, atol=1e-12)
    ].sort_values("time")

    t_curve = np.linspace(0.0, physics_config.t_max, 200)
    T_curve = analytical_temperature(x_center, y_center, t_curve, config=physics_config)

    fig, ax = plt.subplots(figsize=(6.6, 4.5))
    ax.plot(t_curve, T_curve, "b-", lw=2.0, label="Analytical curve at (5 mm, 5 mm)")
    ax.scatter(center_rows["time"], center_rows["temperature"], color="crimson", zorder=5, s=55, label="Reference snapshots")
    ax.axhline(physics_config.Tb, color="gray", ls="--", lw=1.2, label=f"Boundary equilibrium Tb = {physics_config.Tb:.0f} K")
    ax.set_title("Domain Centre Temperature Evolution Over Time")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Centre Temperature (K)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    saved.append(_save_fig(fig, out_dir, "10_center_temperature_vs_time.png"))

    return saved


if __name__ == "__main__":
    paths = generate_all_eda_plots()
    for p in paths:
        print(f"Generated {p}")
