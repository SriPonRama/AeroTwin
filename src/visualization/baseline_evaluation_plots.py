"""Visualization suite for AeroTwin's conventional baseline evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BaselineVisualizationConfig:
    """File paths for baseline evaluation visualization inputs and outputs."""

    predictions_csv: Path | str = Path(
        "results/baseline/evaluation/analytical_reference/reference_predictions.csv"
    )
    timewise_csv: Path | str = Path(
        "results/baseline/evaluation/analytical_reference/timewise_error_metrics.csv"
    )
    history_csv: Path | str = Path("results/baseline/training_history.csv")
    history_json: Path | str = Path("results/baseline/training_history.json")
    output_dir: Path | str = Path("results/baseline/visualizations")

    def __post_init__(self) -> None:
        object.__setattr__(self, "predictions_csv", Path(self.predictions_csv))
        object.__setattr__(self, "timewise_csv", Path(self.timewise_csv))
        object.__setattr__(self, "history_csv", Path(self.history_csv))
        object.__setattr__(self, "history_json", Path(self.history_json))
        object.__setattr__(self, "output_dir", Path(self.output_dir))


def _load_and_validate_csv(path: Path, required_cols: tuple[str, ...]) -> pd.DataFrame:
    """Load a CSV artifact read-only and reject missing columns or non-finite values."""
    if not path.exists():
        raise FileNotFoundError(f"Required baseline artifact not found: {path}")
    df = pd.read_csv(path)
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {path.name}: {missing}")
    if df.empty:
        raise ValueError(f"Artifact {path.name} must not be empty.")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if df[numeric_cols].isna().any().any():
        raise ValueError(f"Artifact {path.name} contains NaN values.")
    if np.isinf(df[numeric_cols].to_numpy(dtype=np.float64)).any():
        raise ValueError(f"Artifact {path.name} contains infinite values.")
    return df


def _snapshot_filename(time_s: float) -> str:
    """Format snapshot time value into deterministic filename suffix (e.g., 0.5 -> t0_5)."""
    if np.isclose(time_s, round(time_s), atol=1e-9):
        tag = str(int(round(time_s)))
    else:
        tag = f"{time_s:g}".replace(".", "_")
    return f"temperature_field_comparison_t{tag}.png"


def _save_fig(fig: plt.Figure, out_dir: Path, filename: str) -> Path:
    """Save figure to disk and release Matplotlib resources."""
    path = out_dir / filename
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _extract_grid(
    sub_df: pd.DataFrame,
    value_col: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pivot snapshot rows into sorted 2D spatial arrays in millimetres."""
    pivot = sub_df.pivot(index="y", columns="x", values=value_col)
    if pivot.isna().any().any():
        raise ValueError(f"Incomplete spatial grid when pivoting column '{value_col}'.")
    x_mm = pivot.columns.to_numpy(dtype=np.float64) * 1e3
    y_mm = pivot.index.to_numpy(dtype=np.float64) * 1e3
    grid = pivot.to_numpy(dtype=np.float64)
    return x_mm, y_mm, grid


def _plot_snapshot_comparisons(
    ref_df: pd.DataFrame,
    out_dir: Path,
) -> list[Path]:
    """Generate 3-panel analytical vs predicted vs absolute-error plots per snapshot."""
    temp_vmin = float(
        min(ref_df["temperature_analytical_K"].min(), ref_df["temperature_predicted_K"].min())
    )
    temp_vmax = float(
        max(ref_df["temperature_analytical_K"].max(), ref_df["temperature_predicted_K"].max())
    )
    err_vmax = float(ref_df["absolute_error_K"].max())

    saved: list[Path] = []
    for t_val in sorted(ref_df["time"].unique()):
        sub = ref_df[np.isclose(ref_df["time"], t_val, atol=1e-12)]
        x_mm, y_mm, grid_true = _extract_grid(sub, "temperature_analytical_K")
        _, _, grid_pred = _extract_grid(sub, "temperature_predicted_K")
        _, _, grid_err = _extract_grid(sub, "absolute_error_K")

        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), constrained_layout=True)

        m_true = axes[0].pcolormesh(
            x_mm, y_mm, grid_true, shading="nearest", cmap="inferno", vmin=temp_vmin, vmax=temp_vmax
        )
        axes[0].set_title(f"Analytical Temperature (t = {t_val:g} s)")
        axes[0].set_xlabel("x (mm)")
        axes[0].set_ylabel("y (mm)")
        axes[0].set_aspect("equal")

        m_pred = axes[1].pcolormesh(
            x_mm, y_mm, grid_pred, shading="nearest", cmap="inferno", vmin=temp_vmin, vmax=temp_vmax
        )
        axes[1].set_title(f"Baseline Predicted (t = {t_val:g} s)")
        axes[1].set_xlabel("x (mm)")
        axes[1].set_ylabel("y (mm)")
        axes[1].set_aspect("equal")

        cbar_temp = fig.colorbar(m_pred, ax=axes[:2], shrink=0.92)
        cbar_temp.set_label("Temperature (K)")

        m_err = axes[2].pcolormesh(
            x_mm, y_mm, grid_err, shading="nearest", cmap="viridis", vmin=0.0, vmax=err_vmax
        )
        axes[2].set_title(f"Absolute Error |Pred - Exact| (t = {t_val:g} s)")
        axes[2].set_xlabel("x (mm)")
        axes[2].set_ylabel("y (mm)")
        axes[2].set_aspect("equal")

        cbar_err = fig.colorbar(m_err, ax=axes[2], shrink=0.92)
        cbar_err.set_label("Absolute Error (K)")

        fig.suptitle(
            f"Baseline vs Analytical Thermal Field Comparison — t = {t_val:g} s",
            fontsize=13,
        )
        saved.append(_save_fig(fig, out_dir, _snapshot_filename(float(t_val))))

    return saved


def _plot_spatial_error_heatmaps(ref_df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot unsmoothed spatial absolute-error heatmaps across all snapshots."""
    times = sorted(ref_df["time"].unique())
    err_vmax = float(ref_df["absolute_error_K"].max())
    max_row = ref_df.loc[ref_df["absolute_error_K"].idxmax()]

    fig, axes = plt.subplots(1, len(times), figsize=(3.7 * len(times), 4.0), constrained_layout=True)
    if len(times) == 1:
        axes = [axes]

    mappable = None
    for ax, t_val in zip(axes, times):
        sub = ref_df[np.isclose(ref_df["time"], t_val, atol=1e-12)]
        x_mm, y_mm, grid_err = _extract_grid(sub, "absolute_error_K")
        mappable = ax.pcolormesh(
            x_mm, y_mm, grid_err, shading="nearest", cmap="magma", vmin=0.0, vmax=err_vmax
        )
        if np.isclose(t_val, float(max_row["time"]), atol=1e-12):
            ax.scatter(
                [float(max_row["x"]) * 1e3],
                [float(max_row["y"]) * 1e3],
                marker="o",
                s=55,
                facecolors="none",
                edgecolors="cyan",
                linewidths=1.8,
                label=f"Global max ({float(max_row['absolute_error_K']):.2f} K)",
            )
            ax.legend(loc="upper right", fontsize=8)
        ax.set_title(f"t = {t_val:g} s\nmax = {grid_err.max():.2f} K")
        ax.set_xlabel("x (mm)")
        if ax is axes[0]:
            ax.set_ylabel("y (mm)")
        ax.set_aspect("equal")

    if mappable is not None:
        cbar = fig.colorbar(mappable, ax=axes, shrink=0.88)
        cbar.set_label("Absolute Error (K)")
    fig.suptitle("Baseline Spatial Absolute-Error Heatmaps Across Time", fontsize=13)
    return _save_fig(fig, out_dir, "spatial_error_heatmaps.png")


def _plot_timewise_errors(timewise_df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot MAE, RMSE, maximum absolute error, and mean signed bias vs time."""
    df_sorted = timewise_df.sort_values("time_s")
    t = df_sorted["time_s"].to_numpy(dtype=np.float64)

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), constrained_layout=True)

    specs = [
        (axes[0, 0], "mae_K", "MAE (K)", "Mean Absolute Error vs Time", "tab:blue"),
        (axes[0, 1], "rmse_K", "RMSE (K)", "Root Mean Squared Error vs Time", "tab:orange"),
        (
            axes[1, 0],
            "max_abs_error_K",
            "Max Absolute Error (K)",
            "Maximum Absolute Error vs Time",
            "tab:red",
        ),
        (
            axes[1, 1],
            "mean_signed_error_K",
            "Mean Signed Bias (K)",
            "Mean Signed Error (Pred - Exact) vs Time",
            "tab:green",
        ),
    ]

    for ax, col, ylabel, title, color in specs:
        vals = df_sorted[col].to_numpy(dtype=np.float64)
        ax.plot(t, vals, marker="o", lw=2.0, color=color)
        if col == "mean_signed_error_K":
            ax.axhline(0.0, color="gray", ls="--", lw=1.1, label="Zero bias")
            ax.legend(loc="upper right")
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(t)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Baseline Analytical-Reference Time-Wise Error Analysis", fontsize=13)
    return _save_fig(fig, out_dir, "timewise_error_metrics.png")


def _plot_temperature_distributions(ref_df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot overlaid analytical vs predicted temperature distributions per snapshot."""
    times = sorted(ref_df["time"].unique())
    fig, axes = plt.subplots(1, len(times), figsize=(3.7 * len(times), 4.0), constrained_layout=True)
    if len(times) == 1:
        axes = [axes]

    for ax, t_val in zip(axes, times):
        sub = ref_df[np.isclose(ref_df["time"], t_val, atol=1e-12)]
        y_true = sub["temperature_analytical_K"].to_numpy(dtype=np.float64)
        y_pred = sub["temperature_predicted_K"].to_numpy(dtype=np.float64)

        lo = float(min(y_true.min(), y_pred.min()))
        hi = float(max(y_true.max(), y_pred.max()))
        bins = np.linspace(lo, hi, 31)

        ax.hist(y_true, bins=bins, density=True, alpha=0.55, color="navy", label="Analytical")
        ax.hist(
            y_pred,
            bins=bins,
            density=True,
            histtype="step",
            lw=1.8,
            color="crimson",
            label="Baseline Pred",
        )
        ax.axvline(300.0, color="black", ls="--", lw=1.0, label="Tb = 300 K")
        ax.set_title(f"t = {t_val:g} s\npred [{y_pred.min():.1f}, {y_pred.max():.1f}] K")
        ax.set_xlabel("Temperature (K)")
        if ax is axes[0]:
            ax.set_ylabel("Density (1/K)")
            ax.legend(fontsize=8)

    fig.suptitle("Analytical vs Baseline Predicted Temperature Distributions", fontsize=13)
    return _save_fig(fig, out_dir, "temperature_distribution_comparison.png")


def _plot_analytical_vs_predicted_scatter(ref_df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot analytical vs predicted Kelvin scatter across snapshots with y = x line."""
    fig, ax = plt.subplots(figsize=(6.8, 6.0), constrained_layout=True)
    times = sorted(ref_df["time"].unique())
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(times)))

    for t_val, color in zip(times, colors):
        sub = ref_df[np.isclose(ref_df["time"], t_val, atol=1e-12)]
        ax.scatter(
            sub["temperature_analytical_K"],
            sub["temperature_predicted_K"],
            s=6,
            alpha=0.35,
            color=color,
            label=f"t = {t_val:g} s (n={len(sub)})",
            rasterized=True,
        )

    lo = float(min(ref_df["temperature_analytical_K"].min(), ref_df["temperature_predicted_K"].min()))
    hi = float(max(ref_df["temperature_analytical_K"].max(), ref_df["temperature_predicted_K"].max()))
    diag = np.linspace(lo, hi, 100)
    ax.plot(diag, diag, "r--", lw=1.6, label="y = x (ideal)")
    ax.axhline(300.0, color="gray", ls=":", lw=1.0, label="Physical boundary Tb = 300 K")
    ax.set_title("Analytical vs Baseline Predicted Temperature (51,005 Reference Points)")
    ax.set_xlabel("Analytical Reference Temperature (K)")
    ax.set_ylabel("Baseline Predicted Temperature (K)")
    ax.legend(loc="upper left", markerscale=2.5, fontsize=9)
    ax.grid(True, alpha=0.25)
    return _save_fig(fig, out_dir, "analytical_vs_predicted_scatter.png")


def _plot_training_history(
    history_df: pd.DataFrame,
    history_json_path: Path,
    out_dir: Path,
) -> Path:
    """Plot training and validation normalized-target MSE vs epoch with best epoch."""
    df_sorted = history_df.sort_values("epoch")
    epochs = df_sorted["epoch"].to_numpy(dtype=np.int64)
    train_loss = df_sorted["train_loss"].to_numpy(dtype=np.float64)
    val_loss = df_sorted["val_loss"].to_numpy(dtype=np.float64)

    best_epoch = int(df_sorted.loc[df_sorted["val_loss"].idxmin(), "epoch"])
    best_val_loss = float(df_sorted["val_loss"].min())
    if history_json_path.exists():
        meta = json.loads(history_json_path.read_text(encoding="utf-8"))
        recorded_best = meta.get("metrics", {}).get("best_epoch")
        if recorded_best is not None:
            best_epoch = int(recorded_best)
            best_val_loss = float(
                df_sorted.loc[df_sorted["epoch"] == best_epoch, "val_loss"].iloc[0]
            )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)

    for ax, use_log, subtitle in (
        (axes[0], False, "Linear Scale"),
        (axes[1], True, "Log Scale"),
    ):
        ax.plot(epochs, train_loss, lw=1.8, label="Training MSE (normalized)")
        ax.plot(epochs, val_loss, lw=1.8, label="Validation MSE (normalized)")
        ax.axvline(
            best_epoch,
            color="crimson",
            ls="--",
            lw=1.3,
            label=f"Best val epoch = {best_epoch} ({best_val_loss:.6f})",
        )
        ax.scatter([best_epoch], [best_val_loss], color="crimson", zorder=5, s=40)
        if use_log:
            ax.set_yscale("log")
        ax.set_title(f"Baseline Training vs Validation MSE ({subtitle})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Normalized-Target MSE")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

    fig.suptitle("BaselineFNN Training History (200 Epochs, Normalized Target)", fontsize=13)
    return _save_fig(fig, out_dir, "training_validation_loss.png")


def generate_all_baseline_visualizations(
    config: BaselineVisualizationConfig = BaselineVisualizationConfig(),
) -> dict[str, Any]:
    """Generate all 10 baseline evaluation visualizations from existing artifacts."""
    ref_df = _load_and_validate_csv(
        config.predictions_csv,
        (
            "sample_index",
            "x",
            "y",
            "time",
            "temperature_analytical_K",
            "temperature_predicted_K",
            "absolute_error_K",
            "signed_error_K",
        ),
    )
    timewise_df = _load_and_validate_csv(
        config.timewise_csv,
        ("time_s", "n_points", "mae_K", "rmse_K", "max_abs_error_K", "mean_signed_error_K"),
    )
    history_df = _load_and_validate_csv(
        config.history_csv,
        ("epoch", "train_loss", "val_loss"),
    )

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshot_paths = _plot_snapshot_comparisons(ref_df, out_dir)
    spatial_err_path = _plot_spatial_error_heatmaps(ref_df, out_dir)
    timewise_path = _plot_timewise_errors(timewise_df, out_dir)
    dist_path = _plot_temperature_distributions(ref_df, out_dir)
    scatter_path = _plot_analytical_vs_predicted_scatter(ref_df, out_dir)
    history_path = _plot_training_history(history_df, config.history_json, out_dir)

    all_paths = [
        *snapshot_paths,
        spatial_err_path,
        timewise_path,
        dist_path,
        scatter_path,
        history_path,
    ]
    return {
        "output_dir": str(out_dir),
        "n_figures_generated": len(all_paths),
        "figures": [str(p) for p in all_paths],
    }


if __name__ == "__main__":
    summary = generate_all_baseline_visualizations()
    print(json.dumps(summary, indent=2))
