"""Pytest validation suite for AeroTwin 2D transient heat-transfer model."""

from __future__ import annotations

import numpy as np
import pytest

from src.physics import (
    DEFAULT_HEAT_TRANSFER_CONFIG,
    HeatTransferConfig,
    analytical_temperature,
    boundary_temperature,
    initial_temperature,
)


def test_initial_condition_matches_analytical_at_t_zero() -> None:
    """Test 1: At t = 0, analytical_temperature must match initial_temperature."""
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    x = np.linspace(0.0, cfg.Lx, 21)
    y = np.linspace(0.0, cfg.Ly, 21)
    xx, yy = np.meshgrid(x, y, indexing="ij")

    expected = initial_temperature(xx, yy, config=cfg)
    actual = analytical_temperature(xx, yy, 0.0, config=cfg)

    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
    center_t0 = analytical_temperature(cfg.Lx / 2.0, cfg.Ly / 2.0, 0.0, config=cfg)
    assert center_t0 == pytest.approx(cfg.Tb + cfg.delta_T, rel=1e-13, abs=1e-13)


@pytest.mark.parametrize(
    "edge,coord_value",
    [
        ("left", 0.0),
        ("right", DEFAULT_HEAT_TRANSFER_CONFIG.Lx),
    ],
)
def test_x_boundaries_equal_base_temperature(edge: str, coord_value: float) -> None:
    """Tests 2 & 3: Left (x=0) and right (x=Lx) boundaries remain at Tb for all y, t."""
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    y = np.linspace(0.0, cfg.Ly, 25)[:, None]
    t = np.linspace(0.0, cfg.t_max, 15)[None, :]

    temp = analytical_temperature(coord_value, y, t, config=cfg)
    expected = np.full_like(temp, boundary_temperature(cfg))
    np.testing.assert_allclose(temp, expected, rtol=1e-12, atol=1e-12, err_msg=f"Failed on {edge} edge")


@pytest.mark.parametrize(
    "edge,coord_value",
    [
        ("bottom", 0.0),
        ("top", DEFAULT_HEAT_TRANSFER_CONFIG.Ly),
    ],
)
def test_y_boundaries_equal_base_temperature(edge: str, coord_value: float) -> None:
    """Tests 4 & 5: Bottom (y=0) and top (y=Ly) boundaries remain at Tb for all x, t."""
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    x = np.linspace(0.0, cfg.Lx, 25)[:, None]
    t = np.linspace(0.0, cfg.t_max, 15)[None, :]

    temp = analytical_temperature(x, coord_value, t, config=cfg)
    expected = np.full_like(temp, boundary_temperature(cfg))
    np.testing.assert_allclose(temp, expected, rtol=1e-12, atol=1e-12, err_msg=f"Failed on {edge} edge")


def test_center_temperature_decreases_over_time() -> None:
    """Test 6: At the domain center, temperature strictly decreases over time."""
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    times = np.linspace(0.0, cfg.t_max, 21)
    temps = analytical_temperature(cfg.Lx / 2.0, cfg.Ly / 2.0, times, config=cfg)

    assert isinstance(temps, np.ndarray)
    assert np.all(np.diff(temps) < 0.0)
    assert temps[0] == pytest.approx(cfg.Tb + cfg.delta_T, rel=1e-13, abs=1e-13)
    assert temps[-1] > cfg.Tb


def test_temperature_physical_validity() -> None:
    """Test 7: Temperature remains finite and within [Tb, Tb + delta_T] across domain."""
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    x = np.linspace(0.0, cfg.Lx, 31)[:, None, None]
    y = np.linspace(0.0, cfg.Ly, 31)[None, :, None]
    t = np.linspace(0.0, cfg.t_max, 11)[None, None, :]

    temp = analytical_temperature(x, y, t, config=cfg)

    assert isinstance(temp, np.ndarray)
    assert temp.shape == (31, 31, 11)
    assert np.all(np.isfinite(temp))
    assert np.all(temp >= cfg.Tb - 1e-12)
    assert np.all(temp <= cfg.Tb + cfg.delta_T + 1e-12)


def test_analytical_pde_consistency_finite_differences() -> None:
    """Test 8: Verify dT/dt ≈ alpha * (d2T/dx2 + d2T/dy2) on interior points."""
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    dx = 1e-5
    dy = 1e-5
    dt = 1e-4

    # Strictly interior space-time grid away from boundaries and t endpoints
    x = np.linspace(0.15 * cfg.Lx, 0.85 * cfg.Lx, 8)[:, None, None]
    y = np.linspace(0.15 * cfg.Ly, 0.85 * cfg.Ly, 8)[None, :, None]
    t = np.linspace(0.1, cfg.t_max - 0.1, 6)[None, None, :]

    t_center = analytical_temperature(x, y, t, config=cfg)
    dT_dt = (
        analytical_temperature(x, y, t + dt, config=cfg)
        - analytical_temperature(x, y, t - dt, config=cfg)
    ) / (2.0 * dt)

    d2T_dx2 = (
        analytical_temperature(x + dx, y, t, config=cfg)
        - 2.0 * t_center
        + analytical_temperature(x - dx, y, t, config=cfg)
    ) / (dx**2)

    d2T_dy2 = (
        analytical_temperature(x, y + dy, t, config=cfg)
        - 2.0 * t_center
        + analytical_temperature(x, y - dy, t, config=cfg)
    ) / (dy**2)

    rhs = cfg.alpha * (d2T_dx2 + d2T_dy2)
    np.testing.assert_allclose(dT_dt, rhs, rtol=1e-4, atol=1e-3)


def test_scalar_and_broadcasting_behavior() -> None:
    """Verify scalar inputs return float and arrays broadcast as expected."""
    cfg = DEFAULT_HEAT_TRANSFER_CONFIG
    scalar_val = analytical_temperature(0.005, 0.005, 0.5, config=cfg)
    assert isinstance(scalar_val, float)

    init_scalar = initial_temperature(0.005, 0.005, config=cfg)
    assert isinstance(init_scalar, float)

    x_vec = np.array([0.002, 0.005, 0.008])[:, None]
    y_vec = np.array([0.003, 0.006])[None, :]
    out = analytical_temperature(x_vec, y_vec, 0.25, config=cfg)
    assert isinstance(out, np.ndarray)
    assert out.shape == (3, 2)


@pytest.mark.parametrize(
    "x,y,t",
    [
        (-1e-6, 0.005, 0.5),
        (0.011, 0.005, 0.5),
        (0.005, -1e-6, 0.5),
        (0.005, 0.011, 0.5),
        (0.005, 0.005, -0.01),
        (0.005, 0.005, 2.01),
        (np.nan, 0.005, 0.5),
        (0.005, np.inf, 0.5),
        (0.005, 0.005, np.nan),
        (np.array([]), 0.005, 0.5),
    ],
)
def test_invalid_inputs_raise_value_error(x, y, t) -> None:
    """Verify out-of-domain, non-finite, and empty inputs fail with ValueError."""
    with pytest.raises(ValueError):
        analytical_temperature(x, y, t)


def test_invalid_types_and_config_rejected() -> None:
    """Verify non-numeric types and invalid configuration values are rejected."""
    with pytest.raises(TypeError):
        analytical_temperature(True, 0.005, 0.5)

    with pytest.raises(ValueError):
        HeatTransferConfig(Lx=0.0)

    with pytest.raises(ValueError):
        HeatTransferConfig(alpha=-1e-5)

    with pytest.raises(ValueError):
        HeatTransferConfig(Tb=300.0, delta_T=-350.0)
