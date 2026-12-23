"""Unit and integration tests for AeroTwin's baseline training pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest
import torch

from src.data_processing import load_model_ready_data
from src.models import (
    BaselineFNN,
    BaselineTrainingConfig,
    load_baseline_checkpoint,
    resolve_device,
    set_reproducibility_seed,
    train_baseline_model,
)


def test_training_config_defaults_and_validation() -> None:
    """Checks 1 & 9: Verify default hyperparameters and invalid config rejection."""
    cfg = BaselineTrainingConfig()
    assert cfg.learning_rate == 0.001
    assert cfg.epochs == 200
    assert cfg.batch_size == 64
    assert cfg.random_seed == 42
    assert cfg.device is None
    assert cfg.hidden_dims == (64, 64, 64)

    with pytest.raises(ValueError):
        BaselineTrainingConfig(learning_rate=0.0)
    with pytest.raises(ValueError):
        BaselineTrainingConfig(learning_rate=-1e-3)
    with pytest.raises(ValueError):
        BaselineTrainingConfig(epochs=0)
    with pytest.raises(ValueError):
        BaselineTrainingConfig(batch_size=-4)
    with pytest.raises(ValueError):
        BaselineTrainingConfig(random_seed=-1)
    with pytest.raises(TypeError):
        BaselineTrainingConfig(epochs=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        BaselineTrainingConfig(device=123)  # type: ignore[arg-type]


def test_unavailable_and_invalid_device_handling() -> None:
    """Check 10: Explicit unavailable or malformed device specs raise clear errors."""
    cpu_dev = resolve_device("cpu")
    assert cpu_dev == torch.device("cpu")

    auto_dev = resolve_device(None)
    assert auto_dev.type in ("cpu", "cuda")

    with pytest.raises(ValueError):
        resolve_device("")
    with pytest.raises(ValueError):
        resolve_device("invalid_device_xyz")

    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            resolve_device("cuda")
    else:
        with pytest.raises(RuntimeError, match="unavailable"):
            resolve_device(f"cuda:{torch.cuda.device_count() + 5}")


def test_one_epoch_smoke_test_loads_data_and_saves_artifacts(tmp_path: Path) -> None:
    """Checks 2, 3, 4, 5 & 6: 1-epoch training smoke test with finite losses and checkpoint."""
    cfg = BaselineTrainingConfig(
        processed_dir=Path("data/processed"),
        output_dir=tmp_path / "baseline_smoke",
        epochs=1,
        batch_size=64,
        random_seed=42,
        device="cpu",
    )
    summary = train_baseline_model(cfg)

    assert summary["data_shapes"]["X_train"] == [500, 3]
    assert summary["data_shapes"]["y_train"] == [500, 1]
    assert summary["data_shapes"]["X_val"] == [100, 3]
    assert summary["data_shapes"]["y_val"] == [100, 1]
    assert summary["data_shapes"]["feature_columns"] == ["x_scaled", "y_scaled", "time_scaled"]
    assert summary["data_shapes"]["target_column"] == "temperature_scaled"
    assert summary["metrics"]["epochs_completed"] == 1
    assert summary["metrics"]["best_epoch"] == 1
    assert math.isfinite(summary["metrics"]["initial_train_loss"])
    assert math.isfinite(summary["metrics"]["initial_val_loss"])

    ckpt_path = Path(summary["artifacts"]["checkpoint_path"])
    csv_path = Path(summary["artifacts"]["history_csv_path"])
    json_path = Path(summary["artifacts"]["history_json_path"])
    assert ckpt_path.exists()
    assert csv_path.exists()
    assert json_path.exists()

    hist_df = pd.read_csv(csv_path)
    assert list(hist_df.columns) == ["epoch", "train_loss", "val_loss"]
    assert len(hist_df) == 1

    hist_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(hist_json["history"]) == 1

    loaded_model, payload = load_baseline_checkpoint(ckpt_path, device="cpu")
    assert isinstance(loaded_model, BaselineFNN)
    assert payload["model_config"] == {"input_dim": 3, "hidden_dims": [64, 64, 64], "output_dim": 1}

    data = load_model_ready_data("data/processed")
    x_val_tensor = data.as_torch_tensors("cpu")["X_val"]
    with torch.no_grad():
        preds = loaded_model(x_val_tensor)
    assert preds.shape == (100, 1)
    assert torch.all(torch.isfinite(preds))


def test_parameters_update_and_history_lengths_match_epochs(tmp_path: Path) -> None:
    """Checks 4, 5 & 7: Model weights actually update and history records every epoch."""
    set_reproducibility_seed(42)
    initial_model = BaselineFNN()
    initial_weights = {k: v.detach().clone() for k, v in initial_model.state_dict().items()}

    cfg = BaselineTrainingConfig(
        output_dir=tmp_path / "baseline_3ep",
        epochs=3,
        batch_size=64,
        random_seed=42,
        device="cpu",
    )
    summary = train_baseline_model(cfg)
    assert summary["metrics"]["epochs_completed"] == 3

    hist_df = pd.read_csv(summary["artifacts"]["history_csv_path"])
    assert len(hist_df) == 3
    assert hist_df["epoch"].tolist() == [1, 2, 3]
    assert hist_df["train_loss"].map(math.isfinite).all()
    assert hist_df["val_loss"].map(math.isfinite).all()

    trained_model, _ = load_baseline_checkpoint(summary["artifacts"]["checkpoint_path"], device="cpu")
    changed = any(
        not torch.equal(initial_weights[name], param.detach())
        for name, param in trained_model.state_dict().items()
    )
    assert changed is True


def test_reproducibility_with_same_seed_on_same_device(tmp_path: Path) -> None:
    """Check 8: Identical seed and device produce identical losses and trained weights."""
    run_a = train_baseline_model(
        BaselineTrainingConfig(
            output_dir=tmp_path / "run_a",
            epochs=3,
            batch_size=64,
            random_seed=123,
            device="cpu",
        )
    )
    run_b = train_baseline_model(
        BaselineTrainingConfig(
            output_dir=tmp_path / "run_b",
            epochs=3,
            batch_size=64,
            random_seed=123,
            device="cpu",
        )
    )

    hist_a = pd.read_csv(run_a["artifacts"]["history_csv_path"])
    hist_b = pd.read_csv(run_b["artifacts"]["history_csv_path"])
    pd.testing.assert_frame_equal(hist_a, hist_b)

    model_a, _ = load_baseline_checkpoint(run_a["artifacts"]["checkpoint_path"], device="cpu")
    model_b, _ = load_baseline_checkpoint(run_b["artifacts"]["checkpoint_path"], device="cpu")
    for key in model_a.state_dict():
        assert torch.equal(model_a.state_dict()[key], model_b.state_dict()[key])
