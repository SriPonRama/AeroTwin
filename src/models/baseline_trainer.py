"""Reproducible training pipeline for AeroTwin's conventional BaselineFNN."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data_processing.data_loader import load_model_ready_data
from src.models.baseline_model import BaselineFNN, _validate_hidden_dims, _validate_positive_int


@dataclass(frozen=True)
class BaselineTrainingConfig:
    """Configuration for conventional supervised training of BaselineFNN.

    Attributes:
        processed_dir: Directory containing train_processed.csv,
            validation_processed.csv, and preprocessing_metadata.json.
        output_dir: Destination directory for checkpoint and history files.
        learning_rate: Adam optimizer learning rate.
        epochs: Fixed number of training epochs.
        batch_size: Mini-batch size for training and validation DataLoaders.
        random_seed: Deterministic seed for Python, NumPy, PyTorch, and DataLoader.
        device: Explicit PyTorch device string (e.g., ``"cpu"`` or ``"cuda"``),
            or ``None`` to auto-select CUDA when available and CPU otherwise.
        hidden_dims: Hidden layer widths passed to ``BaselineFNN``.
        checkpoint_filename: Filename for saved PyTorch checkpoint under output_dir.
        history_csv_filename: Filename for CSV training history under output_dir.
        history_json_filename: Filename for JSON summary and history under output_dir.
    """

    processed_dir: Path | str = Path("data/processed")
    output_dir: Path | str = Path("results/baseline")
    learning_rate: float = 0.001
    epochs: int = 200
    batch_size: int = 64
    random_seed: int = 42
    device: str | None = None
    hidden_dims: tuple[int, ...] = (64, 64, 64)
    checkpoint_filename: str = "baseline_model.pt"
    history_csv_filename: str = "training_history.csv"
    history_json_filename: str = "training_history.json"

    def __post_init__(self) -> None:
        """Validate training hyperparameters and architecture settings."""
        if isinstance(self.learning_rate, bool) or not isinstance(self.learning_rate, (int, float)):
            raise TypeError(f"learning_rate must be a real number, got {type(self.learning_rate).__name__}.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be finite and strictly positive, got {self.learning_rate}.")

        _validate_positive_int(self.epochs, "epochs")
        _validate_positive_int(self.batch_size, "batch_size")

        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int):
            raise TypeError(f"random_seed must be an integer, got {type(self.random_seed).__name__}.")
        if self.random_seed < 0:
            raise ValueError(f"random_seed must be non-negative, got {self.random_seed}.")

        if self.device is not None and not isinstance(self.device, str):
            raise TypeError(f"device must be a string or None, got {type(self.device).__name__}.")

        if isinstance(self.hidden_dims, Sequence) and not isinstance(self.hidden_dims, (str, bytes)):
            validated_hidden = _validate_hidden_dims(self.hidden_dims)
        else:
            raise TypeError("hidden_dims must be a sequence of positive integers.")

        object.__setattr__(self, "learning_rate", float(self.learning_rate))
        object.__setattr__(self, "hidden_dims", validated_hidden)
        object.__setattr__(self, "processed_dir", Path(self.processed_dir))
        object.__setattr__(self, "output_dir", Path(self.output_dir))


def resolve_device(requested_device: str | None = None) -> torch.device:
    """Resolve auto-selected or explicit compute device with availability checks."""
    if requested_device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stripped = requested_device.strip()
    if not stripped:
        raise ValueError("device string must not be empty.")

    try:
        device = torch.device(stripped)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Invalid PyTorch device specification: {requested_device!r}.") from exc

    if device.type == "cpu":
        return device

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested device {requested_device!r} is unavailable because CUDA is not available."
            )
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested CUDA device index {device.index} is unavailable "
                f"(device_count={torch.cuda.device_count()})."
            )
        return device

    raise RuntimeError(f"Unsupported or unavailable device type requested: {requested_device!r}.")


def set_reproducibility_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds for deterministic training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _evaluate_mse(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, ...]],
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Compute sample-weighted average MSE loss over a DataLoader in eval mode."""
    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            batch_count = int(batch_x.size(0))
            total_loss += float(loss.item()) * batch_count
            total_samples += batch_count

    if total_samples == 0:
        raise ValueError("Validation DataLoader contains zero samples.")

    avg_loss = total_loss / total_samples
    if not math.isfinite(avg_loss):
        raise RuntimeError(f"Non-finite validation loss encountered: {avg_loss}")
    return avg_loss


def load_baseline_checkpoint(
    checkpoint_path: Path | str,
    device: str | None = None,
    use_best_weights: bool = False,
) -> tuple[BaselineFNN, dict[str, Any]]:
    """Reconstruct a BaselineFNN model and metadata from a saved checkpoint."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Baseline checkpoint not found: {ckpt_file}")

    target_device = resolve_device(device)
    payload: dict[str, Any] = torch.load(ckpt_file, map_location=target_device, weights_only=True)

    model_cfg = payload["model_config"]
    model = BaselineFNN(
        input_dim=int(model_cfg["input_dim"]),
        hidden_dims=tuple(int(w) for w in model_cfg["hidden_dims"]),
        output_dim=int(model_cfg["output_dim"]),
    ).to(target_device)

    state_key = "best_model_state_dict" if use_best_weights and "best_model_state_dict" in payload else "model_state_dict"
    model.load_state_dict(payload[state_key])
    model.eval()
    return model, payload


def train_baseline_model(config: BaselineTrainingConfig = BaselineTrainingConfig()) -> dict[str, Any]:
    """Train BaselineFNN on processed sensor data using MSE loss and Adam optimizer.

    Loads ``train_processed.csv`` and ``validation_processed.csv`` via
    ``load_model_ready_data`` without refitting scalers or using exact analytical
    temperatures. Saves the trained checkpoint and epoch-by-epoch training history
    under ``config.output_dir``.
    """
    device = resolve_device(config.device)
    set_reproducibility_seed(config.random_seed)

    data = load_model_ready_data(config.processed_dir)
    tensors = data.as_torch_tensors(device="cpu")

    train_dataset = TensorDataset(tensors["X_train"], tensors["y_train"])
    val_dataset = TensorDataset(tensors["X_val"], tensors["y_val"])

    dl_generator = torch.Generator()
    dl_generator.manual_seed(config.random_seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=dl_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
    )

    input_dim = int(tensors["X_train"].shape[1])
    output_dim = int(tensors["y_train"].shape[1])
    model = BaselineFNN(
        input_dim=input_dim,
        hidden_dims=config.hidden_dims,
        output_dim=output_dim,
    ).to(device)

    criterion = nn.MSELoss(reduction="mean")
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    history: list[dict[str, float | int]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] = {}

    start_time = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        total_train_samples = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()

            batch_count = int(batch_x.size(0))
            batch_loss = float(loss.item())
            if not math.isfinite(batch_loss):
                raise RuntimeError(f"Non-finite training loss encountered at epoch {epoch}: {batch_loss}")
            running_loss += batch_loss * batch_count
            total_train_samples += batch_count

        avg_train_loss = running_loss / total_train_samples
        avg_val_loss = _evaluate_mse(model, val_loader, criterion, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
            }
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    duration_seconds = time.perf_counter() - start_time

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = out_dir / config.checkpoint_filename
    history_csv_path = out_dir / config.history_csv_filename
    history_json_path = out_dir / config.history_json_filename

    summary: dict[str, Any] = {
        "model_architecture": {
            "class": "BaselineFNN",
            "input_dim": input_dim,
            "hidden_dims": list(config.hidden_dims),
            "output_dim": output_dim,
            "trainable_parameters": model.count_parameters(),
        },
        "data_shapes": {
            "X_train": list(data.X_train.shape),
            "y_train": list(data.y_train.shape),
            "X_val": list(data.X_val.shape),
            "y_val": list(data.y_val.shape),
            "feature_columns": list(data.feature_columns),
            "target_column": data.target_column,
        },
        "training_config": {
            "processed_dir": str(config.processed_dir),
            "output_dir": str(out_dir),
            "optimizer": "Adam",
            "loss_function": "MSELoss",
            "learning_rate": config.learning_rate,
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "random_seed": config.random_seed,
            "device": str(device),
        },
        "metrics": {
            "initial_train_loss": float(history[0]["train_loss"]),
            "final_train_loss": float(history[-1]["train_loss"]),
            "initial_val_loss": float(history[0]["val_loss"]),
            "final_val_loss": float(history[-1]["val_loss"]),
            "best_val_loss": float(best_val_loss),
            "best_epoch": int(best_epoch),
            "epochs_completed": len(history),
            "duration_seconds": float(duration_seconds),
            "device_used": str(device),
        },
        "artifacts": {
            "checkpoint_path": str(checkpoint_path),
            "history_csv_path": str(history_csv_path),
            "history_json_path": str(history_json_path),
        },
    }

    checkpoint_payload = {
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "best_model_state_dict": best_state_dict,
        "model_config": {
            "input_dim": input_dim,
            "hidden_dims": list(config.hidden_dims),
            "output_dim": output_dim,
        },
        "training_config": summary["training_config"],
        "data_columns": {
            "feature_columns": list(data.feature_columns),
            "target_column": data.target_column,
        },
        "metrics": summary["metrics"],
    }
    torch.save(checkpoint_payload, checkpoint_path)

    pd.DataFrame(history).to_csv(history_csv_path, index=False)

    history_json_payload = {
        **summary,
        "history": history,
    }
    history_json_path.write_text(json.dumps(history_json_payload, indent=2) + "\n", encoding="utf-8")

    return summary


if __name__ == "__main__":
    result = train_baseline_model()
    print(json.dumps(result, indent=2))
