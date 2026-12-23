"""Neural network and PINN model definitions for AeroTwin."""

from __future__ import annotations

from typing import Any

__all__ = [
    "BaselineFNN",
    "BaselineModelConfig",
    "BaselineTrainingConfig",
    "load_baseline_checkpoint",
    "resolve_device",
    "set_reproducibility_seed",
    "train_baseline_model",
]

_MODEL_EXPORTS = {"BaselineFNN", "BaselineModelConfig"}
_TRAINER_EXPORTS = {
    "BaselineTrainingConfig",
    "load_baseline_checkpoint",
    "resolve_device",
    "set_reproducibility_seed",
    "train_baseline_model",
}


def __getattr__(name: str) -> Any:
    if name in _MODEL_EXPORTS:
        from src.models import baseline_model

        return getattr(baseline_model, name)
    if name in _TRAINER_EXPORTS:
        from src.models import baseline_trainer

        return getattr(baseline_trainer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
