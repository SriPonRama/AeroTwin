"""Neural network and PINN model definitions for AeroTwin."""

from __future__ import annotations

from typing import Any

__all__ = [
    "AnalyticalReferenceEvalConfig",
    "BaselineEvaluationConfig",
    "BaselineFNN",
    "BaselineModelConfig",
    "BaselineTrainingConfig",
    "PINNLossBreakdown",
    "PINNLossWeights",
    "PINNModel",
    "PINNModelConfig",
    "classify_boundary_points",
    "compute_boundary_condition_loss",
    "compute_initial_condition_loss",
    "compute_pde_loss",
    "compute_regression_metrics",
    "compute_sensor_data_loss",
    "compute_total_pinn_loss",
    "evaluate_against_analytical_reference",
    "evaluate_baseline_model",
    "load_and_validate_reference_dataset",
    "load_baseline_checkpoint",
    "load_pinn_sensor_training_tensors",
    "resolve_device",
    "set_reproducibility_seed",
    "train_baseline_model",
]

_MODEL_EXPORTS = {"BaselineFNN", "BaselineModelConfig"}
_PINN_MODEL_EXPORTS = {"PINNModel", "PINNModelConfig"}
_PINN_LOSS_EXPORTS = {
    "PINNLossBreakdown",
    "PINNLossWeights",
    "compute_boundary_condition_loss",
    "compute_initial_condition_loss",
    "compute_pde_loss",
    "compute_sensor_data_loss",
    "compute_total_pinn_loss",
    "load_pinn_sensor_training_tensors",
}
_TRAINER_EXPORTS = {
    "BaselineTrainingConfig",
    "load_baseline_checkpoint",
    "resolve_device",
    "set_reproducibility_seed",
    "train_baseline_model",
}
_EVALUATOR_EXPORTS = {
    "BaselineEvaluationConfig",
    "compute_regression_metrics",
    "evaluate_baseline_model",
}
_ANALYTICAL_EVAL_EXPORTS = {
    "AnalyticalReferenceEvalConfig",
    "classify_boundary_points",
    "evaluate_against_analytical_reference",
    "load_and_validate_reference_dataset",
}


def __getattr__(name: str) -> Any:
    if name in _MODEL_EXPORTS:
        from src.models import baseline_model

        return getattr(baseline_model, name)
    if name in _PINN_MODEL_EXPORTS:
        from src.models import pinn_model

        return getattr(pinn_model, name)
    if name in _PINN_LOSS_EXPORTS:
        from src.models import pinn_losses

        return getattr(pinn_losses, name)
    if name in _TRAINER_EXPORTS:
        from src.models import baseline_trainer

        return getattr(baseline_trainer, name)
    if name in _EVALUATOR_EXPORTS:
        from src.models import baseline_evaluator

        return getattr(baseline_evaluator, name)
    if name in _ANALYTICAL_EVAL_EXPORTS:
        from src.models import analytical_reference_evaluator

        return getattr(analytical_reference_evaluator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
