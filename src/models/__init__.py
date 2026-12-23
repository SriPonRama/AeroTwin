"""Neural network and PINN model definitions for AeroTwin."""

from __future__ import annotations

from typing import Any

__all__ = [
    "AnalyticalReferenceEvalConfig",
    "BaselineEvaluationConfig",
    "BaselineFNN",
    "BaselineModelConfig",
    "BaselineTrainingConfig",
    "classify_boundary_points",
    "compute_regression_metrics",
    "evaluate_against_analytical_reference",
    "evaluate_baseline_model",
    "load_and_validate_reference_dataset",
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
