"""Core modules for ADVANCED-ML-PLUS-PLUS.

Strict experimental discipline:
- No cross-validation anywhere.
- Validation-only model, hyperparameter, and threshold selection.
- Fit-on-train-only preprocessing and scaling.
- Single test evaluation at the end.
"""

from .features import (
    ConcreteFeatureEngineer,
    DryBeanFeatureEngineer,
    FitOnTrainPreprocessor,
)
from .metrics import (
    ensemble_prediction_intervals,
    expected_calibration_error,
    permutation_importance_fn,
    select_best_threshold,
    sensitivity_specificity_curve,
    wilson_ci,
)
from .splits import (
    quintile_stratified_60_20_20_split,
    set_seed,
    stratified_60_20_20_split,
    stratified_subsample_indices,
)

__all__ = [
    "ConcreteFeatureEngineer",
    "DryBeanFeatureEngineer",
    "FitOnTrainPreprocessor",
    "ensemble_prediction_intervals",
    "expected_calibration_error",
    "permutation_importance_fn",
    "quintile_stratified_60_20_20_split",
    "select_best_threshold",
    "sensitivity_specificity_curve",
    "set_seed",
    "stratified_60_20_20_split",
    "stratified_subsample_indices",
    "wilson_ci",
]
