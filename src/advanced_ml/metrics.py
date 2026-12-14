"""Evaluation metrics, calibration (ECE), Wilson CIs, threshold tuning, and permutation importance."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CalibrationResult:
    """Expected Calibration Error and per-bin reliability summary."""

    ece: float
    bin_edges: np.ndarray
    bin_accuracies: np.ndarray
    bin_confidences: np.ndarray
    bin_counts: np.ndarray


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
) -> CalibrationResult:
    """Compute top-label Expected Calibration Error (ECE) with uniform confidence bins."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs, dtype=float)
    if p_arr.ndim == 1:
        confidences = np.where(p_arr >= 0.5, p_arr, 1.0 - p_arr)
        preds = (p_arr >= 0.5).astype(int)
    else:
        confidences = np.max(p_arr, axis=1)
        preds = np.argmax(p_arr, axis=1)

    correct = (preds == y_arr).astype(float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_accs = np.zeros(n_bins, dtype=float)
    bin_confs = np.zeros(n_bins, dtype=float)
    bin_counts = np.zeros(n_bins, dtype=int)

    n = len(y_arr)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(mask))
        bin_counts[i] = cnt
        if cnt > 0:
            acc = float(np.mean(correct[mask]))
            conf = float(np.mean(confidences[mask]))
            bin_accs[i] = acc
            bin_confs[i] = conf
            ece += (cnt / n) * abs(acc - conf)

    return CalibrationResult(
        ece=float(ece),
        bin_edges=bin_edges,
        bin_accuracies=bin_accs,
        bin_confidences=bin_confs,
        bin_counts=bin_counts,
    )


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Wilson score confidence interval (point_estimate, lower, upper) for k/n."""
    if n <= 0:
        raise ValueError("n must be positive.")
    if k < 0 or k > n:
        raise ValueError("k must satisfy 0 <= k <= n.")
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2.0 * n)) / denom
    half_width = (z * np.sqrt((p * (1.0 - p) + (z**2) / (4.0 * n)) / n)) / denom
    return float(p), float(max(0.0, center - half_width)), float(min(1.0, center + half_width))


def sensitivity_specificity_curve(
    y_true: np.ndarray,
    scores: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute sensitivity (TPR), specificity (TNR), balanced accuracy, F1, and Youden's J."""
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(scores, dtype=float)
    if thresholds is None:
        uniq = np.unique(s_arr)
        thresholds = np.linspace(float(np.min(uniq)), float(np.max(uniq)), 101)

    rows = []
    for t in thresholds:
        pred = (s_arr >= t).astype(int)
        tp = int(np.sum((pred == 1) & (y_arr == 1)))
        tn = int(np.sum((pred == 0) & (y_arr == 0)))
        fp = int(np.sum((pred == 1) & (y_arr == 0)))
        fn = int(np.sum((pred == 0) & (y_arr == 1)))
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * prec * sens / (prec + sens)) if (prec + sens) > 0 else 0.0
        bal_acc = 0.5 * (sens + spec)
        youden_j = sens + spec - 1.0
        rows.append(
            {
                "threshold": float(t),
                "sensitivity": float(sens),
                "specificity": float(spec),
                "balanced_accuracy": float(bal_acc),
                "f1": float(f1),
                "youden_j": float(youden_j),
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
            }
        )
    return pd.DataFrame(rows)


def select_best_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    metric: str = "youden_j",
    thresholds: np.ndarray | None = None,
) -> tuple[float, pd.DataFrame]:
    """Select decision threshold strictly on validation scores."""
    curve = sensitivity_specificity_curve(y_true, scores, thresholds=thresholds)
    if metric not in curve.columns:
        raise ValueError(f"Unknown threshold selection metric: {metric}")
    best_idx = int(curve[metric].idxmax())
    return float(curve.loc[best_idx, "threshold"]), curve


def ensemble_prediction_intervals(
    member_preds: np.ndarray,
    y_true: np.ndarray | None = None,
    z_multiplier: float = 1.96,
) -> dict[str, np.ndarray | float]:
    """Compute ensemble mean, member spread std, and prediction intervals [mean +/- z*std].

    member_preds shape: (n_members, n_samples).
    """
    preds = np.asarray(member_preds, dtype=float)
    if preds.ndim != 2 or preds.shape[0] < 2:
        raise ValueError("member_preds must have shape (n_members >= 2, n_samples).")
    mean = np.mean(preds, axis=0)
    std = np.std(preds, axis=0, ddof=1)
    lower = mean - z_multiplier * std
    upper = mean + z_multiplier * std
    out: dict[str, np.ndarray | float] = {
        "mean": mean,
        "std": std,
        "lower": lower,
        "upper": upper,
        "mean_width": float(np.mean(upper - lower)),
    }
    if y_true is not None:
        y_arr = np.asarray(y_true, dtype=float)
        covered = (y_arr >= lower) & (y_arr <= upper)
        out["coverage"] = float(np.mean(covered))
    return out


def split_conformal_intervals(
    y_val: np.ndarray,
    val_pred: np.ndarray,
    test_pred: np.ndarray,
    y_test: np.ndarray | None = None,
    alpha: float = 0.05,
) -> dict[str, np.ndarray | float]:
    """Finite-sample split-conformal prediction intervals calibrated strictly on validation.

    Uses the finite-sample conformal quantile level ceil((n_val + 1) * (1 - alpha)) / n_val
    (Lei et al., 2018; Vovk et al., 2005) under an exchangeability assumption.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1).")
    cal_residuals = np.abs(np.asarray(y_val, dtype=float) - np.asarray(val_pred, dtype=float))
    n_cal = len(cal_residuals)
    if n_cal < 1:
        raise ValueError("Validation calibration set must be non-empty.")
    q_level = min(1.0, float(np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal))
    q_hat = float(np.quantile(cal_residuals, q_level, method="higher"))

    tp = np.asarray(test_pred, dtype=float)
    lower = tp - q_hat
    upper = tp + q_hat
    out: dict[str, np.ndarray | float] = {
        "alpha": float(alpha),
        "q_level": q_level,
        "q_hat": q_hat,
        "lower": lower,
        "upper": upper,
        "mean_width": float(np.mean(upper - lower)),
    }
    if y_test is not None:
        yt = np.asarray(y_test, dtype=float)
        out["coverage"] = float(np.mean((yt >= lower) & (yt <= upper)))
    return out


def permutation_importance_fn(
    score_fn: Callable[[np.ndarray, np.ndarray], float],
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Model-agnostic validation permutation importance (higher = more important).

    Assumes `score_fn(X, y)` returns a higher-is-better scalar metric (e.g. Macro-F1 or -RMSE).
    """
    rng = np.random.default_rng(seed)
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y)
    baseline = float(score_fn(X_arr, y_arr))

    rows = []
    for col_idx, name in enumerate(feature_names):
        drops = np.empty(n_repeats, dtype=float)
        for r in range(n_repeats):
            X_perm = X_arr.copy()
            X_perm[:, col_idx] = rng.permutation(X_perm[:, col_idx])
            drops[r] = baseline - float(score_fn(X_perm, y_arr))
        rows.append(
            {
                "feature": name,
                "importance_mean": float(np.mean(drops)),
                "importance_std": float(np.std(drops, ddof=1)) if n_repeats > 1 else 0.0,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
