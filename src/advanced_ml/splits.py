"""Deterministic seeding and 60/20/20 stratified data splits (no cross-validation)."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class SplitIndices:
    """Disjoint train/validation/test index arrays."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def stratified_60_20_20_split(
    y: np.ndarray | pd.Series,
    seed: int = 42,
) -> SplitIndices:
    """Create a disjoint 60/20/20 stratified split using two holdout splits.

    Never uses cross-validation. Test (20%) is carved out first; the remaining 80%
    is split 75/25 into train (60%) and validation (20%).
    """
    y_arr = np.asarray(y)
    idx = np.arange(len(y_arr))
    train_val_idx, test_idx = train_test_split(
        idx,
        test_size=0.20,
        random_state=seed,
        stratify=y_arr,
    )
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=0.25,
        random_state=seed,
        stratify=y_arr[train_val_idx],
    )
    return SplitIndices(
        train=np.sort(train_idx),
        val=np.sort(val_idx),
        test=np.sort(test_idx),
    )


def quintile_stratified_60_20_20_split(
    y_continuous: np.ndarray | pd.Series,
    n_bins: int = 5,
    seed: int = 42,
) -> SplitIndices:
    """Create a 60/20/20 split stratified by target quintiles (for Concrete regression)."""
    y_arr = np.asarray(y_continuous, dtype=float)
    bins = pd.qcut(y_arr, q=n_bins, labels=False, duplicates="drop")
    return stratified_60_20_20_split(np.asarray(bins), seed=seed)


def stratified_subsample_indices(
    y: np.ndarray | pd.Series,
    n_samples: int = 10_000,
    seed: int = 42,
) -> np.ndarray:
    """Draw a deterministic stratified subsample (e.g. 10,000 from 60,000 MNIST pool)."""
    y_arr = np.asarray(y)
    if n_samples >= len(y_arr):
        return np.arange(len(y_arr))
    idx = np.arange(len(y_arr))
    sub_idx, _ = train_test_split(
        idx,
        train_size=n_samples,
        random_state=seed,
        stratify=y_arr,
    )
    return np.sort(sub_idx)
