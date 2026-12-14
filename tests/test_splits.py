"""Tests for deterministic 60/20/20 splits, stratification, and MNIST subsampling."""

import numpy as np
import pandas as pd

from advanced_ml.splits import (
    quintile_stratified_60_20_20_split,
    stratified_60_20_20_split,
    stratified_subsample_indices,
)


def test_stratified_60_20_20_sizes_disjoint_and_proportions():
    rng = np.random.default_rng(0)
    # Mimic Dry Bean 7 imbalanced classes
    probs = [0.26, 0.19, 0.15, 0.14, 0.12, 0.10, 0.04]
    y = rng.choice(np.arange(7), size=2000, p=probs)

    split = stratified_60_20_20_split(y, seed=42)
    assert len(split.train) == 1200
    assert len(split.val) == 400
    assert len(split.test) == 400

    # Disjointness and full coverage
    assert len(set(split.train) & set(split.val)) == 0
    assert len(set(split.train) & set(split.test)) == 0
    assert len(set(split.val) & set(split.test)) == 0
    assert len(set(split.train) | set(split.val) | set(split.test)) == 2000

    # Class proportions preserved within 1%
    full_dist = np.bincount(y, minlength=7) / len(y)
    for part in (split.train, split.val, split.test):
        part_dist = np.bincount(y[part], minlength=7) / len(part)
        assert np.allclose(part_dist, full_dist, atol=0.01)


def test_quintile_stratified_split_for_concrete():
    rng = np.random.default_rng(7)
    y_cont = rng.gamma(shape=3.0, scale=12.0, size=1030)
    split = quintile_stratified_60_20_20_split(y_cont, n_bins=5, seed=42)

    assert len(split.train) + len(split.val) + len(split.test) == 1030
    assert abs(len(split.train) / 1030 - 0.60) < 0.01
    assert abs(len(split.val) / 1030 - 0.20) < 0.01
    assert abs(len(split.test) / 1030 - 0.20) < 0.01

    bins = pd.qcut(y_cont, q=5, labels=False)
    for part in (split.train, split.val, split.test):
        counts = np.bincount(bins[part], minlength=5) / len(part)
        assert np.allclose(counts, 0.20, atol=0.02)


def test_stratified_subsample_mnist_deterministic():
    y_pool = np.repeat(np.arange(10), 6000)  # 60,000 balanced labels
    idx1 = stratified_subsample_indices(y_pool, n_samples=10_000, seed=42)
    idx2 = stratified_subsample_indices(y_pool, n_samples=10_000, seed=42)

    assert np.array_equal(idx1, idx2)
    assert len(idx1) == 10_000
    assert len(np.unique(idx1)) == 10_000
    counts = np.bincount(y_pool[idx1], minlength=10)
    assert np.all(counts == 1000)
