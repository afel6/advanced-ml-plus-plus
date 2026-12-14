"""Tests for zero-leakage fit-on-train preprocessing and domain feature engineering."""

import numpy as np
import pandas as pd
import pytest

from advanced_ml.features import (
    ConcreteFeatureEngineer,
    DryBeanFeatureEngineer,
    FitOnTrainPreprocessor,
)


def _make_dry_bean_df(n: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    area = rng.uniform(20000, 90000, size=n)
    perim = rng.uniform(500, 1200, size=n)
    major = rng.uniform(200, 500, size=n)
    minor = rng.uniform(120, 300, size=n)
    convex = area * rng.uniform(1.005, 1.05, size=n)
    equiv = np.sqrt(4 * area / np.pi)
    return pd.DataFrame(
        {
            "Area": area,
            "Perimeter": perim,
            "MajorAxisLength": major,
            "MinorAxisLength": minor,
            "ConvexArea": convex,
            "EquivDiameter": equiv,
        }
    )


def _make_concrete_df(n: int = 30, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "Cement": rng.uniform(150, 500, size=n),
            "Blast Furnace Slag": rng.uniform(0, 200, size=n),
            "Fly Ash": rng.uniform(0, 150, size=n),
            "Water": rng.uniform(140, 220, size=n),
            "Superplasticizer": rng.uniform(0, 20, size=n),
            "Coarse Aggregate": rng.uniform(800, 1100, size=n),
            "Fine Aggregate": rng.uniform(600, 900, size=n),
            "Age": rng.choice([3, 7, 28, 90, 365], size=n),
        }
    )


def test_preprocessor_refuses_transform_before_fit():
    prep = FitOnTrainPreprocessor(None)
    with pytest.raises(RuntimeError):
        prep.transform(np.zeros((5, 3)))


def test_fit_on_train_zero_leakage_against_extreme_val_test_shift():
    df_tr = _make_concrete_df(40, seed=10)
    df_va_clean = _make_concrete_df(15, seed=20)
    df_va_extreme = df_va_clean * 1000.0 + 50_000.0

    prep1 = FitOnTrainPreprocessor(ConcreteFeatureEngineer())
    X_tr_1 = prep1.fit_transform(df_tr)
    _ = prep1.transform(df_va_clean)

    prep2 = FitOnTrainPreprocessor(ConcreteFeatureEngineer())
    X_tr_2 = prep2.fit_transform(df_tr)
    _ = prep2.transform(df_va_extreme)

    # Train statistics and transformed train matrix must be bit-identical
    assert prep1.fitted_on_n_samples_ == len(df_tr)
    assert np.allclose(prep1.scaler.mean_, prep2.scaler.mean_)
    assert np.allclose(prep1.scaler.scale_, prep2.scaler.scale_)
    assert np.allclose(X_tr_1, X_tr_2)
    # Train output should be zero-mean, unit-variance
    assert np.allclose(X_tr_1.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(X_tr_1.std(axis=0), 1.0, atol=1e-5)


def test_dry_bean_feature_engineering_values_and_row_independence():
    df = _make_dry_bean_df(10, seed=5)
    fe = DryBeanFeatureEngineer()
    out = fe.transform(df)

    for col in fe.ENGINEERED_COLUMNS:
        assert col in out.columns
        assert np.all(np.isfinite(out[col]))

    row0 = df.iloc[0]
    assert np.isclose(out.loc[0, "Area_to_Perimeter2"], row0["Area"] / (row0["Perimeter"] ** 2))
    assert np.isclose(
        out.loc[0, "Convexity_Deficit"], (row0["ConvexArea"] - row0["Area"]) / row0["ConvexArea"]
    )
    assert np.isclose(out.loc[0, "Log1p_Area"], np.log1p(row0["Area"]))

    # Row-wise independence: mutating row 1 must not change row 0
    df_mod = df.copy()
    df_mod.iloc[1] = df_mod.iloc[1] * 100.0
    out_mod = fe.transform(df_mod)
    assert np.allclose(out.iloc[0].to_numpy(), out_mod.iloc[0].to_numpy())


def test_concrete_feature_engineering_values_and_zero_denominator_safety():
    df = _make_concrete_df(8, seed=9)
    df.loc[0, "Cement"] = 0.0
    df.loc[0, "Blast Furnace Slag"] = 0.0
    df.loc[0, "Fly Ash"] = 0.0
    df.loc[0, "Coarse Aggregate"] = 0.0

    fe = ConcreteFeatureEngineer()
    out = fe.transform(df)
    for col in fe.ENGINEERED_COLUMNS:
        assert col in out.columns
        assert np.all(np.isfinite(out[col]))

    r = df.iloc[1]
    expected_binder = r["Cement"] + r["Blast Furnace Slag"] + r["Fly Ash"]
    assert np.isclose(out.loc[1, "Total_Binder"], expected_binder)
    assert np.isclose(out.loc[1, "Water_Cement_Ratio"], r["Water"] / r["Cement"])
    assert np.isclose(out.loc[1, "Log1p_Age"], np.log1p(r["Age"]))
