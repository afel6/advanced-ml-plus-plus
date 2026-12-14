"""Domain feature engineering and strictly fit-on-train preprocessing."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

_EPS = 1e-8


class FeatureEngineer(Protocol):
    """Row-wise feature engineering interface."""

    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...


def _resolve_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    """Find a column in df matching any candidate name (case/whitespace/punctuation tolerant)."""
    norm_map = {
        "".join(ch for ch in str(c).lower() if ch.isalnum()): c for c in df.columns
    }
    for cand in candidates:
        key = "".join(ch for ch in cand.lower() if ch.isalnum())
        if key in norm_map:
            return norm_map[key]
    raise KeyError(
        f"None of expected column variants {candidates} found in columns {list(df.columns)}"
    )


class DryBeanFeatureEngineer:
    """Engineered morphological ratio features for UCI Dry Bean (ID 602).

    All transformations are purely row-wise so no cross-sample statistics leak
    between train, validation, and test splits.
    """

    ENGINEERED_COLUMNS: tuple[str, ...] = (
        "Area_to_Perimeter2",
        "Convexity_Deficit",
        "Major_to_Minor_Axis",
        "EquivDiam_to_MajorAxis",
        "Perimeter_to_EquivDiam",
        "Log1p_Area",
    )

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        area = out[_resolve_col(out, ("Area",))].astype(float)
        perimeter = out[_resolve_col(out, ("Perimeter",))].astype(float)
        major = out[_resolve_col(out, ("MajorAxisLength",))].astype(float)
        minor = out[_resolve_col(out, ("MinorAxisLength",))].astype(float)
        convex = out[_resolve_col(out, ("ConvexArea",))].astype(float)
        equiv_d = out[_resolve_col(out, ("EquivDiameter",))].astype(float)

        out["Area_to_Perimeter2"] = area / (perimeter**2 + _EPS)
        out["Convexity_Deficit"] = (convex - area) / (convex + _EPS)
        out["Major_to_Minor_Axis"] = major / (minor + _EPS)
        out["EquivDiam_to_MajorAxis"] = equiv_d / (major + _EPS)
        out["Perimeter_to_EquivDiam"] = perimeter / (equiv_d + _EPS)
        out["Log1p_Area"] = np.log1p(np.maximum(area, 0.0))
        return out


class ConcreteFeatureEngineer:
    """Domain-engineered features for UCI Concrete Compressive Strength (ID 165).

    Adds civil-engineering mix ratios and log-transformed curing age:
    - Total_Binder = Cement + Blast Furnace Slag + Fly Ash
    - Water_Cement_Ratio = Water / (Cement + eps)
    - Water_Binder_Ratio = Water / (Total_Binder + eps)
    - Total_Aggregate = Coarse Aggregate + Fine Aggregate
    - Fine_to_Coarse_Agg_Ratio = Fine Aggregate / (Coarse Aggregate + eps)
    - Aggregate_to_Binder_Ratio = Total_Aggregate / (Total_Binder + eps)
    - Superplasticizer_to_Binder_Ratio = Superplasticizer / (Total_Binder + eps)
    - Log1p_Age = log1p(Age)
    """

    ENGINEERED_COLUMNS: tuple[str, ...] = (
        "Total_Binder",
        "Water_Cement_Ratio",
        "Water_Binder_Ratio",
        "Total_Aggregate",
        "Fine_to_Coarse_Agg_Ratio",
        "Aggregate_to_Binder_Ratio",
        "Superplasticizer_to_Binder_Ratio",
        "Log1p_Age",
    )

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        cement = out[_resolve_col(out, ("Cement", "cement"))].astype(float)
        slag = out[
            _resolve_col(out, ("Blast Furnace Slag", "BlastFurnaceSlag", "Slag"))
        ].astype(float)
        fly_ash = out[_resolve_col(out, ("Fly Ash", "FlyAsh"))].astype(float)
        water = out[_resolve_col(out, ("Water", "water"))].astype(float)
        superp = out[
            _resolve_col(out, ("Superplasticizer", "superplasticizer"))
        ].astype(float)
        coarse = out[
            _resolve_col(out, ("Coarse Aggregate", "CoarseAggregate"))
        ].astype(float)
        fine = out[
            _resolve_col(out, ("Fine Aggregate", "FineAggregate"))
        ].astype(float)
        age = out[_resolve_col(out, ("Age", "age"))].astype(float)

        total_binder = cement + slag + fly_ash
        total_agg = coarse + fine

        out["Total_Binder"] = total_binder
        out["Water_Cement_Ratio"] = water / (cement + _EPS)
        out["Water_Binder_Ratio"] = water / (total_binder + _EPS)
        out["Total_Aggregate"] = total_agg
        out["Fine_to_Coarse_Agg_Ratio"] = fine / (coarse + _EPS)
        out["Aggregate_to_Binder_Ratio"] = total_agg / (total_binder + _EPS)
        out["Superplasticizer_to_Binder_Ratio"] = superp / (total_binder + _EPS)
        out["Log1p_Age"] = np.log1p(np.maximum(age, 0.0))
        return out


class FitOnTrainPreprocessor:
    """Zero-leakage preprocessor: optional row-wise feature engineering + train-only imputer/scaler."""

    def __init__(self, feature_engineer: FeatureEngineer | None = None) -> None:
        self.feature_engineer = feature_engineer
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.feature_names_: list[str] = []
        self.fitted_on_n_samples_: int | None = None
        self._is_fitted: bool = False

    def _apply_fe(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            arr = np.asarray(X, dtype=float)
            df = pd.DataFrame(arr, columns=[f"f{i}" for i in range(arr.shape[1])])
        if self.feature_engineer is not None:
            df = self.feature_engineer.transform(df)
        return df

    def fit(self, X_train: pd.DataFrame | np.ndarray) -> FitOnTrainPreprocessor:
        df = self._apply_fe(X_train)
        self.feature_names_ = list(df.columns)
        imputed = self.imputer.fit_transform(df.to_numpy(dtype=float))
        self.scaler.fit(imputed)
        self.fitted_on_n_samples_ = len(df)
        self._is_fitted = True
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("FitOnTrainPreprocessor must be fitted on training data first.")
        df = self._apply_fe(X)
        if list(df.columns) != self.feature_names_:
            df = df[self.feature_names_]
        imputed = self.imputer.transform(df.to_numpy(dtype=float))
        return self.scaler.transform(imputed).astype(np.float32)

    def fit_transform(self, X_train: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)
