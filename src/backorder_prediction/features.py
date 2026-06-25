from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


SALES_FUTURE = ["forecast_3_month", "forecast_6_month", "forecast_9_month"]
SALES_PAST = ["sales_1_month", "sales_3_month", "sales_6_month", "sales_9_month"]
MIN_BANK_COLUMN = "min_bank"
IN_TRANSIT_COLUMN = "in_transit_qty"
PERFORMANCE_COLUMNS = ["perf_6_month_avg", "perf_12_month_avg"]
BUSINESS_FEATURES = [
    "stock_pressure_3m",
    "coverage_3m",
    "coverage_with_transit_3m",
    "sales_forecast_gap_3m",
]


def build_residual_pairs() -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []

    for forecast_col in SALES_FUTURE:
        for sales_col in SALES_PAST:
            pairs.append((sales_col, forecast_col))

    for sales_col in SALES_PAST:
        pairs.append((sales_col, MIN_BANK_COLUMN))

    pairs.append((IN_TRANSIT_COLUMN, MIN_BANK_COLUMN))

    for forecast_col in SALES_FUTURE:
        pairs.append((IN_TRANSIT_COLUMN, forecast_col))

    return pairs


def residual_feature_names(pairs: list[tuple[str, str]]) -> list[str]:
    return [f"residu_{y_col}_vs_{x_col}" for x_col, y_col in pairs]


def build_model_columns(
    numeric_columns: list[str],
    categorical_columns: list[str],
    features: list[str],
    pairs: list[tuple[str, str]],
) -> tuple[list[str], list[str]]:
    base_numeric = [
        col for col in numeric_columns
        if col in features and col not in PERFORMANCE_COLUMNS
    ]
    model_numeric = base_numeric + BUSINESS_FEATURES + residual_feature_names(pairs)
    model_numeric = list(dict.fromkeys(model_numeric))

    model_categorical = [
        col for col in categorical_columns
        if col in features
    ]
    model_categorical = list(dict.fromkeys(model_categorical))

    return model_numeric, model_categorical


class ResidualFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        pairs: list[tuple[str, str]],
        learn_on_class: int = 0,
        clip: bool = False,
        q_low: float = 0.0,
        q_high: float = 0.995,
        abs_residual: bool = True,
        add_business_features: bool = True,
    ) -> None:
        self.pairs = pairs
        self.learn_on_class = learn_on_class
        self.clip = clip
        self.q_low = q_low
        self.q_high = q_high
        self.abs_residual = abs_residual
        self.add_business_features = add_business_features

    def _clip_series(self, series: pd.Series) -> pd.Series:
        low = series.quantile(self.q_low)
        high = series.quantile(self.q_high)
        return series.clip(lower=low, upper=high)

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None):
        if y is None:
            raise ValueError("ResidualFeatureEngineer a besoin de y.")
        if not isinstance(X, pd.DataFrame):
            raise ValueError("X doit etre un DataFrame pandas.")

        X_fit = X.copy()
        y_fit = y.reindex(X_fit.index) if isinstance(y, pd.Series) else pd.Series(y, index=X_fit.index)
        X_reference = X_fit.loc[y_fit == self.learn_on_class]

        self.coefficients_ = {}
        self.residual_features_ = []

        for x_col, y_col in self.pairs:
            new_col = f"residu_{y_col}_vs_{x_col}"
            self.residual_features_.append(new_col)

            if x_col not in X_reference.columns or y_col not in X_reference.columns:
                self.coefficients_[new_col] = {
                    "x_col": x_col,
                    "y_col": y_col,
                    "a": 0.0,
                    "b": 0.0,
                }
                continue

            pair_data = X_reference[[x_col, y_col]].dropna()
            if len(pair_data) < 2:
                self.coefficients_[new_col] = {
                    "x_col": x_col,
                    "y_col": y_col,
                    "a": 0.0,
                    "b": 0.0,
                }
                continue

            x_var = pair_data[x_col]
            y_var = pair_data[y_col]
            if self.clip:
                x_var = self._clip_series(x_var)
                y_var = self._clip_series(y_var)

            variance = x_var.var()
            if variance == 0 or pd.isna(variance):
                a = 0.0
                b = float(y_var.mean())
            else:
                a = float(x_var.cov(y_var) / variance)
                b = float(y_var.mean() - a * x_var.mean())

            self.coefficients_[new_col] = {
                "x_col": x_col,
                "y_col": y_col,
                "a": a,
                "b": b,
            }

        self.business_features_ = BUSINESS_FEATURES.copy()
        self.generated_features_ = self.residual_features_.copy()
        if self.add_business_features:
            self.generated_features_ += self.business_features_

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise ValueError("X doit etre un DataFrame pandas.")

        X_new = X.copy()

        for new_col, params in self.coefficients_.items():
            x_col = params["x_col"]
            y_col = params["y_col"]
            if x_col not in X_new.columns or y_col not in X_new.columns:
                X_new[new_col] = 0.0
                continue

            residual = X_new[y_col] - (params["a"] * X_new[x_col] + params["b"])
            if self.abs_residual:
                residual = np.abs(residual)
            X_new[new_col] = residual

        if self.add_business_features:
            X_new["stock_pressure_3m"] = X_new["forecast_3_month"] - X_new["national_inv"]
            X_new["coverage_3m"] = X_new["national_inv"] / (X_new["forecast_3_month"] + 1)
            X_new["coverage_with_transit_3m"] = (
                (X_new["national_inv"] + X_new["in_transit_qty"])
                / (X_new["forecast_3_month"] + 1)
            )
            X_new["sales_forecast_gap_3m"] = X_new["forecast_3_month"] - X_new["sales_3_month"]

        return X_new
