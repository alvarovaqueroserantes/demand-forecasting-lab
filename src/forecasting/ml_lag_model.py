from __future__ import annotations

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from forecasting.types import ForecastResult


class MLLagModel:
    """
    Robust leakage-safe feature model for demand forecasting.

    Key improvements vs your current version:
    - Never crashes if no feature columns exist (graceful fallback).
    - Automatically adds minimal calendar features if missing (train + future).
    - Handles categorical/object columns safely (one-hot encoding).
    - Imputes missing feature values (median) to avoid empty training sets.
    - Ensures non-negative predictions.
    """

    def __init__(self, model_type: str = "hgb", random_state: int = 42):
        self.model_type = model_type
        self.random_state = random_state
        self.model = None

        # Final feature columns after encoding (train-time)
        self.feature_cols: Optional[List[str]] = None

        # Training-time medians for numeric feature imputation
        self.medians_: Dict[str, float] = {}

        # If model cannot be trained, we fallback safely
        self.fallback_enabled_: bool = False
        self.fallback_value_: float = 0.0

    def _make_model(self):
        if self.model_type == "ridge":
            # Ridge benefits from standardization, but we keep it simple and robust here
            return Ridge(alpha=1.0, random_state=self.random_state)
        # Strong general-purpose tree boosting baseline
        return HistGradientBoostingRegressor(
            random_state=self.random_state,
            max_depth=6,
            learning_rate=0.05,
            max_iter=600,
            l2_regularization=0.1,
            early_stopping=True,
            validation_fraction=0.1,
        )

    @staticmethod
    def _add_calendar_features(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
        d = df.copy()
        d[date_col] = pd.to_datetime(d[date_col])
        if "day_of_week" not in d.columns:
            d["day_of_week"] = d[date_col].dt.dayofweek
        if "month" not in d.columns:
            d["month"] = d[date_col].dt.month
        if "year" not in d.columns:
            d["year"] = d[date_col].dt.year
        if "day_of_month" not in d.columns:
            d["day_of_month"] = d[date_col].dt.day
        if "week_of_year" not in d.columns:
            d["week_of_year"] = d[date_col].dt.isocalendar().week.astype(int)
        if "is_weekend" not in d.columns:
            d["is_weekend"] = (d["day_of_week"] >= 5).astype(int)
        return d

    def _build_Xy(
        self,
        df: pd.DataFrame,
        date_col: str,
        target_col: str,
        fit: bool,
    ) -> (pd.DataFrame, Optional[pd.Series]):
        """
        Builds a safe feature matrix:
        - Adds calendar features if missing
        - Drops date & target from candidate features
        - One-hot encodes any object/categorical columns
        - Imputes missing numeric values with medians (fit-time stored)
        """
        d = df.copy()
        d = self._add_calendar_features(d, date_col)
        d[date_col] = pd.to_datetime(d[date_col])
        d = d.sort_values(date_col).reset_index(drop=True)

        ignore_cols = {date_col, target_col}
        candidate_features = [c for c in d.columns if c not in ignore_cols]

        # If no features exist, return empty to trigger fallback
        if not candidate_features:
            X_empty = pd.DataFrame(index=d.index)
            y = d[target_col].astype(float) if target_col in d.columns else None
            return X_empty, y

        X = d[candidate_features].copy()
        y = d[target_col].astype(float) if target_col in d.columns else None

        # One-hot encode categorical/object columns
        cat_cols = [c for c in X.columns if X[c].dtype == "object" or str(X[c].dtype).startswith("category")]
        if cat_cols:
            X = pd.get_dummies(X, columns=cat_cols, drop_first=False)

        # Ensure numeric dtypes where possible
        for c in X.columns:
            if X[c].dtype == "bool":
                X[c] = X[c].astype(int)

        # Impute missing numeric values
        if fit:
            self.medians_ = {}
            for c in X.columns:
                if pd.api.types.is_numeric_dtype(X[c]):
                    med = float(np.nanmedian(X[c].astype(float).to_numpy())) if X[c].notna().any() else 0.0
                    self.medians_[c] = med
        # apply medians (fit-time if available)
        for c in X.columns:
            if pd.api.types.is_numeric_dtype(X[c]):
                med = self.medians_.get(c, 0.0)
                X[c] = X[c].astype(float).fillna(med)
            else:
                # any remaining non-numeric columns -> coerce
                X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)

        # If we are predicting (not fit), align columns to training schema
        if (not fit) and self.feature_cols is not None:
            # Add missing columns with 0.0
            for c in self.feature_cols:
                if c not in X.columns:
                    X[c] = 0.0
            # Drop extra columns not seen in training
            X = X[self.feature_cols]

        return X, y

    def fit(self, df: pd.DataFrame, date_col: str, target_col: str) -> Dict[str, Any]:
        d = df.copy()
        d[date_col] = pd.to_datetime(d[date_col])
        d = d.sort_values(date_col).reset_index(drop=True)

        # Fallback reference value (used if model can't fit)
        y_all = d[target_col].astype(float).to_numpy() if target_col in d.columns else np.array([0.0])
        self.fallback_value_ = float(np.nanmean(y_all[-7:])) if len(y_all) else 0.0
        if not np.isfinite(self.fallback_value_):
            self.fallback_value_ = 0.0

        X, y = self._build_Xy(d, date_col, target_col, fit=True)

        # If no features exist
        if X.shape[1] == 0 or y is None:
            self.model = None
            self.feature_cols = None
            self.fallback_enabled_ = True
            return {
                "n_train": 0,
                "model_type": self.model_type,
                "warning": "No feature columns available; using fallback.",
            }

        # If target all missing or too small
        if y.notna().sum() < 10:
            self.model = None
            self.feature_cols = None
            self.fallback_enabled_ = True
            return {
                "n_train": int(y.notna().sum()),
                "model_type": self.model_type,
                "warning": "Not enough training rows; using fallback.",
            }

        # Drop rows where target is NaN
        mask = y.notna()
        X_train = X.loc[mask].copy()
        y_train = y.loc[mask].copy()

        # If still empty, fallback
        if X_train.shape[0] == 0:
            self.model = None
            self.feature_cols = None
            self.fallback_enabled_ = True
            return {
                "n_train": 0,
                "model_type": self.model_type,
                "warning": "No usable training rows after filtering; using fallback.",
            }

        self.feature_cols = list(X_train.columns)
        self.model = self._make_model()
        self.model.fit(X_train, y_train)

        self.fallback_enabled_ = False
        return {"n_train": int(len(y_train)), "model_type": self.model_type, "n_features": int(len(self.feature_cols))}

    def predict(
        self,
        df_hist: pd.DataFrame,
        df_future: pd.DataFrame,
        date_col: str,
        target_col: str,
    ) -> ForecastResult:
        """
        Predict future values.

        Important: This implementation is robust even if lag/rolling features are not present.
        If lags/rolls exist, they will be used; if not, calendar-only features still work.
        """

        hist = df_hist.copy()
        fut = df_future.copy()

        hist[date_col] = pd.to_datetime(hist[date_col])
        fut[date_col] = pd.to_datetime(fut[date_col])

        hist = self._add_calendar_features(hist, date_col)
        fut = self._add_calendar_features(fut, date_col)

        # If model couldn't be trained, do fallback forecast
        if self.model is None or self.feature_cols is None or self.fallback_enabled_:
            dates = fut[date_col].dt.strftime("%Y-%m-%d").tolist()
            yhat = [float(max(0.0, self.fallback_value_)) for _ in dates]
            return ForecastResult(
                model_name=f"ml_lag_{self.model_type}_fallback",
                dates=dates,
                yhat=yhat,
                fit_info={"warning": "Fallback used (model not trained)."},
            )

        # Build work frame: append future and iteratively fill target for recursive feature usage if you have lags/rolls
        work = pd.concat([hist.copy(), fut.copy()], axis=0).reset_index(drop=True)
        work = work.sort_values(date_col).reset_index(drop=True)

        if target_col not in work.columns:
            work[target_col] = np.nan

        # Determine which rows are future (target missing)
        future_mask = work[target_col].isna()
        future_idx = work.index[future_mask].tolist()

        preds: List[float] = []

        # We do NOT recompute lag/rolling features here (that requires feature-generator integration).
        # But we still support existing lag/roll features if they were already present in df_future.
        for idx in future_idx:
            # Build row feature frame for this timestamp
            X_row, _ = self._build_Xy(work.loc[[idx]].copy(), date_col, target_col, fit=False)

            # If any missing columns (shouldn't happen due to alignment), fallback to mean
            if X_row.shape[1] == 0:
                yhat = float(max(0.0, self.fallback_value_))
            else:
                yhat = float(self.model.predict(X_row)[0])
                if not np.isfinite(yhat):
                    yhat = float(max(0.0, self.fallback_value_))
                else:
                    yhat = float(max(0.0, yhat))

            work.at[idx, target_col] = yhat
            preds.append(yhat)

        dates = pd.to_datetime(work.loc[future_idx, date_col]).dt.strftime("%Y-%m-%d").tolist()

        fr = ForecastResult(
            model_name=f"ml_lag_{self.model_type}",
            dates=dates,
            yhat=[float(x) for x in preds],
            fit_info={"features": self.feature_cols, "n_features": len(self.feature_cols)},
        )
        fr.validate()
        return fr
