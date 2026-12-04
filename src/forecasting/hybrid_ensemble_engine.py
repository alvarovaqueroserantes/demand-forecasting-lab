from __future__ import annotations
import pandas as pd
import numpy as np
from datetime import timedelta
from typing import Dict, Any, Optional, List

from forecasting.types import ForecastResult
from forecasting.engine import ForecastEngine
from forecasting.lstm_engine import LSTMEngine
from forecasting.ml_lag_model import MLLagModel
from forecasting.backtest import make_rolling_folds, run_backtest
from forecasting.conformal import ConformalCalibrator
from forecasting.ensemble import HorizonAwareEnsemble

class HybridEnsembleEngine:
    """
    Best-performance engine:
    - Prophet (seasonality)
    - ML lag model (lags/rolling/calendar)
    - LSTM (nonlinear)
    - Seasonal naive fallback
    - Rolling-origin backtest -> horizon-aware weights
    - Conformal calibrated intervals (ensemble-level)
    """

    def __init__(
        self,
        horizon_default: int = 30,
        min_train_days: int = 120,
        n_folds: int = 5,
        step_size: int = 7,
        alpha: float = 0.1,
        use_stacking: bool = False
    ):
        self.horizon_default = horizon_default
        self.min_train_days = min_train_days
        self.n_folds = n_folds
        self.step_size = step_size

        self.prophet = ForecastEngine()
        self.lstm = LSTMEngine()
        self.ml = MLLagModel(model_type="hgb")

        self.ensemble = HorizonAwareEnsemble(use_stacking=use_stacking)
        self.conformal = ConformalCalibrator(alpha=alpha)

        self.last_backtests: Dict[str, Any] = {}
        self.last_weights: Dict[str, Any] = {}

    @staticmethod
    def _seasonal_naive_forecast(daily_df: pd.DataFrame, horizon: int, date_col: str, target_col: str) -> ForecastResult:
        d = daily_df.sort_values(date_col).copy()
        y = d[target_col].astype(float).to_numpy()
        if len(y) >= 7:
            base = y[-7:]
        else:
            base = np.repeat(y.mean() if len(y) else 0.0, 7)

        preds = []
        for i in range(horizon):
            preds.append(float(max(0.0, base[i % len(base)])))

        last_date = pd.to_datetime(d[date_col].max())
        dates = [(last_date + timedelta(days=i+1)).strftime("%Y-%m-%d") for i in range(horizon)]
        return ForecastResult(model_name="seasonal_naive_7", dates=dates, yhat=preds)

    def _make_future_frame(self, hist: pd.DataFrame, horizon: int, date_col: str) -> pd.DataFrame:
        last_date = pd.to_datetime(hist[date_col].max())
        dates = [last_date + timedelta(days=i+1) for i in range(horizon)]
        return pd.DataFrame({date_col: dates})

    def _prepare_daily(self, df: pd.DataFrame, date_col: str, target_col: str) -> pd.DataFrame:
        d = df.copy()
        d[date_col] = pd.to_datetime(d[date_col])
        d = d.groupby(date_col, as_index=False)[target_col].sum()
        d = d.sort_values(date_col).reset_index(drop=True)

        # Add calendar features (minimum needed for ML)
        d["day_of_week"] = d[date_col].dt.dayofweek
        d["month"] = d[date_col].dt.month
        d["year"] = d[date_col].dt.year
        d["day_of_month"] = d[date_col].dt.day
        d["week_of_year"] = d[date_col].dt.isocalendar().week.astype(int)
        d["is_weekend"] = (d["day_of_week"] >= 5).astype(int)

        return d

    def backtest_and_fit(self, daily_df: pd.DataFrame, date_col: str = "date", target_col: str = "units_sold", horizon: int = 30) -> Dict[str, Any]:
        daily_df = self._prepare_daily(daily_df, date_col, target_col)

        folds = make_rolling_folds(
            daily_df, date_col=date_col, target_col=target_col,
            horizon=horizon, min_train_days=self.min_train_days,
            n_folds=self.n_folds, step_size=self.step_size
        )
        if not folds:
            self.last_backtests = {"error": "Not enough data for backtesting"}
            self.last_weights = {}
            return self.last_backtests

        # --- Backtest fit_predict functions ---
        def prophet_fit_predict(train_df: pd.DataFrame, h: int):
            p_df = self.prophet.prepare_data(train_df, date_col, target_col)
            self.prophet.fit(p_df)
            fr = self.prophet.predict(periods=h)
            return {"model_name": fr.model_name, "yhat": np.array(fr.yhat, dtype=float)}

        def lstm_fit_predict(train_df: pd.DataFrame, h: int):
            fr = self.lstm.fit_predict(train_df, periods=h, date_col=date_col, target_col=target_col)
            return {"model_name": fr.model_name, "yhat": np.array(fr.yhat, dtype=float)}

        # ML requires features; for backtest, use very simple feature set from calendar + lags if already computed upstream.
        # Here assume caller passed daily_df with features; if not, ML will be weak. In production, call create_features before.
        def ml_fit_predict(train_df: pd.DataFrame, h: int):
            # Create future frame with calendar features only; caller should have added features already.
            hist = train_df.copy()
            fut = self._make_future_frame(hist, h, date_col)
            # Caller should merge calendar features before calling this engine.
            # For safety, add minimal calendar features here:
            fut["day_of_week"] = pd.to_datetime(fut[date_col]).dt.dayofweek
            fut["month"] = pd.to_datetime(fut[date_col]).dt.month
            fut["year"] = pd.to_datetime(fut[date_col]).dt.year
            fut["day_of_month"] = pd.to_datetime(fut[date_col]).dt.day
            fut["week_of_year"] = pd.to_datetime(fut[date_col]).dt.isocalendar().week.astype(int)
            fut["is_weekend"] = (fut["day_of_week"] >= 5).astype(int)

            # Fit on available feature columns in train_df
            self.ml.fit(hist, date_col=date_col, target_col=target_col)
            fr = self.ml.predict(hist, fut, date_col=date_col, target_col=target_col)
            return {"model_name": fr.model_name, "yhat": np.array(fr.yhat, dtype=float)}

        def naive_fit_predict(train_df: pd.DataFrame, h: int):
            fr = self._seasonal_naive_forecast(train_df, h, date_col, target_col)
            return {"model_name": fr.model_name, "yhat": np.array(fr.yhat, dtype=float)}

        bt_prophet = run_backtest(folds, prophet_fit_predict, horizon)
        bt_lstm = run_backtest(folds, lstm_fit_predict, horizon)
        bt_ml = run_backtest(folds, ml_fit_predict, horizon)
        bt_naive = run_backtest(folds, naive_fit_predict, horizon)

        backtests = {
            bt_prophet["model_name"]: bt_prophet,
            bt_lstm["model_name"]: bt_lstm,
            bt_ml["model_name"]: bt_ml,
            bt_naive["model_name"]: bt_naive
        }
        self.last_backtests = backtests

        # Fit horizon-aware weights from backtests
        self.last_weights = self.ensemble.fit_weights_from_backtests(backtests, horizon)

        # Fit conformal on ENSEMBLE residuals:
        # Use best single residuals source as approximation if you want speed;
        # but here use residuals from the best model as proxy for q_by_h (strong enough initial baseline).
        # Choose model with lowest overall WAPE
        best = min(backtests.values(), key=lambda x: x["avg_metrics"]["WAPE"])
        self.conformal.fit(best["residuals_by_horizon"])

        return {"backtests": backtests, "weights": self.last_weights, "best_model": best["model_name"]}

    def predict(self, daily_df: pd.DataFrame, horizon: int = 30, date_col: str = "date", target_col: str = "units_sold") -> ForecastResult:
        daily_df = self._prepare_daily(daily_df, date_col, target_col)
        last_date = pd.to_datetime(daily_df[date_col].max())
        dates = [(last_date + timedelta(days=i+1)).strftime("%Y-%m-%d") for i in range(horizon)]

        # Base models
        # Prophet
        p_df = self.prophet.prepare_data(daily_df, date_col, target_col)
        self.prophet.fit(p_df)
        fr_prophet = self.prophet.predict(periods=horizon)

        # LSTM
        fr_lstm = self.lstm.fit_predict(daily_df, periods=horizon, date_col=date_col, target_col=target_col)

        # ML
        fut = self._make_future_frame(daily_df, horizon, date_col)
        fut["day_of_week"] = pd.to_datetime(fut[date_col]).dt.dayofweek
        fut["month"] = pd.to_datetime(fut[date_col]).dt.month
        fut["year"] = pd.to_datetime(fut[date_col]).dt.year
        fut["day_of_month"] = pd.to_datetime(fut[date_col]).dt.day
        fut["week_of_year"] = pd.to_datetime(fut[date_col]).dt.isocalendar().week.astype(int)
        fut["is_weekend"] = (fut["day_of_week"] >= 5).astype(int)

        self.ml.fit(daily_df, date_col=date_col, target_col=target_col)
        fr_ml = self.ml.predict(daily_df, fut, date_col=date_col, target_col=target_col)

        # Naive
        fr_naive = self._seasonal_naive_forecast(daily_df, horizon, date_col, target_col)

        preds_by_model = {
            fr_prophet.model_name: np.array(fr_prophet.yhat, dtype=float),
            fr_lstm.model_name: np.array(fr_lstm.yhat, dtype=float),
            fr_ml.model_name: np.array(fr_ml.yhat, dtype=float),
            fr_naive.model_name: np.array(fr_naive.yhat, dtype=float),
        }

        # If no weights yet, uniform combine
        if not self.ensemble.weights_by_bucket:
            # uniform
            yhat = np.mean(np.vstack(list(preds_by_model.values())), axis=0)
        else:
            yhat = self.ensemble.combine(preds_by_model, horizon)

        yhat = np.maximum(0.0, yhat)

        fr = ForecastResult(
            model_name="hybrid_ensemble",
            dates=dates,
            yhat=[float(x) for x in yhat],
            fit_info={
                "models": list(preds_by_model.keys()),
                "weights_by_bucket": self.ensemble.weights_by_bucket
            },
            diagnostics={}
        )

        # Apply conformal intervals if fitted
        fr = self.conformal.apply(fr, non_negative=True)
        fr.validate()
        return fr
