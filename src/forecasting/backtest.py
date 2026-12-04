from __future__ import annotations
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Any, Callable, Optional
from forecasting.metrics import compute_all, compute_bucketed

@dataclass
class BacktestFold:
    train_end: pd.Timestamp
    train_df: pd.DataFrame
    test_df: pd.DataFrame

def make_rolling_folds(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    horizon: int,
    min_train_days: int = 120,
    n_folds: int = 5,
    step_size: int = 7
) -> List[BacktestFold]:
    d = df[[date_col, target_col]].dropna().copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d = d.sort_values(date_col).reset_index(drop=True)

    if len(d) < (min_train_days + horizon + 1):
        return []

    last_date = d[date_col].iloc[-1]
    # Start fold train_end so that test horizon fits
    max_train_end = last_date - pd.Timedelta(days=horizon)

    # Build fold end dates from the end backwards
    fold_ends = []
    cur = max_train_end
    while len(fold_ends) < n_folds:
        fold_ends.append(cur)
        cur = cur - pd.Timedelta(days=step_size)
        # ensure enough training history
        if (fold_ends[-1] - d[date_col].iloc[0]).days < min_train_days:
            break

    folds = []
    for te in reversed(fold_ends):
        train_df = d[d[date_col] <= te].copy()
        test_df = d[(d[date_col] > te) & (d[date_col] <= te + pd.Timedelta(days=horizon))].copy()
        if len(test_df) < horizon:
            continue
        folds.append(BacktestFold(train_end=te, train_df=train_df, test_df=test_df))
    return folds

def run_backtest(
    folds: List[BacktestFold],
    fit_predict_fn: Callable[[pd.DataFrame, int], Dict[str, Any]],
    horizon: int
) -> Dict[str, Any]:
    """
    fit_predict_fn(train_df, horizon) -> dict with:
      - yhat: np.ndarray shape (horizon,)
      - model_name: str
    """
    per_fold = []
    residuals_by_h = [[] for _ in range(horizon)]
    model_name = None

    for fold in folds:
        pred = fit_predict_fn(fold.train_df, horizon)
        model_name = pred.get("model_name", model_name)
        yhat = np.asarray(pred["yhat"], dtype=float)[:horizon]

        y_true = fold.test_df.iloc[:horizon][fold.test_df.columns[1]].to_numpy(dtype=float)
        fold_metrics = compute_all(y_true, yhat)
        fold_bucketed = compute_bucketed(y_true, yhat, horizon)

        err = y_true - yhat
        for h in range(horizon):
            residuals_by_h[h].append(float(err[h]))

        per_fold.append({
            "train_end": fold.train_end.isoformat(),
            "metrics": fold_metrics,
            "bucketed": fold_bucketed,
        })

    # Aggregate metrics
    def agg(metric_key: str) -> float:
        vals = [f["metrics"][metric_key] for f in per_fold]
        return float(np.mean(vals)) if vals else float("nan")

    out = {
        "model_name": model_name,
        "n_folds": len(per_fold),
        "avg_metrics": {k: agg(k) for k in ["MAE", "RMSE", "sMAPE", "WAPE"]},
        "folds": per_fold,
        "residuals_by_horizon": residuals_by_h,
    }
    return out
