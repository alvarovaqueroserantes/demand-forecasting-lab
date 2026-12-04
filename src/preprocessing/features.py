import pandas as pd
import numpy as np
from typing import List, Optional

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Backward-compatible entry.
    Adds calendar features and (if possible) lag/rolling features grouped by store_id/product_id.
    """
    df = df.copy()
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])

        # Calendar features
        df['day_of_week'] = df['date'].dt.dayofweek
        df['month'] = df['date'].dt.month
        df['year'] = df['date'].dt.year
        df['day_of_month'] = df['date'].dt.day
        df['week_of_year'] = df['date'].dt.isocalendar().week.astype(int)
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

    # If units_sold exists, add leakage-safe TS features
    if 'units_sold' in df.columns and 'date' in df.columns:
        group_cols = [c for c in ['store_id', 'product_id'] if c in df.columns]
        df = add_time_series_features(
            df,
            date_col='date',
            target_col='units_sold',
            group_cols=group_cols if group_cols else None,
            lags=[1, 7, 14, 28],
            rolls=[7, 14, 28]
        )
    return df

def add_time_series_features(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    group_cols: Optional[List[str]] = None,
    lags: List[int] = [1, 7, 14, 28],
    rolls: List[int] = [7, 14, 28]
) -> pd.DataFrame:
    """
    Leakage-safe features: all lags/rolls are shifted by 1 day.
    """
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    out = out.sort_values(date_col).reset_index(drop=True)

    if group_cols:
        g = out.groupby(group_cols, sort=False)
    else:
        # single group
        g = [(None, out)]

    frames = []
    for _, part in (g if group_cols else g):
        part = part.sort_values(date_col).copy()

        # Lags
        for L in lags:
            part[f'lag_{L}'] = part[target_col].shift(L)

        # Rolling stats (shifted)
        for W in rolls:
            part[f'roll_mean_{W}'] = part[target_col].shift(1).rolling(W, min_periods=max(2, W//3)).mean()
            part[f'roll_std_{W}']  = part[target_col].shift(1).rolling(W, min_periods=max(2, W//3)).std()

        # EWM (shifted)
        part['ewm_mean_14'] = part[target_col].shift(1).ewm(span=14, adjust=False).mean()

        # Robust outlier clip feature (not clipping target; just a flag)
        m = part[target_col].rolling(28, min_periods=7).median()
        mad = (part[target_col] - m).abs().rolling(28, min_periods=7).median()
        part['outlier_score'] = ((part[target_col] - m).abs() / (mad + 1e-6)).fillna(0.0)
        frames.append(part)

    return pd.concat(frames, axis=0).sort_values(date_col).reset_index(drop=True)
