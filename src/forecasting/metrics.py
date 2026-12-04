from __future__ import annotations
import numpy as np
from typing import Dict, Tuple

def mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))

def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def smape(y_true, y_pred, eps: float = 1e-9) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred) + eps)
    return float(200.0 * np.mean(np.abs(y_true - y_pred) / denom))

def wape(y_true, y_pred, eps: float = 1e-9) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.sum(np.abs(y_true)) + eps
    return float(np.sum(np.abs(y_true - y_pred)) / denom)

def bucket_slices(horizon: int) -> Dict[str, slice]:
    # Horizon bucket slicing; 0-indexed
    # H1: days 1-7 => idx [0:7]
    # H2: days 8-14 => idx [7:14]
    # H3: days 15-30 => idx [14:30]
    h1 = slice(0, min(7, horizon))
    h2 = slice(7, min(14, horizon))
    h3 = slice(14, min(30, horizon))
    return {"H1_1_7": h1, "H2_8_14": h2, "H3_15_30": h3}

def compute_all(y_true, y_pred) -> Dict[str, float]:
    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred),
        "WAPE": wape(y_true, y_pred),
    }

def compute_bucketed(y_true, y_pred, horizon: int) -> Dict[str, Dict[str, float]]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    out = {}
    for k, s in bucket_slices(horizon).items():
        if s.start >= len(y_true) or s.stop <= s.start:
            continue
        out[k] = compute_all(y_true[s], y_pred[s])
    return out
