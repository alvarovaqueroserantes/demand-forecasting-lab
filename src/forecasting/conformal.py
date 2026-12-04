from __future__ import annotations
import numpy as np
from typing import List, Dict, Any
from forecasting.types import ForecastResult

class ConformalCalibrator:
    """
    Horizon-specific symmetric conformal intervals using absolute residuals.
    """
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.q_by_h: List[float] = []

    def fit(self, residuals_by_horizon: List[List[float]]) -> Dict[str, Any]:
        q = []
        for errs in residuals_by_horizon:
            arr = np.asarray(errs, dtype=float)
            if len(arr) == 0:
                q.append(0.0)
                continue
            q.append(float(np.quantile(np.abs(arr), 1.0 - self.alpha)))
        self.q_by_h = q
        return {"alpha": self.alpha, "q_by_h": self.q_by_h}

    def apply(self, fr: ForecastResult, non_negative: bool = True) -> ForecastResult:
        yhat = np.asarray(fr.yhat, dtype=float)
        horizon = len(yhat)
        q = np.asarray(self.q_by_h[:horizon], dtype=float) if self.q_by_h else np.zeros(horizon)

        lower = yhat - q
        upper = yhat + q
        if non_negative:
            lower = np.maximum(0.0, lower)
            upper = np.maximum(0.0, upper)

        fr.yhat_lower = lower.tolist()
        fr.yhat_upper = upper.tolist()
        return fr
