from __future__ import annotations
import numpy as np
from typing import Dict, List, Any, Optional
from sklearn.linear_model import Ridge
from forecasting.metrics import wape, bucket_slices

def inverse_error_weights(model_errors: Dict[str, float], eps: float = 1e-6, cap: float = 0.85) -> Dict[str, float]:
    # weight_i ∝ 1/(error_i + eps)
    keys = list(model_errors.keys())
    inv = np.array([1.0 / (float(model_errors[k]) + eps) for k in keys], dtype=float)
    inv = inv / (inv.sum() + eps)

    # cap to avoid single model domination
    inv = np.minimum(inv, cap)
    inv = inv / (inv.sum() + eps)
    return {k: float(v) for k, v in zip(keys, inv)}

class HorizonAwareEnsemble:
    """
    Learns weights per horizon bucket using backtest performance.
    Optionally fits a stacking ridge model (out-of-fold data should be provided if you use it).
    """
    def __init__(self, use_stacking: bool = False, random_state: int = 42):
        self.use_stacking = use_stacking
        self.random_state = random_state

        self.weights_by_bucket: Dict[str, Dict[str, float]] = {}
        self.stack_model: Optional[Ridge] = None
        self.model_order: List[str] = []

    def fit_weights_from_backtests(
        self,
        backtests: Dict[str, Dict[str, Any]],
        horizon: int
    ) -> Dict[str, Any]:
        """
        backtests: model_name -> backtest_result
        Needs bucketed metrics averaged across folds.
        """
        buckets = bucket_slices(horizon)
        self.weights_by_bucket = {}

        # Build errors per bucket
        for bucket_name, sl in buckets.items():
            if sl.start >= horizon:
                continue

            errors = {}
            for model_name, bt in backtests.items():
                # average bucket WAPE across folds
                vals = []
                for f in bt.get("folds", []):
                    b = f.get("bucketed", {}).get(bucket_name)
                    if b and "WAPE" in b:
                        vals.append(float(b["WAPE"]))
                if len(vals) == 0:
                    # fallback to overall
                    errors[model_name] = float(bt.get("avg_metrics", {}).get("WAPE", 1.0))
                else:
                    errors[model_name] = float(np.mean(vals))

            self.weights_by_bucket[bucket_name] = inverse_error_weights(errors)

        return {"weights_by_bucket": self.weights_by_bucket}

    def combine(self, preds_by_model: Dict[str, np.ndarray], horizon: int) -> np.ndarray:
        """
        preds_by_model: model -> np.ndarray (horizon,)
        """
        models = list(preds_by_model.keys())
        yhat = np.zeros(horizon, dtype=float)

        for bucket_name, sl in bucket_slices(horizon).items():
            if sl.start >= horizon or sl.stop <= sl.start:
                continue
            weights = self.weights_by_bucket.get(bucket_name)
            if not weights:
                # uniform fallback
                w = np.ones(len(models), dtype=float) / len(models)
                bucket = np.vstack([preds_by_model[m][sl] for m in models])
                yhat[sl] = (w[:, None] * bucket).sum(axis=0)
                continue

            w = np.array([weights.get(m, 0.0) for m in models], dtype=float)
            if w.sum() <= 0:
                w = np.ones(len(models), dtype=float) / len(models)
            else:
                w = w / w.sum()

            bucket = np.vstack([preds_by_model[m][sl] for m in models])
            yhat[sl] = (w[:, None] * bucket).sum(axis=0)

        return yhat
