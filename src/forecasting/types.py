from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

@dataclass
class ForecastResult:
    model_name: str
    dates: List[str]
    yhat: List[float]

    # Optional uncertainty
    yhat_lower: Optional[List[float]] = None
    yhat_upper: Optional[List[float]] = None
    quantiles: Optional[Dict[str, List[float]]] = None  # e.g. {"0.1": [...], "0.5": [...], "0.9": [...]}

    # Diagnostics and training metadata
    fit_info: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        n = len(self.yhat)
        if len(self.dates) != n:
            raise ValueError(f"ForecastResult invalid: dates len {len(self.dates)} != yhat len {n}")
        if self.yhat_lower is not None and len(self.yhat_lower) != n:
            raise ValueError("ForecastResult invalid: yhat_lower length mismatch")
        if self.yhat_upper is not None and len(self.yhat_upper) != n:
            raise ValueError("ForecastResult invalid: yhat_upper length mismatch")
        if any(v is None for v in self.yhat):
            raise ValueError("ForecastResult invalid: yhat contains None")
