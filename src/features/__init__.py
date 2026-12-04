"""
Advanced Feature Engineering for Retail Stock Forecasting
=========================================================
Specialized features for retail inventory prediction:
- Stock dynamics features
- Consumption patterns
- Replenishment indicators
- Seasonality features
- Velocity metrics
"""

from .retail_features import RetailFeatureEngine
from .stock_dynamics import StockDynamicsFeatures

__all__ = [
    'RetailFeatureEngine',
    'StockDynamicsFeatures'
]
