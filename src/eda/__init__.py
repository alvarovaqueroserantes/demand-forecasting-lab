"""
Advanced EDA Module for Retail Stock Forecasting
=================================================
Comprehensive exploratory data analysis specifically designed
for retail stock/inventory data with focus on:
- Stock depletion patterns
- Replenishment event detection
- Consumption velocity analysis
- Anomaly detection
- Trend and seasonality decomposition
"""

from .stock_analyzer import StockAnalyzer, StockPatternAnalysis
from .anomaly_detector import AnomalyDetector, ReplenishmentDetector
from .trend_decomposer import TrendDecomposer
from .eda_report import EDAReportGenerator

__all__ = [
    'StockAnalyzer',
    'StockPatternAnalysis', 
    'AnomalyDetector',
    'ReplenishmentDetector',
    'TrendDecomposer',
    'EDAReportGenerator'
]
