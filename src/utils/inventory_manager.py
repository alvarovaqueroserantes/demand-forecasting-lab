"""
Inventory Management Module for Retail PYME
============================================
Advanced inventory optimization with:
- Safety stock calculation
- Reorder point optimization
- Stockout risk assessment
- Automatic alert generation
- Economic Order Quantity (EOQ)

Designed for: Cobolabs / Retail PYME Suplementación
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AlertSeverity(Enum):
    """Alert severity levels"""
    CRITICAL = "critical"      # Immediate action required
    HIGH = "high"              # Action needed within 24h
    MEDIUM = "medium"          # Action needed within 1 week
    LOW = "low"                # Informational
    INFO = "info"              # General information


class AlertType(Enum):
    """Types of inventory alerts"""
    STOCKOUT_IMMINENT = "stockout_imminent"
    REORDER_POINT = "reorder_point"
    OVERSTOCK = "overstock"
    DEMAND_SPIKE = "demand_spike"
    DEMAND_DROP = "demand_drop"
    TREND_CHANGE = "trend_change"
    SEASONALITY = "seasonality"


@dataclass
class InventoryAlert:
    """Represents an inventory alert"""
    alert_type: AlertType
    severity: AlertSeverity
    product_id: str
    store_id: str
    message: str
    recommended_action: str
    quantity_suggested: Optional[float] = None
    days_until_stockout: Optional[int] = None
    confidence: float = 0.0
    created_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict:
        return {
            'type': self.alert_type.value,
            'severity': self.severity.value,
            'product_id': self.product_id,
            'store_id': self.store_id,
            'message': self.message,
            'action': self.recommended_action,
            'quantity': self.quantity_suggested,
            'days_until_stockout': self.days_until_stockout,
            'confidence': self.confidence,
            'timestamp': self.created_at.isoformat()
        }


@dataclass
class InventoryMetrics:
    """Comprehensive inventory metrics for a product"""
    product_id: str
    store_id: str
    current_stock: float
    avg_daily_demand: float
    std_daily_demand: float
    safety_stock: float
    reorder_point: float
    economic_order_quantity: float
    days_of_supply: float
    stockout_probability: float
    overstock_probability: float
    turnover_rate: float
    service_level: float
    
    def to_dict(self) -> Dict:
        return {
            'product_id': self.product_id,
            'store_id': self.store_id,
            'current_stock': round(self.current_stock, 2),
            'avg_daily_demand': round(self.avg_daily_demand, 2),
            'std_daily_demand': round(self.std_daily_demand, 2),
            'safety_stock': round(self.safety_stock, 2),
            'reorder_point': round(self.reorder_point, 2),
            'eoq': round(self.economic_order_quantity, 2),
            'days_of_supply': round(self.days_of_supply, 1),
            'stockout_probability': round(self.stockout_probability * 100, 1),
            'overstock_probability': round(self.overstock_probability * 100, 1),
            'turnover_rate': round(self.turnover_rate, 2),
            'service_level': round(self.service_level * 100, 1)
        }


class InventoryManager:
    """
    Advanced Inventory Management System
    
    Features:
    - Safety stock optimization
    - Reorder point calculation
    - EOQ (Economic Order Quantity)
    - Stockout risk assessment
    - Automatic alert generation
    - Demand forecasting integration
    """
    
    # Service level Z-scores
    SERVICE_LEVEL_Z = {
        0.90: 1.28,
        0.95: 1.65,
        0.99: 2.33,
        0.999: 3.09
    }
    
    def __init__(
        self,
        default_lead_time: int = 7,
        default_service_level: float = 0.95,
        holding_cost_rate: float = 0.25,  # 25% of product cost per year
        ordering_cost: float = 50.0,       # Fixed cost per order
        review_period: int = 7             # Days between inventory reviews
    ):
        self.default_lead_time = default_lead_time
        self.default_service_level = default_service_level
        self.holding_cost_rate = holding_cost_rate
        self.ordering_cost = ordering_cost
        self.review_period = review_period
    
    def calculate_safety_stock(
        self,
        std_demand: float,
        lead_time: int,
        service_level: float = None,
        demand_variability: float = None,
        lead_time_variability: float = None
    ) -> float:
        """
        Calculates safety stock using advanced formula.
        
        Formula: SS = Z * sqrt(LT * σd² + d² * σLT²)
        
        Where:
        - Z = service level z-score
        - LT = lead time
        - σd = standard deviation of demand
        - d = average demand
        - σLT = standard deviation of lead time
        """
        service_level = service_level or self.default_service_level
        z_score = self.SERVICE_LEVEL_Z.get(service_level, 1.65)
        
        if lead_time_variability and demand_variability:
            # Advanced formula with lead time variability
            variance = (lead_time * (std_demand ** 2) + 
                       (demand_variability ** 2) * (lead_time_variability ** 2))
            return z_score * np.sqrt(variance)
        else:
            # Simple formula
            return z_score * std_demand * np.sqrt(lead_time)
    
    def calculate_reorder_point(
        self,
        avg_demand: float,
        lead_time: int,
        safety_stock: float
    ) -> float:
        """
        Calculates reorder point.
        
        Formula: ROP = (Average Daily Demand × Lead Time) + Safety Stock
        """
        return (avg_demand * lead_time) + safety_stock
    
    def calculate_eoq(
        self,
        annual_demand: float,
        unit_cost: float,
        ordering_cost: float = None,
        holding_cost_rate: float = None
    ) -> float:
        """
        Calculates Economic Order Quantity.
        
        Formula: EOQ = sqrt((2 × D × S) / H)
        
        Where:
        - D = Annual demand
        - S = Ordering cost per order
        - H = Holding cost per unit per year
        """
        ordering_cost = ordering_cost or self.ordering_cost
        holding_cost_rate = holding_cost_rate or self.holding_cost_rate
        holding_cost = unit_cost * holding_cost_rate
        
        if holding_cost <= 0:
            return annual_demand / 12  # Default to monthly order
        
        return np.sqrt((2 * annual_demand * ordering_cost) / holding_cost)
    
    def calculate_days_of_supply(
        self,
        current_stock: float,
        avg_daily_demand: float
    ) -> float:
        """Calculates how many days the current stock will last."""
        if avg_daily_demand <= 0:
            return float('inf')
        return current_stock / avg_daily_demand
    
    def calculate_stockout_probability(
        self,
        current_stock: float,
        forecast_demand: float,
        forecast_std: float,
        days: int
    ) -> float:
        """
        Calculates probability of stockout within given days.
        
        Uses normal distribution assumption.
        """
        from scipy import stats
        
        if forecast_std <= 0:
            return 0.0 if current_stock >= forecast_demand else 1.0
        
        # Z-score for current stock
        z = (current_stock - forecast_demand) / forecast_std
        
        # Probability of demand exceeding current stock
        return 1 - stats.norm.cdf(z)
