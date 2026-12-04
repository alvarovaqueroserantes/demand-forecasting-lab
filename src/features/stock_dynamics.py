"""
Stock Dynamics Features
=======================
Specialized features that capture the unique dynamics of retail stock:
- Depletion modeling
- Replenishment cycle features
- Stock state classification
- Demand pattern features
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from scipy import stats
import logging

logger = logging.getLogger(__name__)


class StockDynamicsFeatures:
    """
    Creates features that model the physical dynamics of retail stock.
    
    Key Concepts:
    - Stock naturally depletes (sales)
    - Replenishments cause sudden increases
    - Depletion rate varies by product velocity
    - Seasonality affects consumption patterns
    """
    
    def __init__(self,
                 depletion_threshold: float = -0.01,
                 replenishment_threshold: float = 0.2):
        """
        Args:
            depletion_threshold: Minimum negative change to count as depletion
            replenishment_threshold: Minimum positive change ratio for replenishment
        """
        self.depletion_threshold = depletion_threshold
        self.replenishment_threshold = replenishment_threshold
    
    def create_dynamics_features(self,
                                df: pd.DataFrame,
                                stock_col: str = 'stock_level',
                                date_col: str = 'date') -> pd.DataFrame:
        """
        Create all stock dynamics features.
        
        Args:
            df: Input DataFrame with stock data
            stock_col: Column with stock levels
            date_col: Column with dates
            
        Returns:
            DataFrame with dynamics features added
        """
        result = df.copy()
        result[date_col] = pd.to_datetime(result[date_col])
        result = result.sort_values(date_col)
        
        # State classification
        result = self._add_state_features(result, stock_col)
        
        # Depletion modeling
        result = self._add_depletion_features(result, stock_col)
        
        # Replenishment cycle features
        result = self._add_cycle_features(result, stock_col)
        
        # Demand pattern features
        result = self._add_demand_features(result, stock_col)
        
        # Forecast-ready features
        result = self._add_forecast_features(result, stock_col)
        
        return result
    
    def _add_state_features(self, df: pd.DataFrame, stock_col: str) -> pd.DataFrame:
        """Classify stock state at each point."""
        result = df.copy()
        
        # Calculate changes
        result['_change'] = result[stock_col].diff()
        result['_pct_change'] = result[stock_col].pct_change()
        
        # State classification
        # 0 = stable, 1 = depleting, 2 = replenishing, 3 = critical
        def classify_state(row):
            if pd.isna(row['_change']):
                return 0
            if row['_pct_change'] > self.replenishment_threshold:
                return 2  # Replenishing
            if row['_change'] < self.depletion_threshold * row[stock_col]:
                return 1  # Depleting
            return 0  # Stable
        
        result['dyn_state'] = result.apply(classify_state, axis=1)
        
        # Critical state (low stock)
        mean_stock = result[stock_col].mean()
        result['dyn_critical'] = (result[stock_col] < mean_stock * 0.2).astype(int)
        
        # State duration (how long in current state)
        result['dyn_state_duration'] = result.groupby(
            (result['dyn_state'] != result['dyn_state'].shift()).cumsum()
        ).cumcount() + 1
        
        # One-hot encode states
        for state in [0, 1, 2]:
            result[f'dyn_state_{state}'] = (result['dyn_state'] == state).astype(int)
        
        return result
    
    def _add_depletion_features(self, df: pd.DataFrame, stock_col: str) -> pd.DataFrame:
        """Model stock depletion patterns."""
        result = df.copy()
        
        # Depletion rate (negative changes only)
        result['dyn_depletion'] = result['_change'].apply(lambda x: -x if x < 0 else 0)
        
        # Rolling depletion statistics
        for window in [4, 8, 12]:
            result[f'dyn_depl_avg_{window}'] = result['dyn_depletion'].shift(1).rolling(window).mean()
            result[f'dyn_depl_std_{window}'] = result['dyn_depletion'].shift(1).rolling(window).std()
        
        # Depletion acceleration (is it speeding up?)
        result['dyn_depl_accel'] = result['dyn_depl_avg_4'] - result['dyn_depl_avg_8']
        
        # Depletion consistency (coefficient of variation)
        result['dyn_depl_cv'] = result['dyn_depl_std_4'] / (result['dyn_depl_avg_4'] + 0.1)
        
        # Projected depletion (linear extrapolation)
        result['dyn_depl_projected_4w'] = result[stock_col] - (4 * result['dyn_depl_avg_4'])
        result['dyn_depl_projected_4w'] = result['dyn_depl_projected_4w'].clip(lower=0)
        
        # Time to zero (at current depletion rate)
        result['dyn_time_to_zero'] = result[stock_col] / (result['dyn_depl_avg_4'] + 0.1)
        result['dyn_time_to_zero'] = result['dyn_time_to_zero'].clip(upper=52)  # Cap at 1 year
        
        return result
    
    def _add_cycle_features(self, df: pd.DataFrame, stock_col: str) -> pd.DataFrame:
        """Model replenishment cycles."""
        result = df.copy()
        
        # Detect replenishment events
        threshold = result[stock_col].mean() * self.replenishment_threshold
        result['dyn_repl_event'] = (result['_change'] > threshold).astype(int)
        
        # Replenishment amount
        result['dyn_repl_amount'] = result['_change'].apply(
            lambda x: x if x > threshold else 0
        )
        
        # Periods since last replenishment
        repl_cumsum = result['dyn_repl_event'].cumsum()
        result['dyn_periods_since_repl'] = result.groupby(repl_cumsum).cumcount()
        
        # Calculate average cycle length
        repl_indices = result[result['dyn_repl_event'] == 1].index.tolist()
        if len(repl_indices) > 1:
            cycles = np.diff(repl_indices)
            avg_cycle = np.mean(cycles)
            std_cycle = np.std(cycles)
        else:
            avg_cycle = len(result)  # No replenishments detected
            std_cycle = 0
        
        result['dyn_avg_cycle'] = avg_cycle
        result['dyn_cycle_position'] = result['dyn_periods_since_repl'] / (avg_cycle + 0.1)
        
        # Overdue for replenishment
        result['dyn_repl_overdue'] = (result['dyn_periods_since_repl'] > avg_cycle * 1.2).astype(int)
        
        # Expected replenishment soon
        result['dyn_repl_expected'] = (
            (result['dyn_cycle_position'] > 0.8) & 
            (result['dyn_cycle_position'] < 1.3)
        ).astype(int)
        
        # Replenishment regularity score
        if std_cycle > 0 and avg_cycle > 0:
            regularity = 1 - (std_cycle / avg_cycle)
        else:
            regularity = 0
        result['dyn_repl_regularity'] = regularity
        
        return result
    
    def _add_demand_features(self, df: pd.DataFrame, stock_col: str) -> pd.DataFrame:
        """Model demand patterns from stock changes."""
        result = df.copy()
        
        # Inferred demand (depletion between replenishments)
        result['dyn_demand'] = result['dyn_depletion']
        
        # Demand variability
        result['dyn_demand_var'] = result['dyn_demand'].shift(1).rolling(8).var()
        
        # Demand trend
        recent_demand = result['dyn_demand'].shift(1).rolling(4).mean()
        older_demand = result['dyn_demand'].shift(4).rolling(4).mean()
        result['dyn_demand_trend'] = recent_demand - older_demand
        
        # Demand seasonality indicator
        # Compare current period to same period in previous cycle
        if 'dyn_avg_cycle' in result.columns:
            cycle = int(result['dyn_avg_cycle'].iloc[0])
            if cycle > 0 and cycle < len(result):
                result['dyn_demand_seasonal'] = result['dyn_demand'] / (
                    result['dyn_demand'].shift(cycle) + 0.1
                )
            else:
                result['dyn_demand_seasonal'] = 1.0
        else:
            result['dyn_demand_seasonal'] = 1.0
        
        # Demand classification
        mean_demand = result['dyn_demand'].mean()
        std_demand = result['dyn_demand'].std()
        
        def classify_demand(x):
            if pd.isna(x) or mean_demand == 0:
                return 'normal'
            z = (x - mean_demand) / (std_demand + 0.1)
            if z > 1.5:
                return 'high'
            elif z < -1.5:
                return 'low'
            return 'normal'
        
        result['dyn_demand_class'] = result['dyn_demand'].apply(classify_demand)
        
        # One-hot encode demand class
        for cls in ['low', 'normal', 'high']:
            result[f'dyn_demand_{cls}'] = (result['dyn_demand_class'] == cls).astype(int)
        
        return result
    
    def _add_forecast_features(self, df: pd.DataFrame, stock_col: str) -> pd.DataFrame:
        """Add features specifically designed for forecasting."""
        result = df.copy()
        
        # Stock momentum (direction and strength)
        result['dyn_momentum'] = result[stock_col].diff(4) / (result[stock_col].shift(4) + 0.1)
        
        # Stock relative to recent range
        roll_min = result[stock_col].shift(1).rolling(8).min()
        roll_max = result[stock_col].shift(1).rolling(8).max()
        result['dyn_range_position'] = (result[stock_col] - roll_min) / (roll_max - roll_min + 0.1)
        
        # Forecast difficulty indicator (high volatility = harder to forecast)
        result['dyn_forecast_difficulty'] = result['dyn_depl_cv'] * (1 - result['dyn_repl_regularity'])
        
        # Expected stock change (based on state)
        result['dyn_expected_change'] = np.where(
            result['dyn_repl_expected'] == 1,
            result['dyn_repl_amount'].shift(1).rolling(4).mean(),  # Expect replenishment
            -result['dyn_depl_avg_4']  # Expect depletion
        )
        
        # Confidence in forecast (inverse of difficulty)
        result['dyn_forecast_confidence'] = 1 / (1 + result['dyn_forecast_difficulty'])
        
        # Clean up temporary columns
        result = result.drop(columns=['_change', '_pct_change'], errors='ignore')
        
        return result
    
    def get_feature_names(self) -> List[str]:
        """Get list of all dynamics feature names."""
        return [
            # State features
            'dyn_state', 'dyn_critical', 'dyn_state_duration',
            'dyn_state_0', 'dyn_state_1', 'dyn_state_2',
            
            # Depletion features
            'dyn_depletion', 'dyn_depl_avg_4', 'dyn_depl_avg_8', 'dyn_depl_avg_12',
            'dyn_depl_std_4', 'dyn_depl_std_8', 'dyn_depl_std_12',
            'dyn_depl_accel', 'dyn_depl_cv', 'dyn_depl_projected_4w', 'dyn_time_to_zero',
            
            # Cycle features
            'dyn_repl_event', 'dyn_repl_amount', 'dyn_periods_since_repl',
            'dyn_avg_cycle', 'dyn_cycle_position', 'dyn_repl_overdue',
            'dyn_repl_expected', 'dyn_repl_regularity',
            
            # Demand features
            'dyn_demand', 'dyn_demand_var', 'dyn_demand_trend', 'dyn_demand_seasonal',
            'dyn_demand_low', 'dyn_demand_normal', 'dyn_demand_high',
            
            # Forecast features
            'dyn_momentum', 'dyn_range_position', 'dyn_forecast_difficulty',
            'dyn_expected_change', 'dyn_forecast_confidence'
        ]
