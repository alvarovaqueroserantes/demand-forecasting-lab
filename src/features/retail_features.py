"""
Retail Feature Engineering
==========================
Comprehensive feature engineering for retail stock forecasting.
Creates features that capture the unique dynamics of retail inventory.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class FeatureConfig:
    """Configuration for feature engineering."""
    # Lag features
    lag_periods: List[int] = None
    
    # Rolling features
    rolling_windows: List[int] = None
    
    # Consumption features
    consumption_windows: List[int] = None
    
    # Calendar features
    include_calendar: bool = True
    
    # Stock health features
    include_health: bool = True
    
    # Replenishment features
    include_replenishment: bool = True
    
    def __post_init__(self):
        if self.lag_periods is None:
            self.lag_periods = [1, 2, 3, 4]  # Last 4 weeks
        if self.rolling_windows is None:
            self.rolling_windows = [2, 4, 8, 12]  # 2w, 1m, 2m, 3m
        if self.consumption_windows is None:
            self.consumption_windows = [2, 4, 8]


class RetailFeatureEngine:
    """
    Creates sophisticated features for retail stock forecasting.
    
    Feature Categories:
    1. Lag Features - Historical stock levels
    2. Rolling Statistics - Moving averages, std, min, max
    3. Consumption Features - Depletion rates and patterns
    4. Calendar Features - Week, month, quarter, seasonality
    5. Stock Health Features - Velocity, turnover, risk indicators
    6. Replenishment Features - Arrival patterns and indicators
    7. Trend Features - Direction and momentum
    """
    
    def __init__(self, config: Optional[FeatureConfig] = None):
        self.config = config or FeatureConfig()
        self.feature_names: List[str] = []
    
    def create_features(self,
                       df: pd.DataFrame,
                       stock_col: str = 'stock_level',
                       date_col: str = 'date',
                       product_col: Optional[str] = None) -> pd.DataFrame:
        """
        Create all features for the dataset.
        
        Args:
            df: Input DataFrame
            stock_col: Column with stock levels
            date_col: Column with dates
            product_col: Column with product IDs (for multi-product data)
            
        Returns:
            DataFrame with all features added
        """
        result = df.copy()
        result[date_col] = pd.to_datetime(result[date_col])
        result = result.sort_values(date_col)
        
        if product_col and product_col in result.columns:
            # Process each product separately
            processed = []
            for product_id in result[product_col].unique():
                product_df = result[result[product_col] == product_id].copy()
                product_df = self._create_features_single(product_df, stock_col, date_col)
                processed.append(product_df)
            result = pd.concat(processed, ignore_index=True)
        else:
            result = self._create_features_single(result, stock_col, date_col)
        
        # Store feature names
        self.feature_names = [c for c in result.columns 
                             if c not in [date_col, product_col, stock_col] 
                             and c.startswith(('lag_', 'roll_', 'cons_', 'cal_', 
                                              'health_', 'repl_', 'trend_'))]
        
        return result
    
    def _create_features_single(self,
                               df: pd.DataFrame,
                               stock_col: str,
                               date_col: str) -> pd.DataFrame:
        """Create features for a single product/series."""
        result = df.copy()
        
        # 1. Lag Features
        result = self._add_lag_features(result, stock_col)
        
        # 2. Rolling Statistics
        result = self._add_rolling_features(result, stock_col)
        
        # 3. Consumption Features
        result = self._add_consumption_features(result, stock_col)
        
        # 4. Calendar Features
        if self.config.include_calendar:
            result = self._add_calendar_features(result, date_col)
        
        # 5. Stock Health Features
        if self.config.include_health:
            result = self._add_health_features(result, stock_col)
        
        # 6. Replenishment Features
        if self.config.include_replenishment:
            result = self._add_replenishment_features(result, stock_col)
        
        # 7. Trend Features
        result = self._add_trend_features(result, stock_col)
        
        return result
    
    def _add_lag_features(self, df: pd.DataFrame, stock_col: str) -> pd.DataFrame:
        """Add lagged stock values."""
        result = df.copy()
        
        for lag in self.config.lag_periods:
            result[f'lag_{lag}'] = result[stock_col].shift(lag)
        
        # Lag differences (week-over-week changes)
        for lag in self.config.lag_periods[:-1]:
            result[f'lag_diff_{lag}'] = result[stock_col].shift(lag) - result[stock_col].shift(lag + 1)
        
        return result
    
    def _add_rolling_features(self, df: pd.DataFrame, stock_col: str) -> pd.DataFrame:
        """Add rolling statistics."""
        result = df.copy()
        
        for window in self.config.rolling_windows:
            # Mean
            result[f'roll_mean_{window}'] = result[stock_col].shift(1).rolling(window).mean()
            
            # Standard deviation
            result[f'roll_std_{window}'] = result[stock_col].shift(1).rolling(window).std()
            
            # Min and Max
            result[f'roll_min_{window}'] = result[stock_col].shift(1).rolling(window).min()
            result[f'roll_max_{window}'] = result[stock_col].shift(1).rolling(window).max()
            
            # Range (volatility indicator)
            result[f'roll_range_{window}'] = result[f'roll_max_{window}'] - result[f'roll_min_{window}']
            
            # Coefficient of variation
            result[f'roll_cv_{window}'] = result[f'roll_std_{window}'] / (result[f'roll_mean_{window}'] + 1)
        
        return result
    
    def _add_consumption_features(self, df: pd.DataFrame, stock_col: str) -> pd.DataFrame:
        """Add consumption-related features."""
        result = df.copy()
        
        # Period-over-period change
        result['cons_change'] = result[stock_col].diff()
        result['cons_pct_change'] = result[stock_col].pct_change()
        
        # Consumption (negative changes only, positive = replenishment)
        result['cons_amount'] = result['cons_change'].apply(lambda x: -x if x < 0 else 0)
        
        for window in self.config.consumption_windows:
            # Average consumption over window
            result[f'cons_avg_{window}'] = result['cons_amount'].shift(1).rolling(window).mean()
            
            # Consumption volatility
            result[f'cons_std_{window}'] = result['cons_amount'].shift(1).rolling(window).std()
            
            # Max consumption (peak demand)
            result[f'cons_max_{window}'] = result['cons_amount'].shift(1).rolling(window).max()
            
            # Consumption trend (is it accelerating?)
            if window >= 4:
                recent = result['cons_amount'].shift(1).rolling(window // 2).mean()
                older = result['cons_amount'].shift(window // 2).rolling(window // 2).mean()
                result[f'cons_trend_{window}'] = recent - older
        
        # Weeks of stock remaining (at current consumption rate)
        result['cons_weeks_remaining'] = result[stock_col] / (result['cons_avg_4'] + 0.1)
        
        return result
    
    def _add_calendar_features(self, df: pd.DataFrame, date_col: str) -> pd.DataFrame:
        """Add calendar-based features."""
        result = df.copy()
        
        # Basic calendar
        result['cal_week'] = result[date_col].dt.isocalendar().week.astype(int)
        result['cal_month'] = result[date_col].dt.month
        result['cal_quarter'] = result[date_col].dt.quarter
        result['cal_year'] = result[date_col].dt.year
        result['cal_day_of_year'] = result[date_col].dt.dayofyear
        
        # Week of month (1-5)
        result['cal_week_of_month'] = (result[date_col].dt.day - 1) // 7 + 1
        
        # Cyclical encoding for seasonality
        result['cal_week_sin'] = np.sin(2 * np.pi * result['cal_week'] / 52)
        result['cal_week_cos'] = np.cos(2 * np.pi * result['cal_week'] / 52)
        result['cal_month_sin'] = np.sin(2 * np.pi * result['cal_month'] / 12)
        result['cal_month_cos'] = np.cos(2 * np.pi * result['cal_month'] / 12)
        
        # Quarter indicators
        for q in range(1, 5):
            result[f'cal_q{q}'] = (result['cal_quarter'] == q).astype(int)
        
        # Beginning/end of month
        result['cal_is_month_start'] = (result[date_col].dt.day <= 7).astype(int)
        result['cal_is_month_end'] = (result[date_col].dt.day >= 24).astype(int)
        
        return result
    
    def _add_health_features(self, df: pd.DataFrame, stock_col: str) -> pd.DataFrame:
        """Add stock health indicators."""
        result = df.copy()
        
        # Stock level relative to historical
        result['health_vs_mean'] = result[stock_col] / (result['roll_mean_8'] + 1)
        result['health_vs_max'] = result[stock_col] / (result['roll_max_12'] + 1)
        
        # Z-score of current stock
        result['health_zscore'] = (result[stock_col] - result['roll_mean_8']) / (result['roll_std_8'] + 1)
        
        # Velocity (turnover rate)
        result['health_velocity'] = result['cons_avg_4'] / (result['roll_mean_4'] + 1)
        
        # Risk indicators
        result['health_low_stock'] = (result['cons_weeks_remaining'] < 4).astype(int)
        result['health_critical'] = (result['cons_weeks_remaining'] < 2).astype(int)
        
        # Stock trajectory (improving or worsening)
        result['health_trajectory'] = result[stock_col] - result['lag_4']
        
        return result
    
    def _add_replenishment_features(self, df: pd.DataFrame, stock_col: str) -> pd.DataFrame:
        """Add replenishment-related features."""
        result = df.copy()
        
        # Detect replenishment events (significant positive changes)
        threshold = result[stock_col].mean() * 0.3  # 30% of mean stock
        result['repl_event'] = (result['cons_change'] > threshold).astype(int)
        
        # Replenishment amount
        result['repl_amount'] = result['cons_change'].apply(lambda x: x if x > threshold else 0)
        
        # Periods since last replenishment
        result['repl_periods_since'] = result.groupby(
            (result['repl_event'] == 1).cumsum()
        ).cumcount()
        
        # Rolling replenishment frequency
        result['repl_freq_12'] = result['repl_event'].shift(1).rolling(12).sum()
        
        # Average replenishment size
        repl_amounts = result['repl_amount'].replace(0, np.nan)
        result['repl_avg_size'] = repl_amounts.shift(1).expanding().mean()
        
        # Expected next replenishment (based on average cycle)
        avg_cycle = result['repl_periods_since'].mean()
        result['repl_overdue'] = (result['repl_periods_since'] > avg_cycle * 1.5).astype(int)
        
        return result
    
    def _add_trend_features(self, df: pd.DataFrame, stock_col: str) -> pd.DataFrame:
        """Add trend-related features."""
        result = df.copy()
        
        # Short-term trend (4 weeks)
        result['trend_short'] = result[stock_col] - result['roll_mean_4']
        
        # Medium-term trend (8 weeks)
        result['trend_medium'] = result[stock_col] - result['roll_mean_8']
        
        # Long-term trend (12 weeks)
        result['trend_long'] = result[stock_col] - result['roll_mean_12']
        
        # Trend direction indicators
        result['trend_up'] = (result['trend_short'] > 0).astype(int)
        result['trend_down'] = (result['trend_short'] < 0).astype(int)
        
        # Momentum (rate of change of trend)
        result['trend_momentum'] = result['trend_short'] - result['trend_short'].shift(1)
        
        # Trend strength (absolute value normalized)
        result['trend_strength'] = abs(result['trend_short']) / (result['roll_std_4'] + 1)
        
        # Trend reversal indicator
        result['trend_reversal'] = (
            (result['trend_short'] * result['trend_short'].shift(1)) < 0
        ).astype(int)
        
        return result
    
    def get_feature_importance_groups(self) -> Dict[str, List[str]]:
        """Get features grouped by category for analysis."""
        groups = {
            'lag': [f for f in self.feature_names if f.startswith('lag_')],
            'rolling': [f for f in self.feature_names if f.startswith('roll_')],
            'consumption': [f for f in self.feature_names if f.startswith('cons_')],
            'calendar': [f for f in self.feature_names if f.startswith('cal_')],
            'health': [f for f in self.feature_names if f.startswith('health_')],
            'replenishment': [f for f in self.feature_names if f.startswith('repl_')],
            'trend': [f for f in self.feature_names if f.startswith('trend_')]
        }
        return groups
    
    def get_leakage_safe_features(self, horizon: int = 1) -> List[str]:
        """
        Get features that are safe to use for a given forecast horizon.
        
        Args:
            horizon: Forecast horizon in periods
            
        Returns:
            List of feature names that don't cause data leakage
        """
        safe_features = []
        
        for feature in self.feature_names:
            # Lag features: safe if lag >= horizon
            if feature.startswith('lag_'):
                try:
                    lag = int(feature.split('_')[1])
                    if lag >= horizon:
                        safe_features.append(feature)
                except:
                    pass
            
            # Rolling features: already shifted by 1, safe for horizon 1
            elif feature.startswith('roll_'):
                if horizon == 1:
                    safe_features.append(feature)
            
            # Calendar features: always safe (known in advance)
            elif feature.startswith('cal_'):
                safe_features.append(feature)
            
            # Other features: need careful consideration
            # For now, include if they use shifted data
            elif any(feature.startswith(p) for p in ['cons_avg_', 'cons_std_', 'health_', 'repl_freq_']):
                if horizon == 1:
                    safe_features.append(feature)
        
        return safe_features
