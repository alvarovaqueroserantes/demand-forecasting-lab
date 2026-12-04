"""
Stock Pattern Analyzer
======================
Deep analysis of retail stock patterns including:
- Consumption rate calculation
- Stock velocity classification
- Depletion trend analysis
- Replenishment cycle detection
- Stock health scoring
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging
from scipy import stats
from scipy.signal import find_peaks

logger = logging.getLogger(__name__)


@dataclass
class StockPatternAnalysis:
    """Results of stock pattern analysis for a single product."""
    product_id: str
    
    # Basic statistics
    n_periods: int = 0
    mean_stock: float = 0.0
    std_stock: float = 0.0
    min_stock: float = 0.0
    max_stock: float = 0.0
    current_stock: float = 0.0
    
    # Consumption metrics
    avg_weekly_consumption: float = 0.0
    consumption_volatility: float = 0.0
    weeks_of_stock: float = 0.0
    
    # Trend analysis
    trend_direction: str = "stable"  # "declining", "stable", "growing"
    trend_slope: float = 0.0
    trend_r_squared: float = 0.0
    
    # Replenishment analysis
    n_replenishments: int = 0
    avg_replenishment_size: float = 0.0
    avg_replenishment_cycle: float = 0.0
    last_replenishment_weeks_ago: int = -1
    
    # Stock health
    health_score: float = 0.0  # 0-100
    risk_level: str = "low"  # "critical", "high", "medium", "low"
    stockout_probability_4w: float = 0.0
    
    # Classification
    velocity_class: str = "medium"  # "fast", "medium", "slow", "intermittent"
    pattern_type: str = "normal"  # "normal", "seasonal", "erratic", "declining"
    
    # Anomalies
    anomaly_periods: List[int] = field(default_factory=list)
    anomaly_descriptions: List[str] = field(default_factory=list)


class StockAnalyzer:
    """
    Comprehensive stock pattern analyzer for retail inventory.
    
    Understands that:
    - Stock naturally depletes over time (sales)
    - Sudden increases indicate replenishment
    - Patterns vary by product velocity
    - Seasonality affects consumption rates
    """
    
    def __init__(self, 
                 replenishment_threshold: float = 1.5,
                 stockout_threshold: float = 0.1,
                 critical_weeks: int = 2):
        """
        Args:
            replenishment_threshold: Multiplier to detect replenishment (1.5 = 50% increase)
            stockout_threshold: Fraction of mean stock considered critical
            critical_weeks: Weeks of stock considered critical
        """
        self.replenishment_threshold = replenishment_threshold
        self.stockout_threshold = stockout_threshold
        self.critical_weeks = critical_weeks
    
    def analyze_product(self, 
                       stock_series: pd.Series,
                       product_id: str,
                       dates: Optional[pd.Series] = None) -> StockPatternAnalysis:
        """
        Perform comprehensive analysis on a single product's stock series.
        
        Args:
            stock_series: Time series of stock levels
            product_id: Product identifier
            dates: Optional date series for temporal analysis
            
        Returns:
            StockPatternAnalysis with all metrics
        """
        analysis = StockPatternAnalysis(product_id=product_id)
        
        # Clean data
        values = stock_series.dropna().values.astype(float)
        if len(values) < 3:
            logger.warning(f"Insufficient data for {product_id}")
            return analysis
        
        # Basic statistics
        analysis.n_periods = len(values)
        analysis.mean_stock = float(np.mean(values))
        analysis.std_stock = float(np.std(values))
        analysis.min_stock = float(np.min(values))
        analysis.max_stock = float(np.max(values))
        analysis.current_stock = float(values[-1])
        
        # Consumption analysis
        consumption = self._calculate_consumption(values)
        analysis.avg_weekly_consumption = consumption['avg_consumption']
        analysis.consumption_volatility = consumption['volatility']
        analysis.weeks_of_stock = consumption['weeks_of_stock']
        
        # Trend analysis
        trend = self._analyze_trend(values)
        analysis.trend_direction = trend['direction']
        analysis.trend_slope = trend['slope']
        analysis.trend_r_squared = trend['r_squared']
        
        # Replenishment detection
        replenishment = self._detect_replenishments(values)
        analysis.n_replenishments = replenishment['count']
        analysis.avg_replenishment_size = replenishment['avg_size']
        analysis.avg_replenishment_cycle = replenishment['avg_cycle']
        analysis.last_replenishment_weeks_ago = replenishment['last_weeks_ago']
        
        # Stock health scoring
        health = self._calculate_health_score(analysis)
        analysis.health_score = health['score']
        analysis.risk_level = health['risk_level']
        analysis.stockout_probability_4w = health['stockout_prob']
        
        # Classification
        analysis.velocity_class = self._classify_velocity(analysis)
        analysis.pattern_type = self._classify_pattern(values, analysis)
        
        # Anomaly detection
        anomalies = self._detect_anomalies(values)
        analysis.anomaly_periods = anomalies['periods']
        analysis.anomaly_descriptions = anomalies['descriptions']
        
        return analysis
    
    def _calculate_consumption(self, values: np.ndarray) -> Dict[str, float]:
        """Calculate consumption metrics from stock series."""
        # Calculate period-over-period changes
        changes = np.diff(values)
        
        # Consumption is negative change (stock going down)
        # Positive changes are replenishments, exclude them
        consumption = -changes[changes < 0]
        
        if len(consumption) == 0:
            return {
                'avg_consumption': 0.0,
                'volatility': 0.0,
                'weeks_of_stock': float('inf')
            }
        
        avg_consumption = float(np.mean(consumption))
        volatility = float(np.std(consumption) / avg_consumption) if avg_consumption > 0 else 0.0
        
        # Weeks of stock at current consumption rate
        current_stock = values[-1]
        weeks_of_stock = current_stock / avg_consumption if avg_consumption > 0 else float('inf')
        
        return {
            'avg_consumption': avg_consumption,
            'volatility': volatility,
            'weeks_of_stock': weeks_of_stock
        }
    
    def _analyze_trend(self, values: np.ndarray) -> Dict[str, Any]:
        """Analyze overall trend in stock levels."""
        x = np.arange(len(values))
        
        # Linear regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, values)
        
        # Determine direction based on slope significance
        r_squared = r_value ** 2
        
        if r_squared < 0.1:
            direction = "stable"
        elif slope < 0:
            direction = "declining"
        else:
            direction = "growing"
        
        return {
            'direction': direction,
            'slope': float(slope),
            'r_squared': float(r_squared),
            'p_value': float(p_value)
        }
    
    def _detect_replenishments(self, values: np.ndarray) -> Dict[str, Any]:
        """Detect replenishment events (sudden stock increases)."""
        changes = np.diff(values)
        
        # Replenishment = significant positive change
        # Use threshold based on mean stock level
        threshold = np.mean(values) * (self.replenishment_threshold - 1)
        
        replenishment_indices = np.where(changes > threshold)[0]
        replenishment_sizes = changes[replenishment_indices]
        
        count = len(replenishment_indices)
        
        if count == 0:
            return {
                'count': 0,
                'avg_size': 0.0,
                'avg_cycle': 0.0,
                'last_weeks_ago': -1,
                'indices': []
            }
        
        avg_size = float(np.mean(replenishment_sizes))
        
        # Calculate average cycle between replenishments
        if count > 1:
            cycles = np.diff(replenishment_indices)
            avg_cycle = float(np.mean(cycles))
        else:
            avg_cycle = 0.0
        
        # Weeks since last replenishment
        last_weeks_ago = len(values) - 1 - replenishment_indices[-1]
        
        return {
            'count': count,
            'avg_size': avg_size,
            'avg_cycle': avg_cycle,
            'last_weeks_ago': int(last_weeks_ago),
            'indices': replenishment_indices.tolist()
        }

    
    def _calculate_health_score(self, analysis: StockPatternAnalysis) -> Dict[str, Any]:
        """Calculate overall stock health score (0-100)."""
        score = 100.0
        
        # Penalize low weeks of stock
        if analysis.weeks_of_stock < self.critical_weeks:
            score -= 40
        elif analysis.weeks_of_stock < 4:
            score -= 25
        elif analysis.weeks_of_stock < 8:
            score -= 10
        
        # Penalize high consumption volatility
        if analysis.consumption_volatility > 0.5:
            score -= 15
        elif analysis.consumption_volatility > 0.3:
            score -= 8
        
        # Penalize declining trend
        if analysis.trend_direction == "declining" and analysis.trend_r_squared > 0.3:
            score -= 20
        
        # Penalize if overdue for replenishment
        if analysis.avg_replenishment_cycle > 0:
            if analysis.last_replenishment_weeks_ago > analysis.avg_replenishment_cycle * 1.5:
                score -= 15
        
        score = max(0, min(100, score))
        
        # Determine risk level
        if score < 30:
            risk_level = "critical"
        elif score < 50:
            risk_level = "high"
        elif score < 70:
            risk_level = "medium"
        else:
            risk_level = "low"
        
        # Estimate stockout probability in 4 weeks
        if analysis.avg_weekly_consumption > 0:
            stock_in_4w = analysis.current_stock - (4 * analysis.avg_weekly_consumption)
            # Add uncertainty based on volatility
            std_4w = analysis.avg_weekly_consumption * analysis.consumption_volatility * 2
            if std_4w > 0:
                z_score = stock_in_4w / std_4w
                stockout_prob = 1 - stats.norm.cdf(z_score)
            else:
                stockout_prob = 0.0 if stock_in_4w > 0 else 1.0
        else:
            stockout_prob = 0.0
        
        return {
            'score': score,
            'risk_level': risk_level,
            'stockout_prob': min(1.0, max(0.0, stockout_prob))
        }
    
    def _classify_velocity(self, analysis: StockPatternAnalysis) -> str:
        """Classify product velocity based on consumption patterns."""
        if analysis.avg_weekly_consumption == 0:
            return "intermittent"
        
        # Calculate turnover rate (consumption relative to average stock)
        turnover = analysis.avg_weekly_consumption / analysis.mean_stock if analysis.mean_stock > 0 else 0
        
        if turnover > 0.15:  # >15% of stock consumed per week
            return "fast"
        elif turnover > 0.05:  # 5-15%
            return "medium"
        elif turnover > 0.01:  # 1-5%
            return "slow"
        else:
            return "intermittent"
    
    def _classify_pattern(self, values: np.ndarray, analysis: StockPatternAnalysis) -> str:
        """Classify the overall pattern type."""
        # Check for strong declining trend
        if analysis.trend_direction == "declining" and analysis.trend_r_squared > 0.5:
            return "declining"
        
        # Check for erratic behavior (high volatility)
        cv = analysis.std_stock / analysis.mean_stock if analysis.mean_stock > 0 else 0
        if cv > 0.5:
            return "erratic"
        
        # Check for seasonality using autocorrelation
        if len(values) >= 12:
            # Simple seasonality check at lag 4 (monthly in weekly data)
            autocorr = np.corrcoef(values[:-4], values[4:])[0, 1]
            if abs(autocorr) > 0.5:
                return "seasonal"
        
        return "normal"
    
    def _detect_anomalies(self, values: np.ndarray) -> Dict[str, Any]:
        """Detect anomalous periods in the stock series."""
        anomaly_periods = []
        descriptions = []
        
        # Z-score based anomaly detection
        z_scores = stats.zscore(values)
        
        for i, z in enumerate(z_scores):
            if abs(z) > 2.5:
                anomaly_periods.append(i)
                if z > 0:
                    descriptions.append(f"Period {i}: Unusually high stock (z={z:.2f})")
                else:
                    descriptions.append(f"Period {i}: Unusually low stock (z={z:.2f})")
        
        # Detect sudden drops (potential stockout events)
        changes = np.diff(values)
        pct_changes = changes / values[:-1]
        
        for i, pct in enumerate(pct_changes):
            if pct < -0.5:  # >50% drop
                if i + 1 not in anomaly_periods:
                    anomaly_periods.append(i + 1)
                    descriptions.append(f"Period {i+1}: Sudden drop ({pct*100:.1f}%)")
        
        return {
            'periods': sorted(anomaly_periods),
            'descriptions': descriptions
        }
    
    def analyze_all_products(self, 
                            df: pd.DataFrame,
                            product_col: str = 'product_id',
                            stock_col: str = 'stock_level',
                            date_col: str = 'date') -> Dict[str, StockPatternAnalysis]:
        """
        Analyze all products in a long-format dataframe.
        
        Args:
            df: DataFrame with columns for product, stock, and date
            product_col: Column name for product identifier
            stock_col: Column name for stock levels
            date_col: Column name for dates
            
        Returns:
            Dictionary mapping product_id to StockPatternAnalysis
        """
        results = {}
        
        for product_id in df[product_col].unique():
            product_df = df[df[product_col] == product_id].sort_values(date_col)
            stock_series = product_df[stock_col]
            dates = product_df[date_col]
            
            analysis = self.analyze_product(stock_series, str(product_id), dates)
            results[str(product_id)] = analysis
        
        return results
    
    def get_summary_report(self, analyses: Dict[str, StockPatternAnalysis]) -> pd.DataFrame:
        """Generate a summary DataFrame from multiple product analyses."""
        records = []
        
        for product_id, analysis in analyses.items():
            records.append({
                'product_id': product_id,
                'current_stock': analysis.current_stock,
                'weeks_of_stock': analysis.weeks_of_stock,
                'avg_weekly_consumption': analysis.avg_weekly_consumption,
                'trend': analysis.trend_direction,
                'velocity': analysis.velocity_class,
                'pattern': analysis.pattern_type,
                'health_score': analysis.health_score,
                'risk_level': analysis.risk_level,
                'stockout_prob_4w': analysis.stockout_probability_4w,
                'n_replenishments': analysis.n_replenishments,
                'n_anomalies': len(analysis.anomaly_periods)
            })
        
        return pd.DataFrame(records).sort_values('health_score')
    
    def get_critical_products(self, 
                             analyses: Dict[str, StockPatternAnalysis],
                             max_weeks: int = 4) -> List[str]:
        """Get list of products with critical stock levels."""
        critical = []
        
        for product_id, analysis in analyses.items():
            if analysis.risk_level in ['critical', 'high']:
                critical.append(product_id)
            elif analysis.weeks_of_stock < max_weeks:
                critical.append(product_id)
        
        return critical
