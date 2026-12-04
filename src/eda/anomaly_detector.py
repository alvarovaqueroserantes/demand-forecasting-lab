"""
Anomaly and Replenishment Detector
==================================
Specialized detection for retail stock anomalies:
- Replenishment events (stock arrivals)
- Unexpected depletions
- Data quality issues
- Seasonal anomalies
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from scipy import stats
from scipy.signal import find_peaks
import logging

logger = logging.getLogger(__name__)


@dataclass
class ReplenishmentEvent:
    """Detected replenishment event."""
    period_index: int
    date: Optional[str] = None
    stock_before: float = 0.0
    stock_after: float = 0.0
    quantity_added: float = 0.0
    pct_increase: float = 0.0
    confidence: float = 0.0


@dataclass
class AnomalyEvent:
    """Detected anomaly in stock data."""
    period_index: int
    date: Optional[str] = None
    anomaly_type: str = "unknown"  # "spike", "drop", "outlier", "data_quality"
    severity: str = "low"  # "critical", "high", "medium", "low"
    value: float = 0.0
    expected_range: Tuple[float, float] = (0.0, 0.0)
    description: str = ""


class ReplenishmentDetector:
    """
    Detects stock replenishment events with high accuracy.
    
    Uses multiple signals:
    - Absolute increase threshold
    - Percentage increase threshold
    - Pattern break detection
    - Historical replenishment patterns
    """
    
    def __init__(self,
                 min_absolute_increase: float = 100,
                 min_pct_increase: float = 0.3,
                 use_adaptive_threshold: bool = True):
        """
        Args:
            min_absolute_increase: Minimum units added to count as replenishment
            min_pct_increase: Minimum percentage increase (0.3 = 30%)
            use_adaptive_threshold: Adapt thresholds based on product patterns
        """
        self.min_absolute_increase = min_absolute_increase
        self.min_pct_increase = min_pct_increase
        self.use_adaptive_threshold = use_adaptive_threshold
    
    def detect(self, 
               stock_series: pd.Series,
               dates: Optional[pd.Series] = None) -> List[ReplenishmentEvent]:
        """
        Detect replenishment events in a stock series.
        
        Args:
            stock_series: Time series of stock levels
            dates: Optional corresponding dates
            
        Returns:
            List of ReplenishmentEvent objects
        """
        values = stock_series.values.astype(float)
        events = []
        
        if len(values) < 2:
            return events
        
        # Calculate changes
        changes = np.diff(values)
        
        # Adaptive threshold based on typical consumption
        if self.use_adaptive_threshold:
            # Consumption is negative changes
            consumption = -changes[changes < 0]
            if len(consumption) > 0:
                typical_consumption = np.median(consumption)
                adaptive_threshold = max(
                    self.min_absolute_increase,
                    typical_consumption * 2  # At least 2x typical consumption
                )
            else:
                adaptive_threshold = self.min_absolute_increase
        else:
            adaptive_threshold = self.min_absolute_increase
        
        for i, change in enumerate(changes):
            if change <= 0:
                continue
            
            stock_before = values[i]
            stock_after = values[i + 1]
            pct_increase = change / stock_before if stock_before > 0 else float('inf')
            
            # Check if this qualifies as replenishment
            is_replenishment = (
                change >= adaptive_threshold or
                pct_increase >= self.min_pct_increase
            )
            
            if is_replenishment:
                # Calculate confidence based on how clearly it's a replenishment
                confidence = self._calculate_confidence(
                    change, pct_increase, adaptive_threshold, values
                )
                
                event = ReplenishmentEvent(
                    period_index=i + 1,
                    date=str(dates.iloc[i + 1]) if dates is not None else None,
                    stock_before=float(stock_before),
                    stock_after=float(stock_after),
                    quantity_added=float(change),
                    pct_increase=float(pct_increase),
                    confidence=confidence
                )
                events.append(event)
        
        return events
    
    def _calculate_confidence(self, 
                             change: float, 
                             pct_increase: float,
                             threshold: float,
                             values: np.ndarray) -> float:
        """Calculate confidence score for replenishment detection."""
        confidence = 0.5  # Base confidence
        
        # Higher confidence for larger increases
        if change > threshold * 2:
            confidence += 0.2
        if pct_increase > 0.5:
            confidence += 0.15
        if pct_increase > 1.0:
            confidence += 0.1
        
        # Check if this breaks the typical pattern
        typical_change = np.median(np.diff(values))
        if change > abs(typical_change) * 5:
            confidence += 0.1
        
        return min(1.0, confidence)
    
    def get_replenishment_pattern(self, 
                                  events: List[ReplenishmentEvent]) -> Dict[str, Any]:
        """Analyze the pattern of replenishment events."""
        if len(events) == 0:
            return {
                'count': 0,
                'avg_quantity': 0.0,
                'avg_cycle': 0.0,
                'regularity': 'none',
                'next_expected_period': None
            }
        
        quantities = [e.quantity_added for e in events]
        periods = [e.period_index for e in events]
        
        avg_quantity = float(np.mean(quantities))
        
        if len(periods) > 1:
            cycles = np.diff(periods)
            avg_cycle = float(np.mean(cycles))
            cycle_std = float(np.std(cycles))
            
            # Determine regularity
            cv = cycle_std / avg_cycle if avg_cycle > 0 else float('inf')
            if cv < 0.2:
                regularity = 'very_regular'
            elif cv < 0.4:
                regularity = 'regular'
            elif cv < 0.6:
                regularity = 'somewhat_regular'
            else:
                regularity = 'irregular'
            
            # Predict next replenishment
            next_expected = periods[-1] + int(round(avg_cycle))
        else:
            avg_cycle = 0.0
            regularity = 'insufficient_data'
            next_expected = None
        
        return {
            'count': len(events),
            'avg_quantity': avg_quantity,
            'avg_cycle': avg_cycle,
            'regularity': regularity,
            'next_expected_period': next_expected
        }


class AnomalyDetector:
    """
    Comprehensive anomaly detection for retail stock data.
    
    Detects:
    - Statistical outliers
    - Unexpected spikes/drops
    - Data quality issues
    - Pattern breaks
    """
    
    def __init__(self,
                 z_threshold: float = 2.5,
                 iqr_multiplier: float = 1.5,
                 min_drop_pct: float = 0.4):
        """
        Args:
            z_threshold: Z-score threshold for outlier detection
            iqr_multiplier: IQR multiplier for robust outlier detection
            min_drop_pct: Minimum percentage drop to flag as anomaly
        """
        self.z_threshold = z_threshold
        self.iqr_multiplier = iqr_multiplier
        self.min_drop_pct = min_drop_pct
    
    def detect(self,
               stock_series: pd.Series,
               dates: Optional[pd.Series] = None,
               exclude_replenishments: bool = True) -> List[AnomalyEvent]:
        """
        Detect anomalies in stock series.
        
        Args:
            stock_series: Time series of stock levels
            dates: Optional corresponding dates
            exclude_replenishments: Don't flag replenishments as anomalies
            
        Returns:
            List of AnomalyEvent objects
        """
        values = stock_series.values.astype(float)
        anomalies = []
        
        if len(values) < 5:
            return anomalies
        
        # Detect replenishments to exclude
        if exclude_replenishments:
            replenishment_detector = ReplenishmentDetector()
            replenishment_events = replenishment_detector.detect(stock_series, dates)
            replenishment_periods = {e.period_index for e in replenishment_events}
        else:
            replenishment_periods = set()
        
        # Statistical outlier detection
        outliers = self._detect_statistical_outliers(values)
        for idx, (lower, upper) in outliers:
            if idx in replenishment_periods:
                continue
            
            value = values[idx]
            if value > upper:
                anomaly_type = "spike"
                severity = "high" if value > upper * 1.5 else "medium"
            else:
                anomaly_type = "drop"
                severity = "critical" if value < lower * 0.5 else "high"
            
            anomalies.append(AnomalyEvent(
                period_index=idx,
                date=str(dates.iloc[idx]) if dates is not None else None,
                anomaly_type=anomaly_type,
                severity=severity,
                value=float(value),
                expected_range=(float(lower), float(upper)),
                description=f"Value {value:.0f} outside expected range [{lower:.0f}, {upper:.0f}]"
            ))
        
        # Sudden drop detection
        drops = self._detect_sudden_drops(values)
        for idx, pct_drop in drops:
            if idx in replenishment_periods:
                continue
            if any(a.period_index == idx for a in anomalies):
                continue
            
            severity = "critical" if pct_drop > 0.6 else "high"
            
            anomalies.append(AnomalyEvent(
                period_index=idx,
                date=str(dates.iloc[idx]) if dates is not None else None,
                anomaly_type="sudden_drop",
                severity=severity,
                value=float(values[idx]),
                expected_range=(float(values[idx-1] * 0.7), float(values[idx-1])),
                description=f"Sudden {pct_drop*100:.1f}% drop from previous period"
            ))
        
        # Data quality issues
        quality_issues = self._detect_data_quality_issues(values)
        for idx, issue_type in quality_issues:
            anomalies.append(AnomalyEvent(
                period_index=idx,
                date=str(dates.iloc[idx]) if dates is not None else None,
                anomaly_type="data_quality",
                severity="medium",
                value=float(values[idx]) if not np.isnan(values[idx]) else 0.0,
                description=f"Data quality issue: {issue_type}"
            ))
        
        return sorted(anomalies, key=lambda x: x.period_index)
    
    def _detect_statistical_outliers(self, values: np.ndarray) -> List[Tuple[int, Tuple[float, float]]]:
        """Detect outliers using both Z-score and IQR methods."""
        outliers = []
        
        # Z-score method
        z_scores = stats.zscore(values)
        
        # IQR method
        q1, q3 = np.percentile(values, [25, 75])
        iqr = q3 - q1
        lower_bound = q1 - self.iqr_multiplier * iqr
        upper_bound = q3 + self.iqr_multiplier * iqr
        
        for i, (val, z) in enumerate(zip(values, z_scores)):
            is_z_outlier = abs(z) > self.z_threshold
            is_iqr_outlier = val < lower_bound or val > upper_bound
            
            if is_z_outlier or is_iqr_outlier:
                outliers.append((i, (lower_bound, upper_bound)))
        
        return outliers
    
    def _detect_sudden_drops(self, values: np.ndarray) -> List[Tuple[int, float]]:
        """Detect sudden drops in stock levels."""
        drops = []
        
        for i in range(1, len(values)):
            if values[i-1] > 0:
                pct_change = (values[i] - values[i-1]) / values[i-1]
                if pct_change < -self.min_drop_pct:
                    drops.append((i, abs(pct_change)))
        
        return drops
    
    def _detect_data_quality_issues(self, values: np.ndarray) -> List[Tuple[int, str]]:
        """Detect data quality issues."""
        issues = []
        
        for i, val in enumerate(values):
            if np.isnan(val):
                issues.append((i, "missing_value"))
            elif val < 0:
                issues.append((i, "negative_stock"))
            elif val == 0 and i > 0 and values[i-1] > 100:
                issues.append((i, "suspicious_zero"))
        
        return issues
    
    def get_anomaly_summary(self, anomalies: List[AnomalyEvent]) -> Dict[str, Any]:
        """Generate summary of detected anomalies."""
        if not anomalies:
            return {
                'total_count': 0,
                'by_type': {},
                'by_severity': {},
                'critical_periods': []
            }
        
        by_type = {}
        by_severity = {}
        critical_periods = []
        
        for a in anomalies:
            by_type[a.anomaly_type] = by_type.get(a.anomaly_type, 0) + 1
            by_severity[a.severity] = by_severity.get(a.severity, 0) + 1
            
            if a.severity == 'critical':
                critical_periods.append(a.period_index)
        
        return {
            'total_count': len(anomalies),
            'by_type': by_type,
            'by_severity': by_severity,
            'critical_periods': critical_periods
        }
