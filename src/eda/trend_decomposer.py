"""
Trend and Seasonality Decomposer
================================
Advanced decomposition for retail stock time series:
- STL decomposition
- Multiple seasonality detection
- Trend extraction
- Residual analysis
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from scipy import stats
from scipy.signal import periodogram
import logging

logger = logging.getLogger(__name__)


@dataclass
class DecompositionResult:
    """Results of time series decomposition."""
    # Components
    trend: np.ndarray = None
    seasonal: np.ndarray = None
    residual: np.ndarray = None
    
    # Trend metrics
    trend_direction: str = "stable"
    trend_strength: float = 0.0
    trend_change_points: List[int] = None
    
    # Seasonality metrics
    seasonal_strength: float = 0.0
    dominant_period: int = 0
    seasonal_periods: List[int] = None
    
    # Residual metrics
    residual_std: float = 0.0
    residual_autocorr: float = 0.0
    noise_ratio: float = 0.0
    
    def __post_init__(self):
        if self.trend_change_points is None:
            self.trend_change_points = []
        if self.seasonal_periods is None:
            self.seasonal_periods = []


class TrendDecomposer:
    """
    Decomposes retail stock time series into trend, seasonality, and residuals.
    
    Handles:
    - Short time series (< 2 full seasons)
    - Multiple seasonality patterns
    - Trend change points
    - Non-stationary data
    """
    
    def __init__(self,
                 default_period: int = 4,  # Weekly data: 4 weeks = monthly
                 robust: bool = True):
        """
        Args:
            default_period: Default seasonal period if not detected
            robust: Use robust decomposition (handles outliers)
        """
        self.default_period = default_period
        self.robust = robust
    
    def decompose(self, 
                  series: pd.Series,
                  period: Optional[int] = None) -> DecompositionResult:
        """
        Decompose time series into components.
        
        Args:
            series: Time series to decompose
            period: Seasonal period (auto-detected if None)
            
        Returns:
            DecompositionResult with all components and metrics
        """
        values = series.dropna().values.astype(float)
        n = len(values)
        
        result = DecompositionResult()
        
        if n < 6:
            logger.warning("Series too short for decomposition")
            result.trend = values.copy()
            result.seasonal = np.zeros(n)
            result.residual = np.zeros(n)
            return result
        
        # Detect seasonal period if not provided
        if period is None:
            period = self._detect_period(values)
        
        # Perform decomposition
        try:
            trend, seasonal, residual = self._stl_decompose(values, period)
        except Exception as e:
            logger.warning(f"STL decomposition failed: {e}, using simple decomposition")
            trend, seasonal, residual = self._simple_decompose(values, period)
        
        result.trend = trend
        result.seasonal = seasonal
        result.residual = residual
        
        # Analyze trend
        trend_analysis = self._analyze_trend(trend)
        result.trend_direction = trend_analysis['direction']
        result.trend_strength = trend_analysis['strength']
        result.trend_change_points = trend_analysis['change_points']
        
        # Analyze seasonality
        seasonal_analysis = self._analyze_seasonality(seasonal, values)
        result.seasonal_strength = seasonal_analysis['strength']
        result.dominant_period = period
        result.seasonal_periods = seasonal_analysis['periods']
        
        # Analyze residuals
        residual_analysis = self._analyze_residuals(residual, values)
        result.residual_std = residual_analysis['std']
        result.residual_autocorr = residual_analysis['autocorr']
        result.noise_ratio = residual_analysis['noise_ratio']
        
        return result
    
    def _detect_period(self, values: np.ndarray) -> int:
        """Detect dominant seasonal period using spectral analysis."""
        n = len(values)
        
        if n < 8:
            return self.default_period
        
        try:
            # Compute periodogram
            freqs, power = periodogram(values - np.mean(values))
            
            # Find peaks in power spectrum
            if len(power) > 3:
                # Exclude very low frequencies (trend)
                min_freq_idx = max(1, len(freqs) // 10)
                power_subset = power[min_freq_idx:]
                freqs_subset = freqs[min_freq_idx:]
                
                if len(power_subset) > 0:
                    peak_idx = np.argmax(power_subset)
                    dominant_freq = freqs_subset[peak_idx]
                    
                    if dominant_freq > 0:
                        period = int(round(1 / dominant_freq))
                        # Sanity check
                        if 2 <= period <= n // 2:
                            return period
        except Exception as e:
            logger.debug(f"Period detection failed: {e}")
        
        return self.default_period
    
    def _stl_decompose(self, 
                       values: np.ndarray, 
                       period: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """STL decomposition using statsmodels."""
        try:
            from statsmodels.tsa.seasonal import STL
            
            # STL requires at least 2 full periods
            if len(values) < period * 2:
                return self._simple_decompose(values, period)
            
            stl = STL(values, period=period, robust=self.robust)
            result = stl.fit()
            
            return result.trend, result.seasonal, result.resid
        except ImportError:
            return self._simple_decompose(values, period)
    
    def _simple_decompose(self,
                          values: np.ndarray,
                          period: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Simple moving average decomposition."""
        n = len(values)
        
        # Trend: centered moving average
        if period % 2 == 0:
            # Even period: use 2xMA
            ma1 = np.convolve(values, np.ones(period)/period, mode='valid')
            ma2 = np.convolve(ma1, np.ones(2)/2, mode='valid')
            trend = np.full(n, np.nan)
            start = period // 2
            trend[start:start+len(ma2)] = ma2
        else:
            ma = np.convolve(values, np.ones(period)/period, mode='valid')
            trend = np.full(n, np.nan)
            start = period // 2
            trend[start:start+len(ma)] = ma
        
        # Fill NaN at edges
        trend = pd.Series(trend).interpolate(method='linear').fillna(method='bfill').fillna(method='ffill').values
        
        # Detrended series
        detrended = values - trend
        
        # Seasonal: average by position in cycle
        seasonal = np.zeros(n)
        for i in range(period):
            indices = np.arange(i, n, period)
            seasonal[indices] = np.mean(detrended[indices])
        
        # Center seasonal component
        seasonal = seasonal - np.mean(seasonal)
        
        # Residual
        residual = values - trend - seasonal
        
        return trend, seasonal, residual
    
    def _analyze_trend(self, trend: np.ndarray) -> Dict[str, Any]:
        """Analyze trend component."""
        n = len(trend)
        x = np.arange(n)
        
        # Linear regression for overall direction
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, trend)
        
        # Trend strength (variance explained by trend)
        total_var = np.var(trend)
        linear_fit = slope * x + intercept
        residual_var = np.var(trend - linear_fit)
        strength = 1 - (residual_var / total_var) if total_var > 0 else 0
        
        # Direction
        if abs(slope) < 0.01 * np.mean(np.abs(trend)):
            direction = "stable"
        elif slope > 0:
            direction = "increasing"
        else:
            direction = "decreasing"
        
        # Change point detection (simple method)
        change_points = self._detect_change_points(trend)
        
        return {
            'direction': direction,
            'strength': float(strength),
            'slope': float(slope),
            'change_points': change_points
        }
    
    def _detect_change_points(self, trend: np.ndarray, min_segment: int = 5) -> List[int]:
        """Detect trend change points using piecewise linear regression."""
        n = len(trend)
        change_points = []
        
        if n < min_segment * 2:
            return change_points
        
        # Simple method: look for sign changes in local slope
        window = max(3, n // 10)
        
        for i in range(window, n - window):
            left_slope = (trend[i] - trend[i-window]) / window
            right_slope = (trend[i+window] - trend[i]) / window
            
            # Significant direction change
            if left_slope * right_slope < 0 and abs(left_slope - right_slope) > 0.1 * np.std(trend):
                # Avoid detecting points too close together
                if not change_points or i - change_points[-1] >= min_segment:
                    change_points.append(i)
        
        return change_points
    
    def _analyze_seasonality(self, seasonal: np.ndarray, original: np.ndarray) -> Dict[str, Any]:
        """Analyze seasonal component."""
        # Seasonal strength
        var_seasonal = np.var(seasonal)
        var_original = np.var(original)
        strength = var_seasonal / var_original if var_original > 0 else 0
        
        # Detect multiple periods using autocorrelation
        periods = self._detect_multiple_periods(original)
        
        return {
            'strength': float(strength),
            'periods': periods
        }
    
    def _detect_multiple_periods(self, values: np.ndarray, max_lag: int = None) -> List[int]:
        """Detect multiple seasonal periods using autocorrelation."""
        n = len(values)
        if max_lag is None:
            max_lag = min(n // 2, 26)  # Max 6 months for weekly data
        
        if n < 10:
            return []
        
        # Compute autocorrelation
        values_centered = values - np.mean(values)
        autocorr = np.correlate(values_centered, values_centered, mode='full')
        autocorr = autocorr[n-1:n-1+max_lag+1]
        autocorr = autocorr / autocorr[0]  # Normalize
        
        # Find peaks in autocorrelation
        periods = []
        threshold = 2 / np.sqrt(n)  # Significance threshold
        
        for lag in range(2, max_lag):
            if autocorr[lag] > threshold:
                # Check if it's a local maximum
                if lag > 0 and lag < len(autocorr) - 1:
                    if autocorr[lag] > autocorr[lag-1] and autocorr[lag] > autocorr[lag+1]:
                        periods.append(lag)
        
        return periods[:3]  # Return top 3 periods
    
    def _analyze_residuals(self, residual: np.ndarray, original: np.ndarray) -> Dict[str, Any]:
        """Analyze residual component."""
        std = float(np.std(residual))
        
        # Autocorrelation of residuals (should be low for good decomposition)
        if len(residual) > 2:
            autocorr = np.corrcoef(residual[:-1], residual[1:])[0, 1]
        else:
            autocorr = 0.0
        
        # Noise ratio
        var_residual = np.var(residual)
        var_original = np.var(original)
        noise_ratio = var_residual / var_original if var_original > 0 else 0
        
        return {
            'std': std,
            'autocorr': float(autocorr) if not np.isnan(autocorr) else 0.0,
            'noise_ratio': float(noise_ratio)
        }
    
    def get_forecast_components(self, 
                               result: DecompositionResult,
                               horizon: int) -> Dict[str, np.ndarray]:
        """
        Project decomposition components for forecasting.
        
        Args:
            result: DecompositionResult from decompose()
            horizon: Number of periods to forecast
            
        Returns:
            Dictionary with projected trend, seasonal, and combined forecast
        """
        n = len(result.trend)
        
        # Project trend (linear extrapolation)
        x = np.arange(n)
        slope, intercept, _, _, _ = stats.linregress(x[-min(10, n):], result.trend[-min(10, n):])
        
        future_x = np.arange(n, n + horizon)
        trend_forecast = slope * future_x + intercept
        
        # Project seasonality (repeat pattern)
        period = result.dominant_period if result.dominant_period > 0 else 4
        seasonal_pattern = result.seasonal[-period:]
        seasonal_forecast = np.tile(seasonal_pattern, (horizon // period) + 1)[:horizon]
        
        # Combined forecast
        combined = trend_forecast + seasonal_forecast
        
        return {
            'trend': trend_forecast,
            'seasonal': seasonal_forecast,
            'combined': combined
        }
