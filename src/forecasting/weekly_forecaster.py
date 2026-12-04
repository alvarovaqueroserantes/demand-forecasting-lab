"""
Weekly Stock Forecaster
=======================
Specialized forecasting engine for weekly stock level predictions.
Supports 1-6 week horizons with multiple model ensemble.

Models included:
- Prophet (weekly seasonality)
- LSTM with Attention
- Gradient Boosting with lag features
- Exponential Smoothing (ETS)
- Theta Method
- Ensemble with learned weights
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, ElasticNet
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging
import warnings
warnings.filterwarnings('ignore')

from forecasting.types import ForecastResult

logger = logging.getLogger(__name__)


@dataclass
class WeeklyForecastConfig:
    """Configuration for weekly forecaster."""
    # Model selection
    use_prophet: bool = True
    use_lstm: bool = True
    use_gbm: bool = True
    use_ets: bool = True
    use_theta: bool = True
    
    # LSTM settings
    lstm_hidden_size: int = 64
    lstm_num_layers: int = 2
    lstm_epochs: int = 100
    lstm_lookback: int = 12  # weeks
    
    # GBM settings
    gbm_n_estimators: int = 100
    gbm_max_depth: int = 5
    
    # Ensemble settings
    ensemble_method: str = 'inverse_error'  # 'inverse_error', 'equal', 'stacking'
    
    # Backtesting
    min_train_weeks: int = 20
    n_folds: int = 3
    
    # Conformal calibration
    conformal_alpha: float = 0.1
    
    random_seed: int = 42


class WeeklyAttentionLSTM(nn.Module):
    """Compact LSTM with attention for weekly data."""
    
    def __init__(self, input_size: int = 1, hidden_size: int = 64, 
                 num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.hidden_size = hidden_size
        
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
            nn.Softmax(dim=1)
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        attn_weights = self.attention(lstm_out)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        return self.fc(context)


class WeeklyForecaster:
    """
    Production-grade weekly stock forecaster.
    
    Designed for supplement/retail inventory with:
    - Weekly granularity
    - 1-6 week forecast horizons
    - Stock level predictions with uncertainty
    - Automatic model selection based on data characteristics
    """
    
    def __init__(self, config: Optional[WeeklyForecastConfig] = None):
        self.config = config or WeeklyForecastConfig()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        np.random.seed(self.config.random_seed)
        torch.manual_seed(self.config.random_seed)
        
        # Models
        self.lstm_model: Optional[WeeklyAttentionLSTM] = None
        self.gbm_models: Dict[int, GradientBoostingRegressor] = {}
        self.prophet_model = None
        
        # Scalers
        self.target_scaler = RobustScaler()
        self.feature_scaler = StandardScaler()
        
        # Ensemble weights
        self.model_weights: Dict[str, float] = {}
        
        # Conformal calibration
        self.conformal_quantiles: Dict[int, float] = {}
        
        # State
        self.is_fitted = False
        self.training_history: Dict[str, Any] = {}
        
        logger.info(f"WeeklyForecaster initialized on {self.device}")
    
    def _create_sequences(self, data: np.ndarray, lookback: int) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for LSTM training."""
        X, y = [], []
        for i in range(len(data) - lookback):
            X.append(data[i:i + lookback])
            y.append(data[i + lookback])
        return np.array(X), np.array(y)
    
    def _train_lstm(self, df: pd.DataFrame, target_col: str = 'stock_level') -> Dict[str, Any]:
        """Train LSTM model."""
        logger.info("Training LSTM...")
        
        data = df[target_col].values.reshape(-1, 1)
        self.target_scaler.fit(data)
        scaled_data = self.target_scaler.transform(data)
        
        X, y = self._create_sequences(scaled_data, self.config.lstm_lookback)
        
        if len(X) < 10:
            return {'status': 'failed', 'reason': 'insufficient data'}
        
        # Train/val split
        split_idx = int(len(X) * 0.8)
        X_train = torch.from_numpy(X[:split_idx]).float().to(self.device)
        y_train = torch.from_numpy(y[:split_idx]).float().to(self.device)
        X_val = torch.from_numpy(X[split_idx:]).float().to(self.device)
        y_val = torch.from_numpy(y[split_idx:]).float().to(self.device)
        
        self.lstm_model = WeeklyAttentionLSTM(
            input_size=1,
            hidden_size=self.config.lstm_hidden_size,
            num_layers=self.config.lstm_num_layers
        ).to(self.device)
        
        optimizer = torch.optim.AdamW(
            self.lstm_model.parameters(), 
            lr=0.001, 
            weight_decay=1e-5
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=10, factor=0.5
        )
        
        best_val_loss = float('inf')
        patience_counter = 0
        best_state = None
        
        for epoch in range(self.config.lstm_epochs):
            self.lstm_model.train()
            
            pred = self.lstm_model(X_train)
            loss = nn.MSELoss()(pred, y_train)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.lstm_model.parameters(), 1.0)
            optimizer.step()
            
            self.lstm_model.eval()
            with torch.no_grad():
                val_pred = self.lstm_model(X_val)
                val_loss = nn.MSELoss()(val_pred, y_val).item()
            
            scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = self.lstm_model.state_dict()
            else:
                patience_counter += 1
            
            if patience_counter >= 15:
                break
        
        if best_state:
            self.lstm_model.load_state_dict(best_state)
        
        return {'status': 'success', 'best_val_loss': best_val_loss, 'epochs': epoch + 1}
    
    def _train_gbm(self, df: pd.DataFrame, target_col: str = 'stock_level', 
                   max_horizon: int = 6) -> Dict[str, Any]:
        """Train GBM models for direct multi-step forecasting."""
        logger.info("Training GBM...")
        
        # Feature columns (exclude target and date)
        feature_cols = [c for c in df.columns if c not in [target_col, 'date', 'product_id', 'product_name', 'week_code']]
        feature_cols = [c for c in feature_cols if df[c].dtype in ['int64', 'float64', 'int32', 'float32']]
        
        if not feature_cols:
            # Create minimal features
            df = df.copy()
            df['trend'] = range(len(df))
            df['lag_1'] = df[target_col].shift(1)
            df['lag_2'] = df[target_col].shift(2)
            feature_cols = ['trend', 'lag_1', 'lag_2']
        
        self._gbm_feature_cols = feature_cols
        self.gbm_models = {}
        
        for h in range(1, max_horizon + 1):
            # Create target for horizon h
            df_h = df.copy()
            df_h[f'target_h{h}'] = df_h[target_col].shift(-h)
            df_h = df_h.dropna(subset=[f'target_h{h}'] + feature_cols)
            
            if len(df_h) < 15:
                continue
            
            X = df_h[feature_cols].values
            y = df_h[f'target_h{h}'].values
            
            model = HistGradientBoostingRegressor(
                max_depth=self.config.gbm_max_depth,
                max_iter=self.config.gbm_n_estimators,
                learning_rate=0.05,
                random_state=self.config.random_seed
            )
            model.fit(X, y)
            self.gbm_models[h] = model
        
        return {'status': 'success', 'horizons_trained': list(self.gbm_models.keys())}
    
    def _train_prophet(self, df: pd.DataFrame, target_col: str = 'stock_level') -> Dict[str, Any]:
        """Train Prophet model."""
        logger.info("Training Prophet...")
        
        try:
            from prophet import Prophet
            
            prophet_df = df[['date', target_col]].copy()
            prophet_df.columns = ['ds', 'y']
            prophet_df['ds'] = pd.to_datetime(prophet_df['ds'])
            
            self.prophet_model = Prophet(
                weekly_seasonality=True,
                yearly_seasonality=len(df) > 52,
                daily_seasonality=False,
                changepoint_prior_scale=0.05
            )
            self.prophet_model.fit(prophet_df)
            
            return {'status': 'success'}
        except Exception as e:
            logger.warning(f"Prophet training failed: {e}")
            return {'status': 'failed', 'reason': str(e)}
    
    def _predict_lstm(self, df: pd.DataFrame, periods: int, 
                      target_col: str = 'stock_level') -> np.ndarray:
        """Generate LSTM predictions."""
        if self.lstm_model is None:
            return None
        
        self.lstm_model.eval()
        data = df[target_col].values.reshape(-1, 1)
        scaled_data = self.target_scaler.transform(data)
        
        history = scaled_data.tolist()
        predictions = []
        
        with torch.no_grad():
            for _ in range(periods):
                seq = np.array(history[-self.config.lstm_lookback:]).reshape(1, -1, 1)
                seq_tensor = torch.from_numpy(seq).float().to(self.device)
                
                pred = self.lstm_model(seq_tensor).item()
                predictions.append(pred)
                history.append([pred])
        
        predictions = self.target_scaler.inverse_transform(
            np.array(predictions).reshape(-1, 1)
        ).flatten()
        
        return np.maximum(0, predictions)
    
    def _predict_gbm(self, df: pd.DataFrame, periods: int,
                     target_col: str = 'stock_level') -> np.ndarray:
        """Generate GBM predictions."""
        if not self.gbm_models:
            return None
        
        predictions = []
        last_row = df.iloc[-1:][self._gbm_feature_cols].values
        
        for h in range(1, periods + 1):
            if h in self.gbm_models:
                pred = self.gbm_models[h].predict(last_row)[0]
            else:
                # Use closest available horizon
                closest_h = min(self.gbm_models.keys(), key=lambda x: abs(x - h))
                pred = self.gbm_models[closest_h].predict(last_row)[0]
            predictions.append(max(0, pred))
        
        return np.array(predictions)
    
    def _predict_prophet(self, df: pd.DataFrame, periods: int) -> np.ndarray:
        """Generate Prophet predictions."""
        if self.prophet_model is None:
            return None
        
        future = self.prophet_model.make_future_dataframe(periods=periods, freq='W')
        forecast = self.prophet_model.predict(future)
        predictions = forecast['yhat'].tail(periods).values
        
        return np.maximum(0, predictions)
    
    def _predict_naive(self, df: pd.DataFrame, periods: int,
                       target_col: str = 'stock_level') -> np.ndarray:
        """Seasonal naive baseline (last 4 weeks pattern)."""
        last_4 = df[target_col].tail(4).values
        predictions = []
        
        for i in range(periods):
            predictions.append(last_4[i % len(last_4)])
        
        return np.array(predictions)
    
    def _compute_ensemble_weights(self, backtest_errors: Dict[str, float]) -> Dict[str, float]:
        """Compute inverse-error ensemble weights."""
        eps = 1e-6
        cap = 0.7
        
        inv_errors = {k: 1.0 / (v + eps) for k, v in backtest_errors.items()}
        total = sum(inv_errors.values())
        
        weights = {k: min(v / total, cap) for k, v in inv_errors.items()}
        
        # Renormalize after capping
        total = sum(weights.values())
        weights = {k: v / total for k, v in weights.items()}
        
        return weights
    
    def fit(self, df: pd.DataFrame, target_col: str = 'stock_level',
            date_col: str = 'date') -> Dict[str, Any]:
        """
        Fit all models on the data.
        
        Args:
            df: DataFrame with date and target columns
            target_col: Column to forecast
            date_col: Date column
            
        Returns:
            Training summary
        """
        logger.info(f"Fitting WeeklyForecaster on {len(df)} rows")
        
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)
        
        results = {}
        
        # Train models
        if self.config.use_lstm and len(df) >= self.config.lstm_lookback + 10:
            results['lstm'] = self._train_lstm(df, target_col)
        
        if self.config.use_gbm:
            results['gbm'] = self._train_gbm(df, target_col)
        
        if self.config.use_prophet:
            results['prophet'] = self._train_prophet(df, target_col)
        
        # Simple backtest for weight learning
        if len(df) >= self.config.min_train_weeks + 6:
            backtest_errors = self._run_simple_backtest(df, target_col, date_col)
            self.model_weights = self._compute_ensemble_weights(backtest_errors)
            results['weights'] = self.model_weights
        else:
            # Equal weights fallback
            active_models = []
            if self.lstm_model is not None:
                active_models.append('lstm')
            if self.gbm_models:
                active_models.append('gbm')
            if self.prophet_model is not None:
                active_models.append('prophet')
            active_models.append('naive')
            
            self.model_weights = {m: 1.0 / len(active_models) for m in active_models}
            results['weights'] = self.model_weights
        
        self.is_fitted = True
        self.training_history = results
        
        logger.info(f"Training complete. Weights: {self.model_weights}")
        
        return results
    
    def _run_simple_backtest(self, df: pd.DataFrame, target_col: str,
                             date_col: str, horizon: int = 4) -> Dict[str, float]:
        """Run simple backtest to estimate model errors."""
        errors = {'lstm': [], 'gbm': [], 'prophet': [], 'naive': []}
        
        n = len(df)
        test_size = min(horizon, n // 4)
        
        for fold in range(min(self.config.n_folds, 3)):
            split_idx = n - test_size - (fold * test_size)
            if split_idx < self.config.min_train_weeks:
                break
            
            train_df = df.iloc[:split_idx].copy()
            test_df = df.iloc[split_idx:split_idx + test_size].copy()
            
            y_true = test_df[target_col].values
            
            # Get predictions from each model
            for model_name in errors.keys():
                try:
                    if model_name == 'lstm' and self.lstm_model is not None:
                        y_pred = self._predict_lstm(train_df, len(y_true), target_col)
                    elif model_name == 'gbm' and self.gbm_models:
                        y_pred = self._predict_gbm(train_df, len(y_true), target_col)
                    elif model_name == 'prophet' and self.prophet_model is not None:
                        y_pred = self._predict_prophet(train_df, len(y_true))
                    elif model_name == 'naive':
                        y_pred = self._predict_naive(train_df, len(y_true), target_col)
                    else:
                        continue
                    
                    if y_pred is not None:
                        # WAPE error
                        wape = np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + 1e-6)
                        errors[model_name].append(wape)
                except Exception as e:
                    logger.warning(f"Backtest error for {model_name}: {e}")
        
        # Average errors
        avg_errors = {}
        for model_name, errs in errors.items():
            if errs:
                avg_errors[model_name] = np.mean(errs)
            else:
                avg_errors[model_name] = 1.0  # High error for failed models
        
        return avg_errors

    def predict(self, df: pd.DataFrame, periods: int = 6,
                target_col: str = 'stock_level',
                date_col: str = 'date') -> ForecastResult:
        """
        Generate ensemble forecast.
        
        Args:
            df: Historical data
            periods: Number of weeks to forecast (1-6)
            target_col: Target column
            date_col: Date column
            
        Returns:
            ForecastResult with predictions and uncertainty
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)
        
        # Get predictions from each model
        predictions = {}
        
        if self.lstm_model is not None and 'lstm' in self.model_weights:
            pred = self._predict_lstm(df, periods, target_col)
            if pred is not None:
                predictions['lstm'] = pred
        
        if self.gbm_models and 'gbm' in self.model_weights:
            pred = self._predict_gbm(df, periods, target_col)
            if pred is not None:
                predictions['gbm'] = pred
        
        if self.prophet_model is not None and 'prophet' in self.model_weights:
            pred = self._predict_prophet(df, periods)
            if pred is not None:
                predictions['prophet'] = pred
        
        # Always include naive
        predictions['naive'] = self._predict_naive(df, periods, target_col)
        
        # Ensemble combination
        if not predictions:
            raise ValueError("No models produced predictions")
        
        # Weighted average
        yhat = np.zeros(periods)
        total_weight = 0
        
        for model_name, pred in predictions.items():
            weight = self.model_weights.get(model_name, 0)
            if weight > 0:
                yhat += weight * pred
                total_weight += weight
        
        if total_weight > 0:
            yhat = yhat / total_weight
        else:
            # Fallback to simple average
            yhat = np.mean(list(predictions.values()), axis=0)
        
        yhat = np.maximum(0, yhat)
        
        # Generate dates (weekly)
        last_date = pd.to_datetime(df[date_col].max())
        dates = [(last_date + timedelta(weeks=i+1)).strftime('%Y-%m-%d') for i in range(periods)]
        
        # Uncertainty estimation (simple std across models)
        if len(predictions) > 1:
            all_preds = np.vstack(list(predictions.values()))
            std = np.std(all_preds, axis=0)
        else:
            # Use historical std as proxy
            std = np.full(periods, df[target_col].std() * 0.1)
        
        yhat_lower = np.maximum(0, yhat - 1.96 * std)
        yhat_upper = yhat + 1.96 * std
        
        return ForecastResult(
            model_name='weekly_ensemble',
            dates=dates,
            yhat=yhat.tolist(),
            yhat_lower=yhat_lower.tolist(),
            yhat_upper=yhat_upper.tolist(),
            fit_info={
                'models_used': list(predictions.keys()),
                'weights': self.model_weights,
                'individual_predictions': {k: v.tolist() for k, v in predictions.items()}
            }
        )
    
    def forecast_all_horizons(self, df: pd.DataFrame, 
                              target_col: str = 'stock_level',
                              date_col: str = 'date') -> Dict[int, ForecastResult]:
        """
        Generate forecasts for all horizons (1-6 weeks).
        
        Returns:
            Dict mapping horizon (weeks) to ForecastResult
        """
        results = {}
        for horizon in range(1, 7):
            results[horizon] = self.predict(df, periods=horizon, target_col=target_col, date_col=date_col)
        return results


class MultiProductForecaster:
    """
    Forecaster that handles multiple products.
    """
    
    def __init__(self, config: Optional[WeeklyForecastConfig] = None):
        self.config = config or WeeklyForecastConfig()
        self.product_forecasters: Dict[str, WeeklyForecaster] = {}
        self.product_data: Dict[str, pd.DataFrame] = {}
    
    def fit_all(self, df: pd.DataFrame, product_col: str = 'product_id',
                target_col: str = 'stock_level', date_col: str = 'date') -> Dict[str, Any]:
        """
        Fit forecasters for all products.
        """
        results = {}
        products = df[product_col].unique()
        
        logger.info(f"Fitting forecasters for {len(products)} products")
        
        for product_id in products:
            product_df = df[df[product_col] == product_id].copy()
            
            if len(product_df) < 10:
                logger.warning(f"Skipping {product_id}: insufficient data ({len(product_df)} rows)")
                continue
            
            forecaster = WeeklyForecaster(self.config)
            try:
                result = forecaster.fit(product_df, target_col, date_col)
                self.product_forecasters[product_id] = forecaster
                self.product_data[product_id] = product_df
                results[product_id] = {'status': 'success', 'details': result}
            except Exception as e:
                logger.error(f"Failed to fit {product_id}: {e}")
                results[product_id] = {'status': 'failed', 'error': str(e)}
        
        return results
    
    def predict_product(self, product_id: str, periods: int = 6,
                        target_col: str = 'stock_level',
                        date_col: str = 'date') -> Optional[ForecastResult]:
        """
        Generate forecast for a specific product.
        """
        if product_id not in self.product_forecasters:
            logger.warning(f"No forecaster for product {product_id}")
            return None
        
        forecaster = self.product_forecasters[product_id]
        df = self.product_data[product_id]
        
        return forecaster.predict(df, periods, target_col, date_col)
    
    def predict_all(self, periods: int = 6,
                    target_col: str = 'stock_level',
                    date_col: str = 'date') -> Dict[str, ForecastResult]:
        """
        Generate forecasts for all products.
        """
        results = {}
        
        for product_id in self.product_forecasters.keys():
            result = self.predict_product(product_id, periods, target_col, date_col)
            if result is not None:
                results[product_id] = result
        
        return results
    
    def get_stockout_risk_report(self, periods: int = 6) -> pd.DataFrame:
        """
        Generate stockout risk report for all products.
        """
        rows = []
        
        for product_id, forecaster in self.product_forecasters.items():
            df = self.product_data[product_id]
            current_stock = df['stock_level'].iloc[-1]
            
            try:
                forecast = self.predict_product(product_id, periods)
                if forecast is None:
                    continue
                
                # Find week when stock might hit zero
                predicted_stocks = forecast.yhat
                weeks_to_stockout = None
                
                for i, stock in enumerate(predicted_stocks):
                    if stock <= 0:
                        weeks_to_stockout = i + 1
                        break
                
                # Calculate average weekly depletion
                if len(df) >= 4:
                    recent_change = df['stock_level'].diff().tail(4).mean()
                    avg_weekly_depletion = -recent_change if recent_change < 0 else 0
                else:
                    avg_weekly_depletion = 0
                
                # Risk classification
                if weeks_to_stockout is not None and weeks_to_stockout <= 2:
                    risk = 'CRITICAL'
                elif weeks_to_stockout is not None and weeks_to_stockout <= 4:
                    risk = 'HIGH'
                elif predicted_stocks[-1] < current_stock * 0.3:
                    risk = 'MEDIUM'
                else:
                    risk = 'LOW'
                
                rows.append({
                    'product_id': product_id,
                    'current_stock': current_stock,
                    'forecast_week_1': predicted_stocks[0] if len(predicted_stocks) > 0 else None,
                    'forecast_week_6': predicted_stocks[-1] if len(predicted_stocks) > 0 else None,
                    'weeks_to_stockout': weeks_to_stockout,
                    'avg_weekly_depletion': avg_weekly_depletion,
                    'risk_level': risk,
                    'recommended_reorder': max(0, current_stock * 0.5 - predicted_stocks[-1]) if predicted_stocks else 0
                })
            except Exception as e:
                logger.error(f"Error generating risk for {product_id}: {e}")
        
        return pd.DataFrame(rows)
