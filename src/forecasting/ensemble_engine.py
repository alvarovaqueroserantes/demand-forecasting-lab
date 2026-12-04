"""
Advanced Ensemble Forecasting Engine (Phases 1-7)
==================================================
State-of-the-art ensemble system combining:
- LSTM with Attention
- Transformer
- XGBoost/GBR
- Prophet
- Learned horizon-aware weights (inverse-error + stacking)
- Conformal calibration
- Series diagnostics and model routing
- Centralized constraints

Designed for maximum forecasting performance.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.model_selection import TimeSeriesSplit
from typing import Dict, List, Any, Optional, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging
import hashlib
import json
import os
import pickle
import warnings
warnings.filterwarnings('ignore')

from .forecast_result import ForecastResult, EnsembleWeights, BacktestMetrics
from .metrics import compute_all_metrics, compute_horizon_bucket_metrics, wape
from .backtesting import BacktestEngine, BacktestConfig, diagnose_series
from .conformal import ConformalPredictor, ConformalCalibration
from ..preprocessing.features_advanced import create_all_ts_features, build_ml_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# NEURAL NETWORK MODELS
# =============================================================================

class TemporalAttention(nn.Module):
    """Temporal attention mechanism for time series."""
    def __init__(self, hidden_size: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
            nn.Softmax(dim=1)
        )
    
    def forward(self, lstm_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        attention_weights = self.attention(lstm_output)
        context = torch.sum(attention_weights * lstm_output, dim=1)
        return context, attention_weights.squeeze(-1)


class AttentionLSTM(nn.Module):
    """LSTM with attention and uncertainty estimation."""
    def __init__(self, input_size: int = 1, hidden_size: int = 128, 
                 num_layers: int = 3, dropout: float = 0.3, bidirectional: bool = True):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_directions = 2 if bidirectional else 1
        
        self.input_proj = nn.Linear(input_size, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, num_layers, 
                           batch_first=True, dropout=dropout if num_layers > 1 else 0,
                           bidirectional=bidirectional)
        self.layer_norm = nn.LayerNorm(hidden_size * self.num_directions)
        self.attention = TemporalAttention(hidden_size * self.num_directions)
        
        self.fc_mean = nn.Sequential(
            nn.Linear(hidden_size * self.num_directions, hidden_size),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_size, 1)
        )
        self.fc_var = nn.Sequential(
            nn.Linear(hidden_size * self.num_directions, hidden_size),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
            nn.Softplus()
        )
        self._init_weights()
    
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.input_proj(x)
        lstm_out, _ = self.lstm(x)
        lstm_out = self.layer_norm(lstm_out)
        context, attention_weights = self.attention(lstm_out)
        mean = self.fc_mean(context)
        var = self.fc_var(context) + 1e-6
        return mean, var, attention_weights


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer."""
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1), :]


class TransformerForecaster(nn.Module):
    """Transformer-based forecaster."""
    def __init__(self, input_size: int = 1, d_model: int = 64, 
                 nhead: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(d_model, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        x = self.transformer(x)
        return self.fc_out(x[:, -1, :])


# =============================================================================
# ENSEMBLE ENGINE
# =============================================================================

@dataclass
class EnsembleConfig:
    """Configuration for ensemble engine."""
    lookback_period: int = 60
    hidden_size: int = 128
    num_layers: int = 3
    epochs: int = 150
    learning_rate: float = 0.001
    batch_size: int = 32
    patience: int = 20
    
    # Model selection
    use_lstm: bool = True
    use_transformer: bool = True
    use_xgboost: bool = True
    use_prophet: bool = True
    
    # Ensemble settings
    ensemble_method: str = 'stacking'  # 'inverse_error', 'stacking', 'equal'
    weight_caps: Tuple[float, float] = (0.05, 0.80)  # min/max weight per model
    
    # Backtesting
    backtest_folds: int = 5
    backtest_step_size: int = 7
    min_train_days: int = 90
    
    # Conformal calibration
    conformal_alpha: float = 0.1  # 90% prediction intervals
    
    # Caching
    cache_dir: Optional[str] = None
    
    # Random seed
    random_seed: int = 42


class EnsembleForecaster:
    """
    Production-grade ensemble forecasting engine.
    
    Implements all phases of the improvement plan:
    - Phase 1: Rigorous backtesting
    - Phase 2: Unified ForecastResult interface
    - Phase 3: Leakage-safe features
    - Phase 4: Conformal calibration
    - Phase 5: Learned ensemble weights
    - Phase 6: Diagnostics and routing
    - Phase 7: Centralized constraints
    """
    
    def __init__(self, config: Optional[EnsembleConfig] = None):
        self.config = config or EnsembleConfig()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Set random seeds
        np.random.seed(self.config.random_seed)
        torch.manual_seed(self.config.random_seed)
        
        # Models
        self.lstm_model: Optional[AttentionLSTM] = None
        self.transformer_model: Optional[TransformerForecaster] = None
        self.xgb_models: Dict[int, GradientBoostingRegressor] = {}  # horizon -> model
        self.prophet_model = None
        
        # Scalers
        self.target_scaler = RobustScaler()
        self.feature_scaler = StandardScaler()
        
        # Ensemble weights
        self.ensemble_weights: Optional[EnsembleWeights] = None
        self.stacking_model: Optional[Ridge] = None
        
        # Conformal calibration
        self.conformal_predictor = ConformalPredictor(alpha=self.config.conformal_alpha)
        self.calibrations: Dict[str, ConformalCalibration] = {}
        
        # Backtesting
        self.backtest_engine = BacktestEngine(
            BacktestConfig(
                min_train_days=self.config.min_train_days,
                horizon=30,
                n_folds=self.config.backtest_folds,
                step_size=self.config.backtest_step_size
            ),
            random_seed=self.config.random_seed
        )
        
        # Training state
        self.is_fitted = False
        self.series_diagnostics: Dict[str, Any] = {}
        self.training_history: Dict[str, Any] = {}
        self.active_models: List[str] = []
        
        logger.info(f"EnsembleForecaster initialized on {self.device}")

    
    # =========================================================================
    # SERIES DIAGNOSTICS AND MODEL ROUTING (Phase 6)
    # =========================================================================
    
    def diagnose(self, df: pd.DataFrame, target_col: str = 'units_sold') -> Dict[str, Any]:
        """
        Analyze series characteristics for model routing.
        
        Returns diagnostics and recommended model configuration.
        """
        self.series_diagnostics = diagnose_series(df, target_col)
        
        # Adjust active models based on diagnostics
        self.active_models = []
        
        n_days = self.series_diagnostics['n_days']
        intermittency = self.series_diagnostics['intermittency']['classification']
        
        # Model routing rules
        if n_days < 60:
            # Limited data: use simpler models
            if self.config.use_prophet:
                self.active_models.append('prophet')
            self.active_models.append('naive')
            logger.info(f"Limited data ({n_days} days): using Prophet + naive")
            
        elif intermittency in ['intermittent', 'lumpy']:
            # Intermittent demand: specialized handling
            if self.config.use_prophet:
                self.active_models.append('prophet')
            if self.config.use_xgboost:
                self.active_models.append('xgboost')
            logger.info(f"Intermittent demand ({intermittency}): using Prophet + XGBoost")
            
        else:
            # Normal demand: full ensemble
            if self.config.use_lstm:
                self.active_models.append('lstm')
            if self.config.use_transformer:
                self.active_models.append('transformer')
            if self.config.use_xgboost:
                self.active_models.append('xgboost')
            if self.config.use_prophet:
                self.active_models.append('prophet')
            logger.info(f"Normal demand: using full ensemble {self.active_models}")
        
        return self.series_diagnostics
    
    # =========================================================================
    # MODEL TRAINING
    # =========================================================================
    
    def _create_sequences(self, data: np.ndarray, lookback: int) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for LSTM/Transformer training."""
        X, y = [], []
        for i in range(len(data) - lookback):
            X.append(data[i:i + lookback])
            y.append(data[i + lookback])
        return np.array(X), np.array(y)
    
    def _train_lstm(self, df: pd.DataFrame, target_col: str = 'units_sold') -> Dict[str, Any]:
        """Train LSTM model with attention."""
        logger.info("Training LSTM...")
        
        data = df[target_col].values.reshape(-1, 1)
        self.target_scaler.fit(data)
        scaled_data = self.target_scaler.transform(data)
        
        X, y = self._create_sequences(scaled_data, self.config.lookback_period)
        if len(X) == 0:
            return {'status': 'failed', 'reason': 'insufficient data'}
        
        # Train/val split
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        X_train = torch.from_numpy(X_train).float().to(self.device)
        y_train = torch.from_numpy(y_train).float().to(self.device)
        X_val = torch.from_numpy(X_val).float().to(self.device)
        y_val = torch.from_numpy(y_val).float().to(self.device)
        
        self.lstm_model = AttentionLSTM(
            input_size=1, hidden_size=self.config.hidden_size,
            num_layers=self.config.num_layers
        ).to(self.device)
        
        optimizer = torch.optim.AdamW(self.lstm_model.parameters(), 
                                      lr=self.config.learning_rate, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
        
        best_val_loss = float('inf')
        patience_counter = 0
        best_state = None
        
        for epoch in range(self.config.epochs):
            self.lstm_model.train()
            train_loss = 0
            
            for i in range(0, len(X_train), self.config.batch_size):
                batch_X = X_train[i:i + self.config.batch_size]
                batch_y = y_train[i:i + self.config.batch_size]
                
                mean, var, _ = self.lstm_model(batch_X)
                loss = nn.MSELoss()(mean, batch_y)
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.lstm_model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item()
            
            self.lstm_model.eval()
            with torch.no_grad():
                val_mean, _, _ = self.lstm_model(X_val)
                val_loss = nn.MSELoss()(val_mean, y_val).item()
            
            scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = self.lstm_model.state_dict()
            else:
                patience_counter += 1
            
            if patience_counter >= self.config.patience:
                break
        
        if best_state:
            self.lstm_model.load_state_dict(best_state)
        
        return {'status': 'success', 'best_val_loss': best_val_loss, 'epochs': epoch + 1}
    
    def _train_transformer(self, df: pd.DataFrame, target_col: str = 'units_sold') -> Dict[str, Any]:
        """Train Transformer model."""
        logger.info("Training Transformer...")
        
        data = df[target_col].values.reshape(-1, 1)
        scaled_data = self.target_scaler.transform(data)
        
        X, y = self._create_sequences(scaled_data, self.config.lookback_period)
        if len(X) == 0:
            return {'status': 'failed', 'reason': 'insufficient data'}
        
        split_idx = int(len(X) * 0.8)
        X_train = torch.from_numpy(X[:split_idx]).float().to(self.device)
        y_train = torch.from_numpy(y[:split_idx]).float().to(self.device)
        X_val = torch.from_numpy(X[split_idx:]).float().to(self.device)
        y_val = torch.from_numpy(y[split_idx:]).float().to(self.device)
        
        self.transformer_model = TransformerForecaster(
            input_size=1, d_model=64, nhead=4, num_layers=2
        ).to(self.device)
        
        optimizer = torch.optim.AdamW(self.transformer_model.parameters(), lr=self.config.learning_rate)
        
        best_val_loss = float('inf')
        patience_counter = 0
        best_state = None
        
        for epoch in range(self.config.epochs):
            self.transformer_model.train()
            
            for i in range(0, len(X_train), self.config.batch_size):
                batch_X = X_train[i:i + self.config.batch_size]
                batch_y = y_train[i:i + self.config.batch_size]
                
                pred = self.transformer_model(batch_X)
                loss = nn.MSELoss()(pred, batch_y)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            self.transformer_model.eval()
            with torch.no_grad():
                val_pred = self.transformer_model(X_val)
                val_loss = nn.MSELoss()(val_pred, y_val).item()
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = self.transformer_model.state_dict()
            else:
                patience_counter += 1
            
            if patience_counter >= self.config.patience:
                break
        
        if best_state:
            self.transformer_model.load_state_dict(best_state)
        
        return {'status': 'success', 'best_val_loss': best_val_loss}
    
    def _train_xgboost(self, df: pd.DataFrame, target_col: str = 'units_sold', 
                       horizon: int = 30) -> Dict[str, Any]:
        """Train XGBoost models (direct multi-horizon strategy)."""
        logger.info("Training XGBoost...")
        
        # Create features
        df_features = create_all_ts_features(df.copy(), target_col, 'date')
        
        # Build ML dataset
        df_ml, feature_cols = build_ml_dataset(df_features, target_col, 'date', horizon, 'direct')
        
        if len(df_ml) < 50:
            return {'status': 'failed', 'reason': 'insufficient data after feature creation'}
        
        # Train model for each horizon (or subset for efficiency)
        horizons_to_train = [1, 7, 14, 30] if horizon >= 30 else list(range(1, horizon + 1, 7)) + [horizon]
        horizons_to_train = [h for h in horizons_to_train if h <= horizon]
        
        self.xgb_models = {}
        self._xgb_feature_cols = feature_cols
        
        for h in horizons_to_train:
            target_col_h = f'target_h{h}'
            if target_col_h not in df_ml.columns:
                continue
            
            train_df = df_ml.dropna(subset=[target_col_h])
            if len(train_df) < 30:
                continue
            
            X = train_df[feature_cols].values
            y = train_df[target_col_h].values
            
            model = GradientBoostingRegressor(
                n_estimators=100, max_depth=5, learning_rate=0.1,
                subsample=0.8, random_state=self.config.random_seed
            )
            model.fit(X, y)
            self.xgb_models[h] = model
        
        return {'status': 'success', 'horizons_trained': list(self.xgb_models.keys())}
    
    def _train_prophet(self, df: pd.DataFrame, target_col: str = 'units_sold') -> Dict[str, Any]:
        """Train Prophet model."""
        logger.info("Training Prophet...")
        
        try:
            from prophet import Prophet
            
            prophet_df = df[['date', target_col]].copy()
            prophet_df.columns = ['ds', 'y']
            prophet_df['ds'] = pd.to_datetime(prophet_df['ds'])
            
            self.prophet_model = Prophet(
                daily_seasonality=True,
                weekly_seasonality=True,
                yearly_seasonality=len(df) > 365
            )
            self.prophet_model.fit(prophet_df)
            
            return {'status': 'success'}
        except Exception as e:
            logger.warning(f"Prophet training failed: {e}")
            return {'status': 'failed', 'reason': str(e)}

    
    # =========================================================================
    # MODEL PREDICTION
    # =========================================================================
    
    def _predict_lstm(self, df: pd.DataFrame, periods: int, 
                      target_col: str = 'units_sold') -> ForecastResult:
        """Generate LSTM forecast."""
        if self.lstm_model is None:
            raise ValueError("LSTM model not trained")
        
        self.lstm_model.eval()
        data = df[target_col].values.reshape(-1, 1)
        scaled_data = self.target_scaler.transform(data)
        
        history = scaled_data.tolist()
        predictions = []
        variances = []
        
        with torch.no_grad():
            for _ in range(periods):
                seq = np.array(history[-self.config.lookback_period:]).reshape(1, -1, 1)
                seq_tensor = torch.from_numpy(seq).float().to(self.device)
                
                mean, var, _ = self.lstm_model(seq_tensor)
                pred = mean.item()
                predictions.append(pred)
                variances.append(var.item())
                history.append([pred])
        
        # Inverse transform
        predictions = self.target_scaler.inverse_transform(
            np.array(predictions).reshape(-1, 1)
        ).flatten()
        
        # Generate dates
        last_date = pd.to_datetime(df['date'].max())
        dates = [(last_date + timedelta(days=i+1)).strftime('%Y-%m-%d') for i in range(periods)]
        
        # Uncertainty from model variance
        std = np.sqrt(np.array(variances)) * self.target_scaler.scale_[0]
        
        return ForecastResult(
            model_name='lstm',
            dates=dates,
            yhat=predictions.tolist(),
            yhat_lower=(predictions - 1.96 * std).tolist(),
            yhat_upper=(predictions + 1.96 * std).tolist(),
            fit_info={'type': 'attention_lstm'}
        )
    
    def _predict_transformer(self, df: pd.DataFrame, periods: int,
                             target_col: str = 'units_sold') -> ForecastResult:
        """Generate Transformer forecast."""
        if self.transformer_model is None:
            raise ValueError("Transformer model not trained")
        
        self.transformer_model.eval()
        data = df[target_col].values.reshape(-1, 1)
        scaled_data = self.target_scaler.transform(data)
        
        history = scaled_data.tolist()
        predictions = []
        
        with torch.no_grad():
            for _ in range(periods):
                seq = np.array(history[-self.config.lookback_period:]).reshape(1, -1, 1)
                seq_tensor = torch.from_numpy(seq).float().to(self.device)
                
                pred = self.transformer_model(seq_tensor).item()
                predictions.append(pred)
                history.append([pred])
        
        predictions = self.target_scaler.inverse_transform(
            np.array(predictions).reshape(-1, 1)
        ).flatten()
        
        last_date = pd.to_datetime(df['date'].max())
        dates = [(last_date + timedelta(days=i+1)).strftime('%Y-%m-%d') for i in range(periods)]
        
        return ForecastResult(
            model_name='transformer',
            dates=dates,
            yhat=predictions.tolist(),
            fit_info={'type': 'transformer'}
        )
    
    def _predict_xgboost(self, df: pd.DataFrame, periods: int,
                         target_col: str = 'units_sold') -> ForecastResult:
        """Generate XGBoost forecast."""
        if not self.xgb_models:
            raise ValueError("XGBoost models not trained")
        
        df_features = create_all_ts_features(df.copy(), target_col, 'date')
        
        # Get last row features
        last_row = df_features.iloc[-1:][self._xgb_feature_cols].values
        
        predictions = []
        trained_horizons = sorted(self.xgb_models.keys())
        
        for h in range(1, periods + 1):
            # Find closest trained horizon
            closest_h = min(trained_horizons, key=lambda x: abs(x - h))
            model = self.xgb_models[closest_h]
            pred = model.predict(last_row)[0]
            predictions.append(pred)
        
        last_date = pd.to_datetime(df['date'].max())
        dates = [(last_date + timedelta(days=i+1)).strftime('%Y-%m-%d') for i in range(periods)]
        
        return ForecastResult(
            model_name='xgboost',
            dates=dates,
            yhat=predictions,
            fit_info={'type': 'gradient_boosting', 'horizons_trained': trained_horizons}
        )
    
    def _predict_prophet(self, df: pd.DataFrame, periods: int) -> ForecastResult:
        """Generate Prophet forecast."""
        if self.prophet_model is None:
            raise ValueError("Prophet model not trained")
        
        future = self.prophet_model.make_future_dataframe(periods=periods)
        forecast = self.prophet_model.predict(future)
        
        # Get only future predictions
        forecast = forecast.tail(periods)
        
        return ForecastResult(
            model_name='prophet',
            dates=forecast['ds'].dt.strftime('%Y-%m-%d').tolist(),
            yhat=forecast['yhat'].tolist(),
            yhat_lower=forecast['yhat_lower'].tolist(),
            yhat_upper=forecast['yhat_upper'].tolist(),
            fit_info={'type': 'prophet'}
        )
    
    def _predict_naive(self, df: pd.DataFrame, periods: int,
                       target_col: str = 'units_sold') -> ForecastResult:
        """Seasonal naive forecast (baseline)."""
        # Use last 7 days pattern
        last_7 = df[target_col].tail(7).values
        predictions = []
        
        for i in range(periods):
            predictions.append(last_7[i % 7])
        
        last_date = pd.to_datetime(df['date'].max())
        dates = [(last_date + timedelta(days=i+1)).strftime('%Y-%m-%d') for i in range(periods)]
        
        return ForecastResult(
            model_name='naive',
            dates=dates,
            yhat=predictions,
            fit_info={'type': 'seasonal_naive'}
        )
    
    # =========================================================================
    # ENSEMBLE WEIGHT LEARNING (Phase 5)
    # =========================================================================
    
    def _learn_inverse_error_weights(
        self, 
        backtest_results: Dict[str, Dict[str, Any]]
    ) -> EnsembleWeights:
        """Learn weights using inverse-error method."""
        logger.info("Learning inverse-error weights...")
        
        weights = {}
        
        for bucket in ['H1', 'H2', 'H3', 'overall']:
            bucket_weights = {}
            total_inv_error = 0
            
            for model_name, results in backtest_results.items():
                if 'aggregated_metrics' not in results:
                    continue
                if bucket not in results['aggregated_metrics']:
                    continue
                
                wape_val = results['aggregated_metrics'][bucket].get('wape', 1.0)
                inv_error = 1.0 / (wape_val + 0.01)  # Add epsilon
                bucket_weights[model_name] = inv_error
                total_inv_error += inv_error
            
            # Normalize
            if total_inv_error > 0:
                for model_name in bucket_weights:
                    bucket_weights[model_name] /= total_inv_error
                    # Apply weight caps
                    bucket_weights[model_name] = np.clip(
                        bucket_weights[model_name],
                        self.config.weight_caps[0],
                        self.config.weight_caps[1]
                    )
                
                # Re-normalize after capping
                total = sum(bucket_weights.values())
                for model_name in bucket_weights:
                    bucket_weights[model_name] /= total
            
            weights[bucket] = bucket_weights
        
        return EnsembleWeights(weights=weights, method='inverse_error')
    
    def _learn_stacking_weights(
        self,
        df: pd.DataFrame,
        target_col: str = 'units_sold'
    ) -> EnsembleWeights:
        """Learn stacking meta-learner weights."""
        logger.info("Learning stacking weights...")
        
        # Collect out-of-fold predictions
        folds = self.backtest_engine.make_backtest_folds(df)
        
        if len(folds) < 2:
            logger.warning("Insufficient folds for stacking, using inverse-error")
            return self._learn_inverse_error_weights({})
        
        oof_predictions = {model: [] for model in self.active_models}
        oof_actuals = []
        oof_horizons = []
        
        for train_df, test_df, fold_info in folds:
            y_true = test_df[target_col].values
            oof_actuals.extend(y_true)
            oof_horizons.extend(range(1, len(y_true) + 1))
            
            # Get predictions from each model
            for model_name in self.active_models:
                try:
                    if model_name == 'lstm' and self.lstm_model:
                        result = self._predict_lstm(train_df, len(y_true), target_col)
                    elif model_name == 'transformer' and self.transformer_model:
                        result = self._predict_transformer(train_df, len(y_true), target_col)
                    elif model_name == 'xgboost' and self.xgb_models:
                        result = self._predict_xgboost(train_df, len(y_true), target_col)
                    elif model_name == 'prophet' and self.prophet_model:
                        result = self._predict_prophet(train_df, len(y_true))
                    elif model_name == 'naive':
                        result = self._predict_naive(train_df, len(y_true), target_col)
                    else:
                        oof_predictions[model_name].extend([np.nan] * len(y_true))
                        continue
                    
                    oof_predictions[model_name].extend(result.yhat[:len(y_true)])
                except Exception as e:
                    logger.warning(f"Fold prediction failed for {model_name}: {e}")
                    oof_predictions[model_name].extend([np.nan] * len(y_true))
        
        # Build stacking dataset
        X_stack = pd.DataFrame(oof_predictions)
        X_stack['horizon'] = oof_horizons
        y_stack = np.array(oof_actuals)
        
        # Remove rows with NaN
        valid_mask = ~X_stack.isna().any(axis=1)
        X_stack = X_stack[valid_mask]
        y_stack = y_stack[valid_mask]
        
        if len(X_stack) < 20:
            logger.warning("Insufficient valid samples for stacking")
            return self._learn_inverse_error_weights({})
        
        # Fit stacking model
        self.stacking_model = Ridge(alpha=1.0)
        self.stacking_model.fit(X_stack, y_stack)
        
        # Extract weights per horizon bucket
        weights = {}
        model_cols = [c for c in X_stack.columns if c != 'horizon']
        
        for bucket, (h_start, h_end) in [('H1', (1, 8)), ('H2', (8, 15)), ('H3', (15, 31)), ('overall', (1, 31))]:
            bucket_mask = (X_stack['horizon'] >= h_start) & (X_stack['horizon'] < h_end)
            if bucket_mask.sum() < 10:
                continue
            
            X_bucket = X_stack[bucket_mask][model_cols]
            y_bucket = y_stack[bucket_mask]
            
            model = Ridge(alpha=1.0)
            model.fit(X_bucket, y_bucket)
            
            # Convert coefficients to weights
            coefs = np.abs(model.coef_)
            coefs = np.clip(coefs, 0.01, None)  # Ensure positive
            coefs /= coefs.sum()
            
            # Apply caps
            coefs = np.clip(coefs, self.config.weight_caps[0], self.config.weight_caps[1])
            coefs /= coefs.sum()
            
            weights[bucket] = dict(zip(model_cols, coefs))
        
        return EnsembleWeights(weights=weights, method='stacking')
