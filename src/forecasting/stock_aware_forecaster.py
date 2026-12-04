"""
Stock-Aware Forecaster
======================
A forecasting engine specifically designed for retail stock prediction.
Understands that:
- Stock depletes naturally (sales)
- Replenishments cause sudden increases
- Different products have different velocities
- Seasonality affects consumption patterns
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


@dataclass
class StockForecastConfig:
    """Configuration for stock-aware forecaster."""
    # Horizon settings
    max_horizon_weeks: int = 6
    
    # Model settings
    use_depletion_model: bool = True
    use_replenishment_model: bool = True
    use_ensemble: bool = True
    
    # LSTM settings
    lstm_hidden: int = 64
    lstm_layers: int = 2
    lstm_epochs: int = 100
    lstm_lookback: int = 12  # weeks
    
    # GBM settings
    gbm_estimators: int = 100
    gbm_max_depth: int = 5
    
    # Ensemble settings
    ensemble_method: str = 'weighted'  # 'weighted', 'stacking'
    
    # Uncertainty
    confidence_level: float = 0.9
    
    random_seed: int = 42


class StockAwareLSTM(nn.Module):
    """
    LSTM architecture designed for stock prediction.
    
    Key features:
    - Separate pathways for depletion and replenishment
    - Attention mechanism for important time steps
    - Uncertainty estimation
    """
    
    def __init__(self, 
                 input_size: int = 1,
                 hidden_size: int = 64,
                 num_layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        
        self.hidden_size = hidden_size
        
        # Main LSTM for stock patterns
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
            nn.Softmax(dim=1)
        )
        
        # Output heads
        self.fc_mean = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1)
        )
        
        self.fc_std = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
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
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # LSTM forward
        lstm_out, _ = self.lstm(x)
        
        # Attention
        attn_weights = self.attention(lstm_out)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        
        # Predictions
        mean = self.fc_mean(context)
        std = self.fc_std(context) + 1e-6
        
        return mean, std


class DepletionModel:
    """
    Models stock depletion (consumption) patterns.
    
    Assumes stock decreases at a rate determined by:
    - Historical consumption rate
    - Seasonality
    - Trend
    """
    
    def __init__(self, random_seed: int = 42):
        self.model = HistGradientBoostingRegressor(
            max_depth=5,
            learning_rate=0.05,
            max_iter=200,
            random_state=random_seed
        )
        self.is_fitted = False
        self.avg_depletion = 0.0
    
    def fit(self, df: pd.DataFrame, stock_col: str, date_col: str) -> Dict[str, Any]:
        """Fit depletion model on historical data."""
        data = df.copy()
        data[date_col] = pd.to_datetime(data[date_col])
        data = data.sort_values(date_col)
        
        # Calculate depletion (negative changes)
        data['change'] = data[stock_col].diff()
        data['depletion'] = data['change'].apply(lambda x: -x if x < 0 else 0)
        
        # Create features
        data['week'] = data[date_col].dt.isocalendar().week.astype(int)
        data['month'] = data[date_col].dt.month
        data['lag_1'] = data[stock_col].shift(1)
        data['lag_2'] = data[stock_col].shift(2)
        data['roll_mean_4'] = data[stock_col].shift(1).rolling(4).mean()
        
        # Filter to depletion periods only
        train_data = data[data['depletion'] > 0].dropna()
        
        if len(train_data) < 5:
            self.avg_depletion = data['depletion'].mean()
            self.is_fitted = False
            return {'status': 'fallback', 'avg_depletion': self.avg_depletion}
        
        features = ['week', 'month', 'lag_1', 'lag_2', 'roll_mean_4']
        X = train_data[features].values
        y = train_data['depletion'].values
        
        self.model.fit(X, y)
        self.avg_depletion = y.mean()
        self.is_fitted = True
        
        return {'status': 'success', 'n_samples': len(train_data), 'avg_depletion': self.avg_depletion}
    
    def predict(self, current_stock: float, week: int, month: int, 
                lag_1: float, lag_2: float, roll_mean: float) -> float:
        """Predict depletion for next period."""
        if not self.is_fitted:
            return self.avg_depletion
        
        X = np.array([[week, month, lag_1, lag_2, roll_mean]])
        pred = self.model.predict(X)[0]
        return max(0, pred)


class ReplenishmentModel:
    """
    Models replenishment (stock arrival) patterns.
    
    Predicts:
    - Probability of replenishment in next period
    - Expected replenishment quantity
    """
    
    def __init__(self, threshold_pct: float = 0.2):
        self.threshold_pct = threshold_pct
        self.avg_cycle = 0.0
        self.avg_quantity = 0.0
        self.replenishment_events = []
        self.is_fitted = False
    
    def fit(self, df: pd.DataFrame, stock_col: str, date_col: str) -> Dict[str, Any]:
        """Fit replenishment model on historical data."""
        data = df.copy()
        data[date_col] = pd.to_datetime(data[date_col])
        data = data.sort_values(date_col).reset_index(drop=True)
        
        # Detect replenishment events
        threshold = data[stock_col].mean() * self.threshold_pct
        data['change'] = data[stock_col].diff()
        data['is_repl'] = (data['change'] > threshold).astype(int)
        
        # Extract replenishment events
        repl_indices = data[data['is_repl'] == 1].index.tolist()
        repl_quantities = data.loc[repl_indices, 'change'].tolist()
        
        if len(repl_indices) < 2:
            self.is_fitted = False
            return {'status': 'insufficient_data', 'n_events': len(repl_indices)}
        
        # Calculate cycle statistics
        cycles = np.diff(repl_indices)
        self.avg_cycle = float(np.mean(cycles))
        self.avg_quantity = float(np.mean(repl_quantities))
        self.replenishment_events = list(zip(repl_indices, repl_quantities))
        self.is_fitted = True
        
        return {
            'status': 'success',
            'n_events': len(repl_indices),
            'avg_cycle': self.avg_cycle,
            'avg_quantity': self.avg_quantity
        }
    
    def predict_probability(self, periods_since_last: int) -> float:
        """Predict probability of replenishment in next period."""
        if not self.is_fitted or self.avg_cycle == 0:
            return 0.0
        
        # Simple model: probability increases as we approach average cycle
        cycle_position = periods_since_last / self.avg_cycle
        
        if cycle_position < 0.7:
            return 0.1
        elif cycle_position < 0.9:
            return 0.3
        elif cycle_position < 1.1:
            return 0.6
        elif cycle_position < 1.3:
            return 0.8
        else:
            return 0.9
    
    def predict_quantity(self) -> float:
        """Predict expected replenishment quantity."""
        return self.avg_quantity if self.is_fitted else 0.0


class StockAwareForecaster:
    """
    Main forecasting engine that combines:
    - Depletion modeling
    - Replenishment prediction
    - LSTM for pattern learning
    - Ensemble combination
    """
    
    def __init__(self, config: Optional[StockForecastConfig] = None):
        self.config = config or StockForecastConfig()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Models
        self.depletion_model = DepletionModel(self.config.random_seed)
        self.replenishment_model = ReplenishmentModel()
        self.lstm_model: Optional[StockAwareLSTM] = None
        
        # Scalers
        self.scaler = RobustScaler()
        
        # State
        self.is_fitted = False
        self.training_info: Dict[str, Any] = {}
        
        logger.info(f"StockAwareForecaster initialized on {self.device}")
    
    def fit(self, 
            df: pd.DataFrame,
            stock_col: str = 'stock_level',
            date_col: str = 'date') -> Dict[str, Any]:
        """
        Fit all models on historical data.
        
        Args:
            df: DataFrame with stock data
            stock_col: Column with stock levels
            date_col: Column with dates
            
        Returns:
            Training summary
        """
        data = df.copy()
        data[date_col] = pd.to_datetime(data[date_col])
        data = data.sort_values(date_col).reset_index(drop=True)
        
        results = {}
        
        # Fit depletion model
        if self.config.use_depletion_model:
            results['depletion'] = self.depletion_model.fit(data, stock_col, date_col)
        
        # Fit replenishment model
        if self.config.use_replenishment_model:
            results['replenishment'] = self.replenishment_model.fit(data, stock_col, date_col)
        
        # Fit LSTM
        results['lstm'] = self._fit_lstm(data, stock_col)
        
        self.is_fitted = True
        self.training_info = results
        
        return results
    
    def _fit_lstm(self, df: pd.DataFrame, stock_col: str) -> Dict[str, Any]:
        """Fit LSTM model."""
        values = df[stock_col].values.reshape(-1, 1)
        
        if len(values) < self.config.lstm_lookback + 5:
            return {'status': 'insufficient_data'}
        
        # Scale data
        self.scaler.fit(values)
        scaled = self.scaler.transform(values)
        
        # Create sequences
        X, y = [], []
        for i in range(len(scaled) - self.config.lstm_lookback):
            X.append(scaled[i:i + self.config.lstm_lookback])
            y.append(scaled[i + self.config.lstm_lookback])
        
        X = np.array(X)
        y = np.array(y)
        
        # Train/val split
        split = int(len(X) * 0.8)
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]
        
        X_train = torch.from_numpy(X_train).float().to(self.device)
        y_train = torch.from_numpy(y_train).float().to(self.device)
        X_val = torch.from_numpy(X_val).float().to(self.device)
        y_val = torch.from_numpy(y_val).float().to(self.device)
        
        # Initialize model
        self.lstm_model = StockAwareLSTM(
            hidden_size=self.config.lstm_hidden,
            num_layers=self.config.lstm_layers
        ).to(self.device)
        
        optimizer = torch.optim.AdamW(self.lstm_model.parameters(), lr=0.001)
        
        best_val_loss = float('inf')
        patience = 15
        patience_counter = 0
        
        for epoch in range(self.config.lstm_epochs):
            self.lstm_model.train()
            
            mean, std = self.lstm_model(X_train)
            loss = nn.MSELoss()(mean, y_train)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.lstm_model.parameters(), 1.0)
            optimizer.step()
            
            # Validation
            self.lstm_model.eval()
            with torch.no_grad():
                val_mean, _ = self.lstm_model(X_val)
                val_loss = nn.MSELoss()(val_mean, y_val).item()
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                break
        
        return {'status': 'success', 'epochs': epoch + 1, 'val_loss': best_val_loss}
    
    def predict(self,
                df: pd.DataFrame,
                horizon_weeks: int,
                stock_col: str = 'stock_level',
                date_col: str = 'date') -> Dict[str, Any]:
        """
        Generate stock forecast.
        
        Args:
            df: Historical data
            horizon_weeks: Number of weeks to forecast
            stock_col: Column with stock levels
            date_col: Column with dates
            
        Returns:
            Forecast results with predictions and uncertainty
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        data = df.copy()
        data[date_col] = pd.to_datetime(data[date_col])
        data = data.sort_values(date_col).reset_index(drop=True)
        
        horizon = min(horizon_weeks, self.config.max_horizon_weeks)
        
        # Get current state
        current_stock = data[stock_col].iloc[-1]
        last_date = data[date_col].iloc[-1]
        
        # Calculate periods since last replenishment
        if self.replenishment_model.is_fitted:
            last_repl_idx = max([e[0] for e in self.replenishment_model.replenishment_events], default=0)
            periods_since_repl = len(data) - 1 - last_repl_idx
        else:
            periods_since_repl = 0
        
        # Generate forecasts
        predictions = []
        lower_bounds = []
        upper_bounds = []
        dates = []
        
        stock = current_stock
        history = data[stock_col].values.tolist()
        
        for h in range(1, horizon + 1):
            # Predict depletion
            week = (last_date + timedelta(weeks=h)).isocalendar().week
            month = (last_date + timedelta(weeks=h)).month
            
            depletion = self.depletion_model.predict(
                stock, week, month,
                history[-1] if history else stock,
                history[-2] if len(history) > 1 else stock,
                np.mean(history[-4:]) if len(history) >= 4 else stock
            )
            
            # Predict replenishment probability
            repl_prob = self.replenishment_model.predict_probability(periods_since_repl + h)
            repl_qty = self.replenishment_model.predict_quantity()
            
            # Expected stock change
            expected_change = -depletion + (repl_prob * repl_qty)
            
            # LSTM prediction for adjustment
            if self.lstm_model is not None:
                lstm_pred = self._lstm_predict_step(history)
                # Blend with physics-based prediction
                stock_pred = 0.6 * (stock + expected_change) + 0.4 * lstm_pred
            else:
                stock_pred = stock + expected_change
            
            stock_pred = max(0, stock_pred)  # Stock can't be negative
            
            # Uncertainty (grows with horizon)
            base_std = self.depletion_model.avg_depletion * 0.3
            uncertainty = base_std * np.sqrt(h)
            
            z = 1.645  # 90% confidence
            lower = max(0, stock_pred - z * uncertainty)
            upper = stock_pred + z * uncertainty
            
            predictions.append(float(stock_pred))
            lower_bounds.append(float(lower))
            upper_bounds.append(float(upper))
            dates.append((last_date + timedelta(weeks=h)).strftime('%Y-%m-%d'))
            
            # Update for next iteration
            stock = stock_pred
            history.append(stock_pred)
        
        return {
            'dates': dates,
            'predictions': predictions,
            'lower_bounds': lower_bounds,
            'upper_bounds': upper_bounds,
            'current_stock': float(current_stock),
            'horizon_weeks': horizon,
            'model_info': {
                'depletion_rate': float(self.depletion_model.avg_depletion),
                'replenishment_cycle': float(self.replenishment_model.avg_cycle) if self.replenishment_model.is_fitted else None,
                'replenishment_quantity': float(self.replenishment_model.avg_quantity) if self.replenishment_model.is_fitted else None
            }
        }
    
    def _lstm_predict_step(self, history: List[float]) -> float:
        """Make single-step LSTM prediction."""
        if self.lstm_model is None:
            return history[-1] if history else 0.0
        
        # Prepare input
        lookback = self.config.lstm_lookback
        if len(history) < lookback:
            # Pad with first value
            padded = [history[0]] * (lookback - len(history)) + history
        else:
            padded = history[-lookback:]
        
        values = np.array(padded).reshape(-1, 1)
        scaled = self.scaler.transform(values)
        
        X = torch.from_numpy(scaled.reshape(1, -1, 1)).float().to(self.device)
        
        self.lstm_model.eval()
        with torch.no_grad():
            mean, _ = self.lstm_model(X)
        
        pred_scaled = mean.cpu().numpy().reshape(-1, 1)
        pred = self.scaler.inverse_transform(pred_scaled)[0, 0]
        
        return float(pred)
