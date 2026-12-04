"""
Advanced Forecasting Engine for Retail PYME Inventory Management
================================================================
This module implements a state-of-the-art ensemble forecasting system combining:
- LSTM with Attention Mechanism
- Prophet with Custom Seasonality
- XGBoost for Feature-based Forecasting
- Ensemble Meta-Learner for optimal combination

Designed for: Cobolabs / Retail PYME Suplementación
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from typing import Tuple, List, Dict, Any, Optional
import logging
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# ATTENTION-BASED LSTM MODEL
# =============================================================================

class TemporalAttention(nn.Module):
    """
    Temporal Attention mechanism for time series.
    Allows the model to focus on the most relevant time steps.
    """
    def __init__(self, hidden_size: int):
        super(TemporalAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
            nn.Softmax(dim=1)
        )
    
    def forward(self, lstm_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # lstm_output: (batch, seq_len, hidden_size)
        attention_weights = self.attention(lstm_output)  # (batch, seq_len, 1)
        context = torch.sum(attention_weights * lstm_output, dim=1)  # (batch, hidden_size)
        return context, attention_weights.squeeze(-1)


class AttentionLSTM(nn.Module):
    """
    Advanced LSTM with:
    - Bidirectional processing
    - Temporal attention mechanism
    - Residual connections
    - Layer normalization
    - Multi-head output for uncertainty estimation
    """
    def __init__(
        self, 
        input_size: int = 1, 
        hidden_size: int = 128, 
        num_layers: int = 3, 
        dropout: float = 0.3,
        bidirectional: bool = True
    ):
        super(AttentionLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        # Input projection
        self.input_proj = nn.Linear(input_size, hidden_size)
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            hidden_size, 
            hidden_size, 
            num_layers, 
            batch_first=True, 
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_size * self.num_directions)
        
        # Temporal attention
        self.attention = TemporalAttention(hidden_size * self.num_directions)
        
        # Output heads (mean and variance for uncertainty)
        self.fc_mean = nn.Sequential(
            nn.Linear(hidden_size * self.num_directions, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1)
        )
        
        self.fc_var = nn.Sequential(
            nn.Linear(hidden_size * self.num_directions, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
            nn.Softplus()  # Ensure positive variance
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = x.size()
        
        # Input projection
        x = self.input_proj(x)
        
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)
        
        # Layer normalization
        lstm_out = self.layer_norm(lstm_out)
        
        # Attention
        context, attention_weights = self.attention(lstm_out)
        
        # Output predictions with uncertainty
        mean = self.fc_mean(context)
        var = self.fc_var(context) + 1e-6  # Add small epsilon for numerical stability
        
        return mean, var, attention_weights


# =============================================================================
# TRANSFORMER-BASED FORECASTER
# =============================================================================

class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    def __init__(self, d_model: int, max_len: int = 500):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1), :]


class TransformerForecaster(nn.Module):
    """
    Transformer-based time series forecaster.
    Uses self-attention to capture long-range dependencies.
    """
    def __init__(
        self, 
        input_size: int = 1, 
        d_model: int = 64, 
        nhead: int = 4, 
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super(TransformerForecaster, self).__init__()
        
        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.fc_out = nn.Linear(d_model, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        x = self.transformer(x)
        x = x[:, -1, :]  # Take last time step
        return self.fc_out(x)


# =============================================================================
# ADVANCED FORECASTING ENGINE
# =============================================================================

class AdvancedForecastEngine:
    """
    State-of-the-art ensemble forecasting engine combining multiple models.
    
    Features:
    - Attention-based LSTM with uncertainty estimation
    - Transformer for long-range dependencies
    - XGBoost for feature-based predictions
    - Prophet integration (optional)
    - Ensemble meta-learner
    - Automatic hyperparameter tuning
    - Confidence intervals with calibration
    """
    
    def __init__(
        self,
        lookback_period: int = 60,
        hidden_size: int = 128,
        num_layers: int = 3,
        epochs: int = 150,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        patience: int = 20,
        use_transformer: bool = True,
        use_xgboost: bool = True,
        ensemble_method: str = 'weighted_average'  # 'weighted_average', 'stacking', 'best'
    ):
        self.lookback_period = lookback_period
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.patience = patience
        self.use_transformer = use_transformer
        self.use_xgboost = use_xgboost
        self.ensemble_method = ensemble_method
        
        # Models
        self.lstm_model = None
        self.transformer_model = None
        self.xgb_model = None
        
        # Scalers
        self.scaler = RobustScaler()  # More robust to outliers
        self.feature_scaler = StandardScaler()
        
        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Training statistics
        self.train_stats = {}
        self.model_weights = {'lstm': 0.5, 'transformer': 0.3, 'xgboost': 0.2}
        
        logger.info(f"AdvancedForecastEngine initialized on {self.device}")
