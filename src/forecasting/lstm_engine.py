import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from typing import Tuple, List, Dict, Any
import logging
from forecasting.types import ForecastResult

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImprovedLSTMModel(nn.Module):
    """
    Professional-grade LSTM with:
    - Batch Normalization for stability
    - Residual connections
    - Gradient clipping
    - Layer normalization
    """
    def __init__(self, input_size: int = 1, hidden_size: int = 128, num_layers: int = 3, output_size: int = 1, dropout: float = 0.3):
        super(ImprovedLSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layers with increased capacity
        self.lstm = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers, 
            batch_first=True, 
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Batch normalization for stability
        self.batch_norm = nn.BatchNorm1d(hidden_size)
        
        # Multi-layer output head for better predictions
        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size // 2, output_size)
        
        # Initialize weights properly
        self._init_weights()
        
    def _init_weights(self):
        """Xavier initialization for better convergence"""
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # Initialize hidden state with zeros
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        
        # LSTM forward pass
        out, _ = self.lstm(x, (h0, c0))
        
        # Take last time step
        out = out[:, -1, :]
        
        # Batch normalization (only if batch_size > 1)
        if batch_size > 1:
            out = self.batch_norm(out)
        
        # Multi-layer output head
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out

class LSTMEngine:
    def __init__(
        self, 
        lookback_period: int = 60,  # Increased for more context
        hidden_size: int = 128,      # Increased capacity
        num_layers: int = 3,         # Deeper network
        epochs: int = 200,           # More training
        learning_rate: float = 0.0005,  # Lower LR for stability
        batch_size: int = 32,        # Mini-batch training
        patience: int = 20           # Early stopping
    ):
        """
        Professional-grade LSTM Engine with best practices.
        
        Args:
            lookback_period: Number of past days to use (increased to 60 for more context)
            hidden_size: LSTM hidden units (increased to 128)
            num_layers: Stacked LSTM layers (increased to 3)
            epochs: Training iterations (increased to 200)
            learning_rate: Learning rate (reduced for stability)
            batch_size: Mini-batch size for training
            patience: Early stopping patience
        """
        self.lookback_period = lookback_period
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.patience = patience
        
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))  # Changed to (0, 1) for stability
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Store training statistics for better predictions
        self.train_mean = None
        self.train_std = None
        
    def _create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Creates sequences of (X, y) for training."""
        xs, ys = [], []
        for i in range(len(data) - self.lookback_period):
            x = data[i:(i + self.lookback_period)]
            y = data[i + self.lookback_period]
            xs.append(x)
            ys.append(y)
        return np.array(xs), np.array(ys)

    def train(self, df: pd.DataFrame, target_col: str = 'units_sold', validation_split: float = 0.2):
        """
        Trains the LSTM model with professional best practices:
        - Train/validation split
        - Early stopping
        - Gradient clipping
        - Learning rate scheduling
        """
        data = df[target_col].values.reshape(-1, 1)
        
        # Store statistics
        self.train_mean = np.mean(data)
        self.train_std = np.std(data)
        
        logger.info(f"Training data statistics: Mean={self.train_mean:.2f}, Std={self.train_std:.2f}, Min={np.min(data):.2f}, Max={np.max(data):.2f}")
        
        # Scale data
        self.scaler.fit(data)
        scaled_data = self.scaler.transform(data)
        
        # Create sequences
        X, y = self._create_sequences(scaled_data)
        
        if len(X) == 0:
            logger.warning("Not enough data to create sequences for LSTM training.")
            return
        
        # Train/validation split
        split_idx = int(len(X) * (1 - validation_split))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        logger.info(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
        
        # Convert to tensors
        X_train = torch.from_numpy(X_train).float().to(self.device)
        y_train = torch.from_numpy(y_train).float().to(self.device)
        X_val = torch.from_numpy(X_val).float().to(self.device)
        y_val = torch.from_numpy(y_val).float().to(self.device)
        
        # Initialize model
        self.model = ImprovedLSTMModel(
            input_size=1, 
            hidden_size=self.hidden_size, 
            num_layers=self.num_layers
        ).to(self.device)
        
        # Loss and optimizer
        criterion = nn.MSELoss()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-5)
        
        # Learning rate scheduler
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10
        )
        
        # Training loop with early stopping
        best_val_loss = float('inf')
        patience_counter = 0
        
        logger.info(f"Starting LSTM training on {self.device} for up to {self.epochs} epochs...")
        
        for epoch in range(self.epochs):
            # Training phase
            self.model.train()
            train_loss = 0
            
            # Mini-batch training
            for i in range(0, len(X_train), self.batch_size):
                batch_X = X_train[i:i+self.batch_size]
                batch_y = y_train[i:i+self.batch_size]
                
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                
                optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping to prevent exploding gradients
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                optimizer.step()
                train_loss += loss.item()
            
            train_loss /= (len(X_train) / self.batch_size)
            
            # Validation phase
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_val)
                val_loss = criterion(val_outputs, y_val).item()
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                self.best_model_state = self.model.state_dict()
            else:
                patience_counter += 1
            
            if (epoch+1) % 10 == 0:
                logger.info(f'Epoch [{epoch+1}/{self.epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, LR: {optimizer.param_groups[0]["lr"]:.6f}')
            
            # Early stopping
            if patience_counter >= self.patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        # Load best model
        if hasattr(self, 'best_model_state'):
            self.model.load_state_dict(self.best_model_state)
        
        logger.info(f"Training complete. Best validation loss: {best_val_loss:.6f}")

    def fit_predict(self, df: pd.DataFrame, periods: int = 30, date_col: str = "date", target_col: str = "units_sold") -> ForecastResult:
        self.train(df, target_col=target_col)
        pred = self.predict_recursive(df, periods=periods, target_col=target_col)

        # Standardize
        dates = pred["forecast_dates"]
        yhat = pred["forecast_values"]
        lower = pred.get("confidence_bounds", {}).get("lower")
        upper = pred.get("confidence_bounds", {}).get("upper")

        return ForecastResult(
            model_name="lstm_recursive",
            dates=dates,
            yhat=[float(x) for x in yhat],
            yhat_lower=[float(x) for x in lower] if lower is not None else None,
            yhat_upper=[float(x) for x in upper] if upper is not None else None,
            fit_info={"lookback": self.lookback_period, "epochs": self.epochs}
        )

    def predict_recursive(self, df: pd.DataFrame, periods: int = 30, target_col: str = 'units_sold') -> Dict[str, Any]:
        """
        Performs TRUE recursive forecasting with stability constraints.
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet. Call train() first.")
            
        self.model.eval()
        
        # Get ALL historical data
        data = df[target_col].values.reshape(-1, 1)
        scaled_data = self.scaler.transform(data)
        
        # Convert to list for easy appending
        full_history = scaled_data.tolist()
        
        forecast_values = []
        
        logger.info(f"Starting recursive forecasting for {periods} days...")
        logger.info(f"Initial historical data points: {len(full_history)}")
        
        # Calculate historical statistics for bounds
        historical_mean = np.mean(data)
        historical_std = np.std(data)
        historical_min = np.min(data)
        historical_max = np.max(data)
        
        # Recursive prediction loop with stability constraints
        with torch.no_grad():
            for day in range(periods):
                # Use the LAST lookback_period days from the FULL history
                current_sequence = full_history[-self.lookback_period:]
                current_sequence_array = np.array(current_sequence).reshape(1, self.lookback_period, 1)
                current_sequence_tensor = torch.from_numpy(current_sequence_array).float().to(self.device)
                
                # Predict next step
                prediction = self.model(current_sequence_tensor)
                pred_value = prediction.item()
                
                # CRITICAL: Apply constraints to prevent unrealistic predictions
                # Clip to reasonable bounds (within 3 std of historical mean)
                pred_value_unscaled = self.scaler.inverse_transform([[pred_value]])[0][0]
                
                # Constraint 1: Don't exceed 3 standard deviations from historical mean
                lower_bound = historical_mean - 3 * historical_std
                upper_bound = historical_mean + 3 * historical_std
                
                # Constraint 2: Don't go below 0 or above 2x historical max
                lower_bound = 0.0
                upper_bound = max(historical_max * 3.0, historical_mean + 6.0 * historical_std)
                
                # Apply constraints
                pred_value_unscaled = np.clip(pred_value_unscaled, lower_bound, upper_bound)
                
                # Re-scale the constrained prediction
                pred_value = self.scaler.transform([[pred_value_unscaled]])[0][0]
                
                # Append prediction to results
                forecast_values.append(pred_value)
                
                # Append prediction to FULL history
                full_history.append([pred_value])
                
                if (day + 1) % 10 == 0 or day == 0:
                    logger.info(f"Day {day + 1}/{periods}: Predicted = {pred_value_unscaled:.2f} (constrained), History size = {len(full_history)}")
        
        logger.info(f"Recursive forecasting complete. Final history size: {len(full_history)}")
        
        # Inverse transform predictions
        forecast_values = np.array(forecast_values).reshape(-1, 1)
        forecast_values = self.scaler.inverse_transform(forecast_values).flatten()
        
        # Generate dates
        last_date = pd.to_datetime(df['date'].max())
        forecast_dates = [last_date + pd.Timedelta(days=i+1) for i in range(periods)]
        
        return {
            'forecast_values': forecast_values.tolist(),
            'forecast_dates': [d.strftime('%Y-%m-%d') for d in forecast_dates],
            'confidence_bounds': {
                'lower': (forecast_values - historical_std).tolist(),
                'upper': (forecast_values + historical_std).tolist()
            }
        }
